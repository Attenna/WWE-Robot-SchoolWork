"""CLAP + SVM V3：训练三分类 vs 训练四分类再合并，使用同一音频特征对照。

建议位置：D:\\aVoiceTry\\codes\\clap_svm_v3.py
运行：python .\\codes\\clap_svm_v3.py

实验约束：
- 读取 voices 目录中 21 条既有音频，每条只取前 8 秒（复现 SVM V1）。
- CLAP 只负责提取预训练音频特征；不微调 CLAP，不使用提示词。
- 方案 A：线性 SVM 直接学习正面/负面/中性三类。
- 方案 B：线性 SVM 先学习欢呼/掌声/嘘声/普通人群四类，预测后再合并事件。
- 两者均使用相同的 CLAP 特征、SVM 超参数及 Leave-One-Group-Out 划分。
- applause2 和 applause5 已知来自同一录音，在所有折中一起留出。
- 程序不修改音频、不覆盖旧版本、不生成训练模型或结果文件。

注意：这批声音已用于多轮探索，交叉验证不能代替全新独立录音测试。
"""

from __future__ import annotations

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.svm import SVC


ROOT_DIR = Path(__file__).resolve().parent.parent
VOICES_DIR = ROOT_DIR / "voices"
MODEL_DIR = (
    Path.home()
    / ".cache"
    / "modelscope"
    / "models"
    / "laion--clap-htsat-unfused"
    / "snapshots"
    / "master"
)

SAMPLE_RATE = 48_000
WINDOW_SECONDS = 8.0
SVM_C = 1.0

# 文件名前缀、预期数量、四分类标签
SOUND_GROUPS = (
    ("cheer", 6, "cheering"),
    ("applause", 5, "applause"),
    ("boo", 5, "booing"),
    ("crowdsimple", 5, "crowd"),
)
SOUND_LABELS = ("cheering", "applause", "booing", "crowd")
EVENT_LABELS = ("positive", "negative", "neutral")
SOUND_CN = {
    "cheering": "欢呼",
    "applause": "掌声",
    "booing": "嘘声",
    "crowd": "普通人群",
}
EVENT_CN = {
    "positive": "正面",
    "negative": "负面",
    "neutral": "中性",
}
SOUND_TO_EVENT = {
    "cheering": "positive",
    "applause": "positive",
    "booing": "negative",
    "crowd": "neutral",
}

# 同一原始录音的不同切片不能跨训练集与测试集。
# 如后来发现更多同源录音，应在这里增加映射并重新实验。
SAME_SOURCE = {
    "applause2": "applause_original_2_5",
    "applause5": "applause_original_2_5",
}


def collect_audio():
    rows = []
    missing = []
    for prefix, count, sound_label in SOUND_GROUPS:
        for number in range(1, count + 1):
            stem = f"{prefix}{number}"
            candidates = [VOICES_DIR / f"{stem}{ext}" for ext in (".mp3", ".wav")]
            files = [path for path in candidates if path.is_file()]
            if len(files) > 1:
                raise RuntimeError(f"同一编号同时存在 MP3 和 WAV，请先处理：{stem}")
            if not files:
                missing.append(stem)
                continue
            rows.append({
                "path": files[0],
                "sound": sound_label,
                "event": SOUND_TO_EVENT[sound_label],
                "group": SAME_SOURCE.get(stem, stem),
            })
    return rows, missing


def extract_clap_features(rows):
    """每条音频只提取前8秒，复用已安装在本地的 CLAP 权重。"""
    import librosa
    import torch
    from transformers import ClapModel, ClapProcessor

    print("正在加载本地 CLAP 音频编码器……", flush=True)
    processor = ClapProcessor.from_pretrained(
        str(MODEL_DIR), local_files_only=True
    )
    model = ClapModel.from_pretrained(
        str(MODEL_DIR), local_files_only=True
    )
    model.eval()

    vectors = []
    for index, row in enumerate(rows, start=1):
        path = row["path"]
        audio, _ = librosa.load(
            str(path), sr=SAMPLE_RATE, mono=True, duration=WINDOW_SECONDS
        )
        if audio.size == 0:
            raise ValueError(f"音频为空：{path.name}")

        inputs = processor(
            audio=audio,
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt",
            padding=True,
        )
        with torch.inference_mode():
            encoded = model.get_audio_features(**inputs)[0]
        vector = np.asarray(encoded.detach().cpu().numpy(), dtype=np.float64).reshape(-1)
        norm = np.linalg.norm(vector)
        if not np.isfinite(vector).all() or not np.isfinite(norm) or norm <= 1e-12:
            raise ValueError(f"音频特征无效：{path.name}")
        vectors.append(vector / norm)
        print(f"  [{index:02d}/{len(rows):02d}] {path.name} 特征提取成功", flush=True)

    return np.stack(vectors)


def evaluate_svm(x, y_sound, y_event, groups):
    """同一折划分内分别拟合3类和4类SVM，返回严格留组预测。"""
    splitter = LeaveOneGroupOut()
    pred_3 = np.empty(len(x), dtype=object)
    pred_4_sound = np.empty(len(x), dtype=object)
    covered = np.zeros(len(x), dtype=np.int64)
    n_folds = 0

    for train, test in splitter.split(x, y_event, groups):
        n_folds += 1
        assert not (set(groups[train]) & set(groups[test])), "出现同源泄漏"
        if set(EVENT_LABELS) - set(y_event[train]):
            raise ValueError("某折的三分类训练集缺少类别")
        if set(SOUND_LABELS) - set(y_sound[train]):
            raise ValueError("某折的四分类训练集缺少类别")

        svm_3 = SVC(kernel="linear", C=SVM_C, class_weight="balanced")
        svm_4 = SVC(kernel="linear", C=SVM_C, class_weight="balanced")
        svm_3.fit(x[train], y_event[train])
        svm_4.fit(x[train], y_sound[train])

        pred_3[test] = svm_3.predict(x[test])
        pred_4_sound[test] = svm_4.predict(x[test])
        covered[test] += 1

    if not np.all(covered == 1):
        raise AssertionError("部分文件没有且仅有一次测试预测")
    pred_4_event = np.array(
        [SOUND_TO_EVENT[label] for label in pred_4_sound], dtype=object
    )
    return pred_3, pred_4_sound, pred_4_event, n_folds


def show_confusion(y_true, y_pred, labels, cn):
    print("  混淆矩阵（行=真实，列=预测）")
    print(" " * 14 + " ".join(f"{cn[label]:>6}" for label in labels))
    for actual in labels:
        counts = [
            int(((y_true == actual) & (y_pred == pred)).sum())
            for pred in labels
        ]
        print(f"  {cn[actual]:<10}" + " ".join(f"{n:>6}" for n in counts))


def show_metrics(name, y_true, y_pred, labels, cn):
    total = len(y_true)
    correct = int((y_true == y_pred).sum())
    print(f"\n{name}：{correct}/{total} = {correct / total:.1%}")
    for label in labels:
        mask = y_true == label
        hits = int((y_pred[mask] == label).sum())
        print(f"  {cn[label]}：{hits}/{int(mask.sum())}")
    show_confusion(y_true, y_pred, labels, cn)
    return correct


def main():
    started = perf_counter()
    print("=" * 82)
    print("CLAP + SVM V3 | 直接三分类 vs 先四分类再映射三类机器人事件")
    print(f"前 {WINDOW_SECONDS:g} 秒 CLAP 特征 | 线性 SVM C={SVM_C}, class_weight=balanced")
    print("相同 Leave-One-Group-Out 划分 | 模型只从本地读取")
    print("=" * 82)

    if not VOICES_DIR.is_dir():
        raise FileNotFoundError(f"找不到声音文件夹：{VOICES_DIR}")
    if not MODEL_DIR.is_dir():
        raise FileNotFoundError(f"找不到 CLAP 模型缓存：{MODEL_DIR}")

    rows, missing = collect_audio()
    if missing:
        raise FileNotFoundError("为了保证与V1/V2可比，缺少这些素材时不运行：" + ", ".join(missing))
    if len(rows) != 21:
        raise AssertionError(f"预计21个文件，实际找到{len(rows)}个")

    y_sound = np.asarray([row["sound"] for row in rows], dtype=object)
    y_event = np.asarray([row["event"] for row in rows], dtype=object)
    groups = np.asarray([row["group"] for row in rows], dtype=object)
    print(f"发现 {len(rows)} 条音频，{len(set(groups))} 个已知来源组。")
    print("同源保护：applause2 和 applause5 同折留出。")

    x = extract_clap_features(rows)
    pred_3, pred_4_sound, pred_4_event, folds = evaluate_svm(
        x, y_sound, y_event, groups
    )
    print(f"\n完成 {folds} 折留组交叉验证。")

    print("\n" + "-" * 82)
    print("逐条对照（四分类预测先按原始声音显示，评价机器人时再合并）")
    print(f"{'音频文件':<23}{'原始标签':<10}{'真实事件':<10}{'三分类SVM':<13}{'四分类SVM':<13}{'四类映射事件':<14}")
    for i, row in enumerate(rows):
        a = EVENT_CN[pred_3[i]]
        b = SOUND_CN[pred_4_sound[i]]
        c = EVENT_CN[pred_4_event[i]]
        mark_a = "✓" if pred_3[i] == y_event[i] else "×"
        mark_c = "✓" if pred_4_event[i] == y_event[i] else "×"
        print(
            f"{row['path'].name:<23}{SOUND_CN[y_sound[i]]:<10}{EVENT_CN[y_event[i]]:<10}"
            f"{a + mark_a:<13}{b:<13}{c + mark_c:<14}"
        )

    print("\n" + "=" * 82)
    print("机器人三事件：同一数据、同一划分下的核心比较")
    print("=" * 82)
    score_3 = show_metrics("方案A：直接训练三分类", y_event, pred_3, EVENT_LABELS, EVENT_CN)
    score_4 = show_metrics("方案B：训练四分类后合并事件", y_event, pred_4_event, EVENT_LABELS, EVENT_CN)
    show_metrics("附加诊断：四类原始声音标签", y_sound, pred_4_sound, SOUND_LABELS, SOUND_CN)

    print("\n" + "-" * 82)
    print(f"三分类 → 四分类映射：{score_3}/21 → {score_4}/21，变化 {score_4 - score_3:+d} 条")
    changed = 0
    for i, row in enumerate(rows):
        if pred_3[i] != pred_4_event[i]:
            changed += 1
            before = "符合" if pred_3[i] == y_event[i] else "错误"
            after = "符合" if pred_4_event[i] == y_event[i] else "错误"
            print(
                f"  结果改变：{row['path'].name} "
                f"三类={EVENT_CN[pred_3[i]]}({before}) → "
                f"四类映射={EVENT_CN[pred_4_event[i]]}({after})"
            )
    if not changed:
        print("  没有文件级机器人事件预测发生改变。")

    print("\n重点欢呼样本：")
    for i, row in enumerate(rows):
        if row["path"].stem in {"cheer1", "cheer5", "cheer6"}:
            print(
                f"  {row['path'].name}: 直接三类={EVENT_CN[pred_3[i]]}；"
                f"四类细分={SOUND_CN[pred_4_sound[i]]}；"
                f"映射={EVENT_CN[pred_4_event[i]]}"
            )

    print("\n注意：此实验仅使用每条录音前8秒，不代表机器人实时识别能力。")
    print("已知同源来源按组留出，但尚未证实其余素材全部独立。")
    print("这21条素材已被反复用于方案选择，仍需新的独立录音检验泛化效果。")
    print("文件级符合率不等于实际部署准确率。")
    print(f"总运行时间：{perf_counter() - started:.1f} 秒")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\n运行失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
