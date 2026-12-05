"""BEATs + SVM V1：GPU 音频特征与三/四分类对照。

放置：D:/RobotsDZY/aVoiceTry/codes/beats_svm_v1.py
运行：.venv/Scripts/python.exe codes/beats_svm_v1.py

使用项目根目录已通过镜像 SHA256 校验的 BEATs 权重，16 kHz 单声道，每条前8秒。
与 clap_svm_v3.py 和 panns_svm_v1.py 保持相同的21条文件、标签映射、L2归一化、
线性 SVM C=1.0/class_weight=balanced 及 Leave-One-Group-Out 划分。
仅改变预训练音频编码器和对应预处理；BEATs 使用 GPU，SVM 使用 CPU。
只输出终端结果，不改动素材、已有脚本或权重，不保存训练模型。
此批样本已用于反复实验，不属于独立外部测试集。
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
CHECKPOINT = ROOT_DIR / "BEATs_iter3_plus_AS2M.pt"

SAMPLE_RATE = 16_000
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


def extract_beats_features(rows):
    """GPU BEATs 编码，时间维平均池化，再进行文件级 L2 归一化。"""
    import librosa
    import torch
    from BEATs import BEATs, BEATsConfig

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用：请检查项目虚拟环境中的 GPU 版 PyTorch")

    device = torch.device("cuda:0")
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    base_memory = torch.cuda.memory_allocated(device)
    print(f"GPU：{torch.cuda.get_device_name(device)}", flush=True)
    print("正在加载本地 BEATs Iter3+ AS2M 预训练模型……", flush=True)
    t0 = perf_counter()
    checkpoint = torch.load(str(CHECKPOINT), map_location="cpu", weights_only=True)
    cfg = BEATsConfig(checkpoint["cfg"])
    model = BEATs(cfg)
    model.load_state_dict(checkpoint["model"], strict=True)
    del checkpoint
    model = model.to(device).eval()
    torch.cuda.synchronize(device)
    load_time = perf_counter() - t0
    print(f"模型加载完成，设备={device}，耗时={load_time:.3f}s", flush=True)

    vectors = []
    infer_times = []
    decode_times = []
    for index, row in enumerate(rows, start=1):
        path = row["path"]
        t0 = perf_counter()
        audio, _ = librosa.load(
            str(path), sr=SAMPLE_RATE, mono=True, duration=WINDOW_SECONDS
        )
        audio = np.asarray(audio, dtype=np.float32)
        decode_times.append(perf_counter() - t0)
        if audio.size == 0 or not np.isfinite(audio).all():
            raise ValueError(f"音频为空或包含无效数值：{path.name}")

        # 逐条处理，无补零；短于8秒时使用真实长度。
        # 同步前后计时，包含张量传输、模型预处理、前向、池化及回传。
        torch.cuda.synchronize(device)
        t0 = perf_counter()
        with torch.inference_mode():
            x = torch.from_numpy(audio).float().unsqueeze(0).to(device)
            mask = torch.zeros_like(x, dtype=torch.bool)
            features, feature_mask = model.extract_features(x, padding_mask=mask)
            if features.ndim != 3 or features.shape[0] != 1 or features.shape[-1] != 768:
                raise ValueError(f"BEATs 输出维度异常：{path.name}，{tuple(features.shape)}")
            if features.shape[1] == 0:
                raise ValueError(f"BEATs 未返回有效特征帧：{path.name}")
            # 对应此前已跑通的单条推理：无补零，直接时间维平均。
            embedding = features.mean(dim=1)
            vector = embedding[0].cpu().numpy().astype(np.float64)
        torch.cuda.synchronize(device)
        elapsed = perf_counter() - t0
        infer_times.append(elapsed)

        norm = np.linalg.norm(vector)
        if not np.isfinite(vector).all() or not np.isfinite(norm) or norm <= 1e-12:
            raise ValueError(f"音频特征无效：{path.name}")
        vectors.append(vector / norm)
        print(f"  [{index:02d}/{len(rows):02d}] {path.name:<22} "
              f"768维特征提取成功 | 帧数={features.shape[1]} | BEATs接口={elapsed*1000:.1f}ms", flush=True)
        del x, mask, features, feature_mask, embedding

    mib = 1024 ** 2
    peak = torch.cuda.max_memory_allocated(device) / mib
    reserved = torch.cuda.max_memory_reserved(device) / mib
    print("\nGPU 推理与资源统计（当前进程 PyTorch CUDA 分配器）")
    print(f"  模型加载：{load_time:.3f} 秒")
    print(f"  音频解码与重采样总耗时：{sum(decode_times):.3f} 秒")
    print(f"  BEATs 推理接口累计耗时：{sum(infer_times):.3f} 秒")
    print(f"  BEATs 单条平均接口耗时：{np.mean(infer_times)*1000:.1f} ms（含首次调用）")
    print(f"  BEATs 单条中位接口耗时：{np.median(infer_times)*1000:.1f} ms")
    print(f"  GPU 已分配显存峰值：{peak:.1f} MiB")
    print(f"  GPU 已保留显存峰值：{reserved:.1f} MiB")
    print(f"  GPU 已分配显存峰值较加载前增加：{peak-base_memory/mib:.1f} MiB")
    print("  注：不含其他程序的显存；不等于系统总显存占用或实时响应延迟。")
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
    print("BEATs + SVM V1 | 直接三分类 vs 先四分类再映射三类机器人事件")
    print(f"前 {WINDOW_SECONDS:g} 秒 BEATs 特征 | 线性 SVM C={SVM_C}, class_weight=balanced")
    print("相同 Leave-One-Group-Out 划分 | 本地模型 / GPU特征 / CPU SVM")
    print("=" * 82)

    if not VOICES_DIR.is_dir():
        raise FileNotFoundError(f"找不到声音文件夹：{VOICES_DIR}")
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(f"找不到 BEATs 权重：{CHECKPOINT}")

    for filename in ("BEATs.py", "backbone.py", "modules.py"):
        if not (ROOT_DIR / "codes" / filename).is_file():
            raise FileNotFoundError(f"缺少微软官方源码：{filename}")

    rows, missing = collect_audio()
    if missing:
        raise FileNotFoundError("为了保证与CLAP V3可比，缺少这些素材时不运行：" + ", ".join(missing))
    if len(rows) != 21:
        raise AssertionError(f"预计21个文件，实际找到{len(rows)}个")

    y_sound = np.asarray([row["sound"] for row in rows], dtype=object)
    y_event = np.asarray([row["event"] for row in rows], dtype=object)
    groups = np.asarray([row["group"] for row in rows], dtype=object)
    print(f"发现 {len(rows)} 条音频，{len(set(groups))} 个已知来源组。")
    print("同源保护：applause2 和 applause5 同折留出。")

    x = extract_beats_features(rows)
    svm_started = perf_counter()
    pred_3, pred_4_sound, pred_4_event, folds = evaluate_svm(
        x, y_sound, y_event, groups
    )
    print(f"\n完成 {folds} 折留组交叉验证。")
    print(f"CPU SVM 交叉验证耗时：{perf_counter()-svm_started:.3f} 秒")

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

    print("\n重点欢呼样本（前两套模型误判并集）：")
    for i, row in enumerate(rows):
        if row["path"].stem in {"cheer1", "cheer4", "cheer5", "cheer6"}:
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
