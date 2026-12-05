"""CLAP + Linear SVM：三类观众反馈小样本对照实验（V1）。

放在 D:\\aVoiceTry\\codes\\clap_svm_v1.py
从同级项目下的 voices 文件夹读取 cheer1-6、boo1-5、applause1-5、crowdsimple1-5。
不修改原音频、不联网、不保存训练产物；所有结果只打印到终端。

评估采用 Leave-One-Source-Out：同一原始录音的多个文件不会跨训练/测试集。
本脚本是离线研究用代码，并不是实时识别或经过独立测试集验证的机器人模块。
"""

from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.svm import SVC


PROJECT_ROOT = Path(__file__).resolve().parent.parent
VOICES_DIR = PROJECT_ROOT / "voices"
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
MAX_SECONDS = 8.0
C_VALUE = 1.0  # 固定试验参数：不要根据本批测试结果反复调整再声称独立验证

# 文件名前缀、期望文件数、机器人事件标签
CATEGORIES = (
    ("cheer", 6, "positive"),
    ("applause", 5, "positive"),
    ("boo", 5, "negative"),
    ("crowdsimple", 5, "neutral"),
)
LABELS = ("positive", "negative", "neutral")
CN = {"positive": "正面", "negative": "负面", "neutral": "中性"}

# 已知：applause2 和 applause5 是同一个原始掌声音频的不同剪辑。
# 如果以后发现其他素材同源，请在这里补充；否则验证结果会偏乐观。
SAME_SOURCE = {
    "applause2": "applause_original_2_5",
    "applause5": "applause_original_2_5",
}


def collect_files():
    """按照确定的文件名收集音频；不根据文件内容猜类别。"""
    rows = []
    missing = []
    for prefix, count, label in CATEGORIES:
        for number in range(1, count + 1):
            stem = f"{prefix}{number}"
            possible = [VOICES_DIR / f"{stem}{ext}" for ext in (".mp3", ".wav")]
            existing = [path for path in possible if path.is_file()]
            if len(existing) > 1:
                raise RuntimeError(
                    f"同一个编号存在 MP3 和 WAV：{stem}。请先确认应使用哪个。"
                )
            if not existing:
                missing.append(stem)
                continue
            rows.append({
                "path": existing[0],
                "true": label,
                "group": SAME_SOURCE.get(stem, stem),
            })
    return rows, missing


def audio_features(paths):
    """一次加载 CLAP 模型，为每条录音提取一个独立特征向量。"""
    import librosa
    import torch
    from transformers import ClapModel, ClapProcessor

    print("加载本地 CLAP 音频编码器（不需要联网）……", flush=True)
    processor = ClapProcessor.from_pretrained(str(MODEL_DIR), local_files_only=True)
    model = ClapModel.from_pretrained(str(MODEL_DIR), local_files_only=True)
    model.eval()

    output = []
    for index, path in enumerate(paths, 1):
        audio, _ = librosa.load(
            str(path), sr=SAMPLE_RATE, mono=True, duration=MAX_SECONDS
        )
        if audio.size == 0:
            raise ValueError(f"音频内容为空：{path}")
        inputs = processor(
            audio=audio,
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt",
            padding=True,
        )
        with torch.inference_mode():
            vec = model.get_audio_features(**inputs)[0].detach().cpu().numpy()
        vec = np.asarray(vec, dtype=np.float64)
        length = np.linalg.norm(vec)
        if not np.isfinite(vec).all() or length < 1e-12:
            raise ValueError(f"特征向量无效：{path.name}")
        output.append(vec / length)
        print(f"  [{index:02d}/{len(paths):02d}] {path.name} 特征提取成功", flush=True)

    return np.stack(output)


def centroid_predict(train_x, train_y, test_x):
    """不训练额外模型的参照组：各类别平均特征的余弦相似度。"""
    prototypes = []
    for label in LABELS:
        vectors = train_x[train_y == label]
        if not len(vectors):
            raise ValueError(f"训练集中缺少类别：{label}")
        centroid = vectors.mean(axis=0)
        centroid = centroid / max(np.linalg.norm(centroid), 1e-12)
        prototypes.append(centroid)
    similarity = test_x @ np.stack(prototypes).T
    return np.asarray(LABELS)[np.argmax(similarity, axis=1)]


def evaluate_by_source(x, y, groups):
    """每折只用其他来源录音训练，完整留下一个录音来源验证。"""
    if len(set(groups)) < 4:
        raise ValueError("独立录音来源太少，无法合理交叉验证。")

    logo = LeaveOneGroupOut()
    pred_svm = np.empty(len(y), dtype=object)
    pred_centroid = np.empty(len(y), dtype=object)
    tested = np.zeros(len(y), dtype=bool)

    for train, test in logo.split(x, y, groups):
        train_y = y[train]
        if set(LABELS) - set(train_y):
            raise ValueError("某次划分的训练集缺少类别，无法完成验证。")
        if set(groups[train]) & set(groups[test]):
            raise AssertionError("检测到训练/测试录音来源泄漏！")

        clf = SVC(kernel="linear", C=C_VALUE, class_weight="balanced")
        clf.fit(x[train], train_y)
        pred_svm[test] = clf.predict(x[test])
        pred_centroid[test] = centroid_predict(x[train], train_y, x[test])
        tested[test] = True

    if not tested.all():
        raise AssertionError("有文件没有进入任何验证折。")
    return pred_svm, pred_centroid


def show_result(name, y, preds):
    correct = int(np.sum(y == preds))
    print(f"\n{name}：{correct}/{len(y)} = {correct / len(y):.1%}（按文件统计）")
    for label in LABELS:
        selected = y == label
        num = int(selected.sum())
        hits = int((preds[selected] == label).sum())
        print(f"  {CN[label]}：{hits}/{num}")

    print("  混淆矩阵（行=真实，列=预测）")
    print(" " * 11 + " ".join(f"{CN[c]:>5}" for c in LABELS))
    for actual in LABELS:
        values = [int(((y == actual) & (preds == p)).sum()) for p in LABELS]
        print(f"  {CN[actual]:<7} " + " ".join(f"{n:>5}" for n in values))


def main():
    start = perf_counter()
    print("=" * 72)
    print("CLAP + SVM V1 | 三类观众反馈 | 按原始录音来源留一交叉验证")
    print(f"特征：每条录音前 {MAX_SECONDS:g} 秒 | SVM：线性核，C={C_VALUE}, class_weight=balanced")
    print("=" * 72)

    if not VOICES_DIR.is_dir():
        raise FileNotFoundError(f"找不到音频目录：{VOICES_DIR}")
    if not MODEL_DIR.is_dir():
        raise FileNotFoundError(f"找不到本地 CLAP 模型：{MODEL_DIR}")

    rows, missing = collect_files()
    if missing:
        print("警告：缺失文件编号：" + ", ".join(missing))
    if len(rows) < 9:
        raise ValueError("可用音频不足，无法进行本次三类小样本实验。")

    print(f"发现 {len(rows)} 条文件、{len(set(r['group'] for r in rows))} 个来源组。")
    print("同源保护：applause2 与 applause5 将在每折验证中一起留出。")
    x = audio_features([r["path"] for r in rows])
    y = np.asarray([r["true"] for r in rows], dtype=object)
    groups = np.asarray([r["group"] for r in rows], dtype=object)

    svm_preds, centroid_preds = evaluate_by_source(x, y, groups)

    print("\n" + "-" * 72)
    print("逐条交叉验证结果：预测时未用该录音来源训练分类器")
    print(f"{'音频文件':<24}{'真实':<10}{'线性SVM':<12}{'原型匹配':<12}")
    for row, truth, svm_p, proto_p in zip(rows, y, svm_preds, centroid_preds):
        mark = "✓" if svm_p == truth else "×"
        print(
            f"{row['path'].name:<24}{CN[truth]:<10}"
            f"{CN[svm_p]:<12}{CN[proto_p]:<12}{mark}"
        )

    print("\n" + "=" * 72)
    print("最终统计")
    print("=" * 72)
    show_result("线性 SVM", y, svm_preds)
    show_result("类别原型匹配", y, centroid_preds)
    print(f"\n本次共有 {len(set(groups))} 个来源组；结果包含 {len(y)} 个文件级预测。")
    print("同源音频没有跨训练集与测试集，但仍需新的独立来源素材验证。")
    print("当前 21 条音频已被我们反复研究，交叉验证结果仍可能偏乐观。")
    print("这只是离线分类实验，不代表实时机器人检测性能。")
    print(f"总耗时：{perf_counter() - start:.1f} 秒")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\n运行失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
