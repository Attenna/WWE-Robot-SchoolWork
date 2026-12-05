"""CLAP + SVM V2：前8秒与三段特征融合的严格对照实验。

保存到 D:\\aVoiceTry\\codes\\clap_svm_v2.py；从项目 voices 文件夹读取 21 条音频。
使用已下载的 CLAP 模型，不联网、不修改旧版代码、不保存训练产物。

对照条件：
  A. CLAP 取前8秒的音频嵌入（复现 V1）
  B. CLAP 取开头、中间、结尾最多3段8秒嵌入，平均后重新归一化
分类器：两组特征都分别使用相同参数的线性 SVM 和类别原型匹配。
评估：按原始录音来源 Leave-One-Group-Out，每折模型只用训练来源拟合。

注意：三段融合属于完整录音的离线处理，不是实时识别；短录音片段可能重叠。
"""

from __future__ import annotations

import sys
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
WINDOW_SECONDS = 8.0
SVM_C = 1.0  # 与 V1 一致，不根据这批测试结果调参

CATEGORIES = (
    ("cheer", 6, "positive"),
    ("applause", 5, "positive"),
    ("boo", 5, "negative"),
    ("crowdsimple", 5, "neutral"),
)
LABELS = ("positive", "negative", "neutral")
CN = {"positive": "正面", "negative": "负面", "neutral": "中性"}

# 同一原始素材的不同切片必须作为同一组一起留出。
# 发现更多同源素材时需在这里追加，否则结果可能偏乐观。
SAME_SOURCE = {
    "applause2": "applause_original_2_5",
    "applause5": "applause_original_2_5",
}

METHODS = (
    "SVM·前8秒",
    "SVM·三段融合",
    "原型·前8秒",
    "原型·三段融合",
)


def collect_files():
    rows, missing = [], []
    for prefix, count, label in CATEGORIES:
        for number in range(1, count + 1):
            stem = f"{prefix}{number}"
            candidates = [VOICES_DIR / f"{stem}{ext}" for ext in (".mp3", ".wav")]
            existing = [p for p in candidates if p.is_file()]
            if len(existing) > 1:
                raise RuntimeError(f"检测到同名 MP3 与 WAV，请先确认应使用哪个：{stem}")
            if not existing:
                missing.append(stem)
                continue
            rows.append({
                "path": existing[0],
                "true": label,
                "group": SAME_SOURCE.get(stem, stem),
            })
    return rows, missing


def unit_vector(vector):
    """L2 归一化，保护异常和全零音频特征。"""
    vec = np.asarray(vector, dtype=np.float64).reshape(-1)
    norm = np.linalg.norm(vec)
    if not np.isfinite(vec).all() or not np.isfinite(norm) or norm < 1e-12:
        raise ValueError("音频特征含 NaN / Inf 或长度为零")
    return vec / norm


def segment_offsets(duration):
    """最多3个8秒窗口；短于8秒的音频仅使用1个窗口。"""
    if duration <= WINDOW_SECONDS + 0.01:
        return [0.0]
    last = duration - WINDOW_SECONDS
    values = [0.0, last / 2.0, last]
    offsets = []
    for value in values:
        value = round(max(0.0, float(value)), 3)
        if not any(abs(value - old) < 0.01 for old in offsets):
            offsets.append(value)
    return offsets


def extract_features(rows):
    import librosa
    import torch
    from transformers import ClapModel, ClapProcessor

    print("加载本地 CLAP 模型，不访问网络……", flush=True)
    processor = ClapProcessor.from_pretrained(str(MODEL_DIR), local_files_only=True)
    model = ClapModel.from_pretrained(str(MODEL_DIR), local_files_only=True)
    model.eval()

    first_features = []
    fused_features = []
    total_windows = 0
    for i, row in enumerate(rows, start=1):
        path = row["path"]
        duration = float(librosa.get_duration(path=str(path)))
        if duration <= 0:
            raise ValueError(f"音频时长异常：{path.name}")
        offsets = segment_offsets(duration)
        clip_vectors = []
        for offset in offsets:
            audio, _ = librosa.load(
                str(path),
                sr=SAMPLE_RATE,
                mono=True,
                offset=offset,
                duration=WINDOW_SECONDS,
            )
            if audio.size == 0:
                raise ValueError(f"读取到空音频：{path.name}（偏移 {offset}s）")
            inputs = processor(
                audio=audio,
                sampling_rate=SAMPLE_RATE,
                return_tensors="pt",
                padding=True,
            )
            with torch.inference_mode():
                features = model.get_audio_features(**inputs)
            clip_vectors.append(unit_vector(features[0].detach().cpu().numpy()))

        first_features.append(clip_vectors[0])
        fused_features.append(unit_vector(np.mean(clip_vectors, axis=0)))
        total_windows += len(clip_vectors)
        positions = " / ".join(f"{v:g}s" for v in offsets)
        print(
            f"  [{i:02d}/{len(rows):02d}] {path.name:<21} "
            f"时长={duration:6.1f}s 窗口={len(offsets)} 位置={positions}",
            flush=True,
        )

    return np.stack(first_features), np.stack(fused_features), total_windows


def centroid_predict(x_train, y_train, x_test):
    """类别原型匹配：仅在每折训练来源上计算类别中心。"""
    prototypes = []
    for label in LABELS:
        selected = x_train[y_train == label]
        if not len(selected):
            raise ValueError(f"训练集缺少类别：{label}")
        prototypes.append(unit_vector(selected.mean(axis=0)))
    similarity = x_test @ np.stack(prototypes).T
    return np.asarray(LABELS)[np.argmax(similarity, axis=1)]


def evaluate_both(first, fused, y, groups):
    """用完全相同的留组划分比较两种特征，防止数据泄漏。"""
    logo = LeaveOneGroupOut()
    folds = list(logo.split(first, y, groups))
    outputs = {name: np.empty(len(y), dtype=object) for name in METHODS}
    covered = np.zeros(len(y), dtype=int)

    for train, test in folds:
        if set(groups[train]) & set(groups[test]):
            raise AssertionError("训练集与测试集含有相同的录音来源")
        if set(LABELS) - set(y[train]):
            raise ValueError("某折训练数据缺少正面、负面或中性类别")
        covered[test] += 1

        for prefix, x in (("前8秒", first), ("三段融合", fused)):
            model = SVC(kernel="linear", C=SVM_C, class_weight="balanced")
            model.fit(x[train], y[train])
            outputs[f"SVM·{prefix}"][test] = model.predict(x[test])
            outputs[f"原型·{prefix}"][test] = centroid_predict(
                x[train], y[train], x[test]
            )

    if not np.all(covered == 1):
        raise AssertionError("有音频没有得到唯一的留组测试预测")
    return outputs, len(folds)


def show_metrics(name, y, pred):
    hits = int(np.sum(y == pred))
    n = len(y)
    print(f"\n{name}：{hits}/{n} = {hits/n:.1%}")
    for label in LABELS:
        mask = y == label
        correct = int((pred[mask] == label).sum())
        print(f"  {CN[label]}：{correct}/{int(mask.sum())}")
    print("  混淆矩阵（行=实际，列=预测）")
    print(" " * 12 + " ".join(f"{CN[label]:>5}" for label in LABELS))
    for actual in LABELS:
        counts = [int(((y == actual) & (pred == label)).sum()) for label in LABELS]
        print(f"  {CN[actual]:<8} " + " ".join(f"{count:>5}" for count in counts))
    return hits


def main():
    started = perf_counter()
    print("=" * 83)
    print("CLAP + SVM V2 | 前8秒 vs 开头/中间/结尾特征融合")
    print(f"窗口：{WINDOW_SECONDS:g}秒 | SVM：linear C={SVM_C}, class_weight=balanced")
    print("评估：Leave-One-Group-Out，同源文件一起留出；21条现有素材，三类事件")
    print("=" * 83)

    if not VOICES_DIR.is_dir():
        raise FileNotFoundError(f"找不到音频文件夹：{VOICES_DIR}")
    if not MODEL_DIR.is_dir():
        raise FileNotFoundError(f"找不到 CLAP 本地权重：{MODEL_DIR}")

    rows, missing = collect_files()
    if missing:
        print("警告：缺少音频：" + ", ".join(missing))
    if len(rows) < 9:
        raise ValueError("音频太少，无法做三类交叉验证")

    groups = np.asarray([row["group"] for row in rows], dtype=object)
    y = np.asarray([row["true"] for row in rows], dtype=object)
    print(f"共 {len(rows)} 条音频、{len(set(groups))} 个来源组。")
    print("已知同源保护：applause2 和 applause5 在同一折一起留出。")

    first, fused, windows = extract_features(rows)
    predictions, fold_count = evaluate_both(first, fused, y, groups)
    print(f"\n总共提取 {windows} 段音频特征，完成 {fold_count} 折留组验证。")

    print("\n" + "-" * 83)
    print("逐条结果（每条的预测均来自未见过该原始来源的分类器）")
    print(f"{'音频文件':<24}{'实际':<8}{'SVM前8秒':<12}{'SVM三段融合':<14}{'原型前8秒':<12}{'原型三段融合':<12}")
    for idx, row in enumerate(rows):
        def render(name):
            result = predictions[name][idx]
            return CN[result] + ("✓" if result == y[idx] else "×")
        print(
            f"{row['path'].name:<24}{CN[y[idx]]:<8}"
            f"{render(METHODS[0]):<12}{render(METHODS[1]):<14}"
            f"{render(METHODS[2]):<12}{render(METHODS[3]):<12}"
        )

    print("\n" + "=" * 83)
    print("分类器对照汇总")
    print("=" * 83)
    score = {name: show_metrics(name, y, predictions[name]) for name in METHODS}
    print("\n关键比较：")
    print(
        f"  SVM 前8秒 -> 三段融合：{score[METHODS[0]]}/{len(y)} "
        f"-> {score[METHODS[1]]}/{len(y)}，差值 {score[METHODS[1]] - score[METHODS[0]]:+d} 条"
    )
    print(
        f"  原型 前8秒 -> 三段融合：{score[METHODS[2]]}/{len(y)} "
        f"-> {score[METHODS[3]]}/{len(y)}，差值 {score[METHODS[3]] - score[METHODS[2]]:+d} 条"
    )

    print("\n重点欢呼样本：")
    for row, truth, a, b in zip(rows, y, predictions[METHODS[0]], predictions[METHODS[1]]):
        if row["path"].stem in {"cheer1", "cheer5", "cheer6"}:
            print(f"  {row['path'].name}: 前8秒={CN[a]}，三段融合={CN[b]}（真实={CN[truth]}）")

    print("\n注意：开头、中间、结尾的8秒窗口在短录音中可能高度重叠。")
    print("这是离线整段音频对照，不能直接宣称机器人已具备实时识别能力。")
    print("当前素材已反复用于方案设计；这些交叉验证结果仍需新来源录音检验。")
    print("文件级符合率不等于面向未知真实场景的总体准确率。")
    print(f"总运行时间：{perf_counter() - started:.1f} 秒")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\n运行失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
