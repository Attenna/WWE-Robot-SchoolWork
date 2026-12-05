
"""CLAP 批量声音识别测试 V2。

一次加载模型，依次测试 voices 文件夹中的 20 条音频。
只在终端输出结果，不修改音频、不创建结果文件。
"""

from pathlib import Path
from collections import defaultdict
from time import perf_counter

import librosa
import torch
from transformers import ClapModel, ClapProcessor


# 项目路径
ROOT_DIR = Path(__file__).resolve().parent.parent
VOICES_DIR = ROOT_DIR / "voices"

# 已经下载到本地的 ModelScope 模型
MODEL_DIR = (
    Path.home()
    / ".cache"
    / "modelscope"
    / "models"
    / "laion--clap-htsat-unfused"
    / "snapshots"
    / "master"
)

SAMPLE_RATE = 48000
MAX_SECONDS = 8

# 保持与第一版完全相同的候选描述
CANDIDATES = [
    ("欢呼", "A crowd of people cheering loudly and excitedly."),
    ("嘘声", "An audience loudly booing in disapproval."),
    ("掌声", "A group of people clapping and applauding."),
    ("普通人群", "A crowd of people talking and chatting casually."),
    ("安静背景", "A quiet environment with faint background noise."),
]

# 文件名前缀 -> 预期类别
FILE_GROUPS = [
    ("cheer", "欢呼"),
    ("boo", "嘘声"),
    ("applause", "掌声"),
    ("crowdsimple", "普通人群"),
]

EXTENSIONS = [".mp3", ".wav"]


def find_audio(prefix, number):
    """寻找指定编号的 MP3 或 WAV 音频。"""
    for ext in EXTENSIONS:
        path = VOICES_DIR / f"{prefix}{number}{ext}"
        if path.is_file():
            return path
    return None


def classify_audio(path, processor, model, descriptions):
    """识别单条音频，返回类别和全部匹配分数。"""
    audio, _ = librosa.load(
        str(path),
        sr=SAMPLE_RATE,
        mono=True,
        duration=MAX_SECONDS,
    )

    if len(audio) == 0:
        raise ValueError("音频为空")

    inputs = processor(
        text=descriptions,
        audio=audio,
        sampling_rate=SAMPLE_RATE,
        return_tensors="pt",
        padding=True,
    )

    with torch.inference_mode():
        outputs = model(**inputs)
        scores = (
            outputs.logits_per_audio
            .softmax(dim=-1)[0]
            .cpu()
            .tolist()
        )

    best_index = max(range(len(scores)), key=lambda i: scores[i])
    predicted = CANDIDATES[best_index][0]

    return predicted, scores[best_index], scores


def main():
    print("=" * 65)
    print("CLAP 批量声音识别测试 V2")
    print("测试规模：4 类 × 5 条 = 20 条")
    print("每条音频：最多读取前 8 秒")
    print("=" * 65)

    if not VOICES_DIR.is_dir():
        print(f"错误：找不到声音目录 {VOICES_DIR}")
        return

    if not MODEL_DIR.is_dir():
        print(f"错误：找不到本地 CLAP 模型 {MODEL_DIR}")
        return

    print("\n正在加载本地 CLAP 模型……")
    processor = ClapProcessor.from_pretrained(
        str(MODEL_DIR),
        local_files_only=True,
    )
    model = ClapModel.from_pretrained(
        str(MODEL_DIR),
        local_files_only=True,
    )
    model.eval()

    print("模型加载成功，开始批量识别。\n")

    descriptions = [text for _, text in CANDIDATES]

    # 每个类别的测试统计
    stats = defaultdict(lambda: {"total": 0, "correct": 0})

    # 混淆矩阵：预期类别 -> 预测类别 -> 次数
    confusion = defaultdict(lambda: defaultdict(int))

    total = 0
    correct = 0
    failed = 0
    started = perf_counter()

    for prefix, expected in FILE_GROUPS:
        print("\n" + "-" * 65)
        print(f"当前测试类别：{expected}")
        print("-" * 65)

        for number in range(1, 6):
            path = find_audio(prefix, number)

            if path is None:
                print(f"{prefix}{number}: 文件不存在，跳过")
                failed += 1
                continue

            try:
                predicted, score, all_scores = classify_audio(
                    path, processor, model, descriptions
                )

                is_correct = predicted == expected

                total += 1
                stats[expected]["total"] += 1
                confusion[expected][predicted] += 1

                if is_correct:
                    correct += 1
                    stats[expected]["correct"] += 1

                status = "正确" if is_correct else "错误"

                print(
                    f"{path.name:<23} "
                    f"预期：{expected:<5} "
                    f"识别：{predicted:<5} "
                    f"分数：{score:.4f} "
                    f"[{status}]"
                )

            except Exception as e:
                failed += 1
                print(f"{path.name}: 处理失败：{e}")

    # 分类统计
    print("\n" + "=" * 65)
    print("各类别识别情况")
    print("=" * 65)

    for _, category in FILE_GROUPS:
        result = stats[category]
        n = result["total"]
        c = result["correct"]
        rate = c / n * 100 if n else 0

        print(
            f"{category:<8} "
            f"正确 {c}/{n} 条，"
            f"符合率 {rate:.1f}%"
        )

    # 混淆矩阵
    labels = [category for _, category in FILE_GROUPS]
    labels.append("安静背景")

    print("\n混淆矩阵（行=实际类别，列=预测类别）")
    print(f"{'实际/预测':<12}", end="")
    for label in labels:
        print(f"{label:>10}", end="")
    print()

    for actual in labels[:-1]:
        print(f"{actual:<12}", end="")
        for predicted in labels:
            print(f"{confusion[actual][predicted]:>10}", end="")
        print()

    elapsed = perf_counter() - started

    print("\n" + "=" * 65)
    print("最终汇总")
    print("=" * 65)

    print(f"成功完成测试：{total} 条")
    print(f"符合预期：{correct} 条")
    print(f"缺失或失败：{failed} 条")

    if total:
        print(f"本批样本符合率：{correct / total * 100:.1f}%")

    print(f"总运行时间：{elapsed:.1f} 秒")

    print(
        "\n说明：符合率只针对本批按文件名标注的测试样本，"
        "不代表模型在真实场景下的总体准确率。"
    )
    print("CLAP 匹配分数也不等于识别正确的概率。")


if __name__ == "__main__":
    main()
