
"""CLAP 声音识别 V3：提示词集成与分段对照实验。"""

from pathlib import Path
from collections import defaultdict

import librosa
import torch
import torch.nn.functional as F
from transformers import ClapModel, ClapProcessor


ROOT = Path(__file__).resolve().parent.parent
VOICES = ROOT / "voices"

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
WINDOW_SECONDS = 8

# 第一条描述完全沿用 V2，方便做对照。
PROMPTS = {
    "欢呼": [
        "A crowd of people cheering loudly and excitedly.",
        "Sports fans cheering joyfully after a victory.",
        "A stadium audience celebrating with enthusiastic cheers.",
        "People shouting hooray and cheering in excitement.",
    ],
    "嘘声": [
        "An audience loudly booing in disapproval.",
        "An angry crowd shouting boo in protest.",
        "Sports fans booing and jeering at a stadium.",
        "A crowd expressing disapproval with loud boos.",
    ],
    "掌声": [
        "A group of people clapping and applauding.",
        "An audience clapping their hands repeatedly.",
        "A crowd applauding enthusiastically.",
        "The sound of many people giving applause.",
    ],
    "普通人群": [
        "A crowd of people talking and chatting casually.",
        "People chatting together in a busy public place.",
        "Background murmur of many people talking.",
        "Low crowd chatter in a stadium.",
    ],
    "安静背景": [
        "A quiet environment with faint background noise.",
        "A nearly silent empty room.",
        "Very quiet ambient background noise.",
        "A silent room with a faint steady hum.",
    ],
}

GROUPS = {
    "cheer": "欢呼",
    "boo": "嘘声",
    "applause": "掌声",
    "crowdsimple": "普通人群",
}

LABELS = list(PROMPTS)
METHODS = ["V2基线", "V3多描述", "V3多描述+分段"]


def find_audio(prefix, number):
    for ext in (".mp3", ".wav"):
        path = VOICES / f"{prefix}{number}{ext}"
        if path.is_file():
            return path
    return None


def get_offsets(duration):
    """短音频取一次，长音频最多取开头、中间、结尾。"""
    if duration <= WINDOW_SECONDS:
        return [0.0]

    last = duration - WINDOW_SECONDS

    return sorted(set([
        0.0,
        round(last / 2, 2),
        round(last, 2),
    ]))


def prepare_text_vectors(processor, model):
    """文本只编码一次，避免重复计算。"""
    texts = []
    positions = {}

    for category, descriptions in PROMPTS.items():
        positions[category] = []

        for desc in descriptions:
            positions[category].append(len(texts))
            texts.append(desc)

    text_inputs = processor(
        text=texts,
        padding=True,
        return_tensors="pt",
    )

    with torch.inference_mode():
        features = model.get_text_features(**text_inputs)

    features = F.normalize(features, dim=-1)

    # 每类第一条提示词：复现 V2 基线
    baseline = torch.stack([
        features[positions[label][0]]
        for label in LABELS
    ])

    # V3：四条描述的嵌入向量求均值，再归一化
    ensemble = torch.stack([
        features[positions[label]].mean(dim=0)
        for label in LABELS
    ])

    ensemble = F.normalize(ensemble, dim=-1)

    return baseline, ensemble


def encode_audio(path, offset, processor, model):
    """读取并编码指定的 8 秒片段。"""
    audio, _ = librosa.load(
        str(path),
        sr=SAMPLE_RATE,
        mono=True,
        offset=offset,
        duration=WINDOW_SECONDS,
    )

    if len(audio) == 0:
        raise ValueError("读取到空音频")

    inputs = processor(
        audio=audio,
        sampling_rate=SAMPLE_RATE,
        return_tensors="pt",
        padding=True,
    )

    with torch.inference_mode():
        features = model.get_audio_features(**inputs)

    return F.normalize(features, dim=-1)[0]


def predict(scores):
    return LABELS[int(torch.argmax(scores))]


def main():
    if not MODEL_DIR.is_dir():
        print("找不到本地 CLAP 模型：", MODEL_DIR)
        return

    print("=" * 65)
    print("CLAP V3：三种识别策略对照实验")
    print("=" * 65)

    print("正在加载本地模型……")

    processor = ClapProcessor.from_pretrained(
        str(MODEL_DIR),
        local_files_only=True,
    )

    model = ClapModel.from_pretrained(
        str(MODEL_DIR),
        local_files_only=True,
    )
    model.eval()

    baseline, ensemble = prepare_text_vectors(
        processor, model
    )

    print("模型和文本向量准备完成。\n")

    # 各种方法分别统计
    stats = {
        method: defaultdict(lambda: [0, 0])
        for method in METHODS
    }

    processed = 0
    failed = 0

    for prefix, expected in GROUPS.items():
        print("\n" + "-" * 65)
        print("当前类别：", expected)
        print("-" * 65)

        for number in range(1, 6):
            path = find_audio(prefix, number)

            if path is None:
                print(f"{prefix}{number}: 文件不存在")
                failed += 1
                continue

            try:
                duration = librosa.get_duration(
                    path=str(path)
                )

                offsets = get_offsets(duration)

                audio_vectors = [
                    encode_audio(
                        path, offset, processor, model
                    )
                    for offset in offsets
                ]

                first = audio_vectors[0]

                # 方法一：V2 单描述、前 8 秒
                scores_v2 = first @ baseline.T

                # 方法二：V3 多描述、前 8 秒
                scores_a = first @ ensemble.T

                # 方法三：V3 多描述、多个片段取平均
                segment_scores = torch.stack([
                    vector @ ensemble.T
                    for vector in audio_vectors
                ])

                scores_b = segment_scores.mean(dim=0)

                predictions = {
                    "V2基线": predict(scores_v2),
                    "V3多描述": predict(scores_a),
                    "V3多描述+分段": predict(scores_b),
                }

                processed += 1

                print(
                    f"\n{path.name} "
                    f"时长={duration:.1f}s "
                    f"取样片段={len(offsets)}"
                )

                for method, result in predictions.items():
                    stats[method][expected][0] += 1

                    correct = result == expected
                    if correct:
                        stats[method][expected][1] += 1

                    symbol = "正确" if correct else "错误"
                    print(f"  {method:<16} -> {result:<5} [{symbol}]")

                if len(offsets) > 1:
                    fragment_labels = [
                        predict(scores)
                        for scores in segment_scores
                    ]
                    print(
                        "  各片段：",
                        " / ".join(fragment_labels)
                    )

            except Exception as exc:
                failed += 1
                print(f"{path.name} 处理失败：{exc}")

    print("\n" + "=" * 65)
    print("三种方法最终对照结果")
    print("=" * 65)

    for method in METHODS:
        print(f"\n{method}")

        total = 0
        correct = 0

        for category in GROUPS.values():
            n, c = stats[method][category]
            total += n
            correct += c

            rate = c / n * 100 if n else 0
            print(
                f"  {category:<6} "
                f"{c}/{n}  {rate:.1f}%"
            )

        rate = correct / total * 100 if total else 0
        print(f"  总计：{correct}/{total}  {rate:.1f}%")

    print("\n成功测试：", processed)
    print("失败或缺失：", failed)

    print(
        "\n说明：这是当前素材的对照测试，"
        "不代表模型在新音频上的泛化准确率。"
    )
    print(
        "相似度仅用于排序，不等于识别概率。"
    )


if __name__ == "__main__":
    main()
