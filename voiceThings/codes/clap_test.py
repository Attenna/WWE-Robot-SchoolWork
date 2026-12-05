from pathlib import Path
import sys

import librosa
import torch
from transformers import ClapModel, ClapProcessor


MODEL_NAME = str(Path.home() / ".cache" / "modelscope" / "models" / "laion--clap-htsat-unfused" / "snapshots" / "master")
SAMPLE_RATE = 48_000
MAX_SECONDS = 8
VOICES_DIR = Path(__file__).resolve().parent.parent / "voices"

# 使用英文自然语言描述，因为此模型主要依靠音频与英文文本的匹配。
# 每个中文名称与英文描述一一对应。
CANDIDATES = [
    ("欢呼声 Cheering", "A crowd of people cheering loudly and excitedly."),
    ("嘘声 Booing", "An audience loudly booing in disapproval."),
    ("掌声 Applause", "A group of people clapping and applauding."),
    ("普通人群声 Crowd", "A crowd of people talking and chatting casually."),
    ("安静背景 Quiet", "A quiet environment with faint background noise."),
]


def main():
    filename = sys.argv[1] if len(sys.argv) > 1 else "cheer1.mp3"
    audio_path = Path(filename)
    if not audio_path.is_absolute():
        audio_path = VOICES_DIR / audio_path

    if not audio_path.is_file():
        print(f"找不到音频文件：{audio_path}")
        print("请检查文件是否放在 D:\\aVoiceTry\\voices 中。")
        sys.exit(1)

    print(f"测试音频：{audio_path.name}")
    print(f"读取音频：48 kHz 单声道，最多取前 {MAX_SECONDS} 秒……")
    audio, _ = librosa.load(
        str(audio_path), sr=SAMPLE_RATE, mono=True, duration=MAX_SECONDS
    )
    if len(audio) == 0:
        raise ValueError("音频读取结果为空，请检查文件内容。")
    print(f"成功读取 {len(audio) / SAMPLE_RATE:.2f} 秒音频。")

    print("加载 CLAP 模型（第一次运行需要联网下载权重）……")
    processor = ClapProcessor.from_pretrained(MODEL_NAME)
    model = ClapModel.from_pretrained(MODEL_NAME)
    model.eval()

    descriptions = [description for _, description in CANDIDATES]
    inputs = processor(
        text=descriptions,
        audios=audio,
        sampling_rate=SAMPLE_RATE,
        return_tensors="pt",
        padding=True,
    )

    print("开始识别……")
    with torch.inference_mode():
        outputs = model(**inputs)
        scores = outputs.logits_per_audio.softmax(dim=-1)[0].cpu().tolist()

    results = sorted(
        zip((name for name, _ in CANDIDATES), scores),
        key=lambda item: item[1],
        reverse=True,
    )

    print("\n========== CLAP 分类结果 ==========")
    for name, score in results:
        print(f"{name:<24} {score:.4f}")
    print("----------------------------------")
    print(f"最高匹配类别：{results[0][0]}")
    print("注意：分数只是当前候选描述之间的相对匹配值，不是准确率。")


if __name__ == "__main__":
    main()
