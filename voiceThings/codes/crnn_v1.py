r"""CNN8-RNN 声音事件检测：第一次测试（21 条已有素材）。

放置位置：D:/aVoiceTry/codes/crnn_v1.py
使用：
    python .\codes\crnn_v1.py cheer6.wav
    python .\codes\crnn_v1.py boo1.mp3
    python .\codes\crnn_v1.py

首次运行需要下载约 26 MB 的预训练权重；之后使用本地缓存。
模型来源：https://huggingface.co/wsntxxn/cnn8rnn-audioset-sed
注意：模型使用仓库自定义 Python 代码，加载时会执行该仓库的模型实现。
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from time import perf_counter

# 必须在 Hugging Face 库导入之前设置镜像；允许用户用自己的 HF_ENDPOINT 覆盖。
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "30")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import librosa
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModel


ROOT = Path(__file__).resolve().parent.parent
VOICES = ROOT / "voices"
REPO = "wsntxxn/cnn8rnn-audioset-sed"
# 模型本身输出 447 个标签，本脚本只选与观众反馈有关的部分显示。
DISPLAY_LABELS = (
    "Cheering", "Booing", "Applause", "Clapping", "Crowd",
    "Hubbub, speech noise, speech babble", "Conversation",
)
EVENT_LABELS = {
    "positive": ("Cheering", "Applause", "Clapping"),
    "negative": ("Booing",),
    "neutral": ("Crowd", "Hubbub, speech noise, speech babble", "Conversation"),
}
CHINESE = {"positive": "正面", "negative": "负面", "neutral": "中性"}
PREFIXES = (("cheer", "positive"), ("applause", "positive"),
            ("boo", "negative"), ("crowdsimple", "neutral"))
SUFFIXES = {".wav", ".mp3"}


def expected_event(name: str) -> str | None:
    for prefix, event in PREFIXES:
        if name.startswith(prefix):
            return event
    return None


def collect_audio(single: str | None) -> list[Path]:
    if not VOICES.is_dir():
        raise FileNotFoundError(f"音频文件夹不存在：{VOICES}")
    if single:
        p = Path(single)
        if not p.is_absolute():
            p = VOICES / p
        if not p.is_file():
            raise FileNotFoundError(f"找不到音频文件：{p}")
        return [p]
    files = [p for p in VOICES.iterdir()
             if p.is_file() and p.suffix.lower() in SUFFIXES
             and expected_event(p.name) is not None]
    def key(p: Path):
        name = p.stem
        for ix, (prefix, _) in enumerate(PREFIXES):
            if name.startswith(prefix):
                tail = name[len(prefix):]
                return (ix, int(tail) if tail.isdigit() else 9999, p.name)
        return (99, 9999, p.name)
    return sorted(files, key=key)


def load_model():
    # 使用 snapshot_download 只下载 safetensors、必要配置及模型代码，
    # 避免重复下载 pytorch_model.bin；复用 Hugging Face 默认缓存。
    local_path = os.environ.get("CRNN_MODEL_DIR", "").strip()
    if local_path:
        directory = Path(local_path).expanduser()
        if not directory.is_dir():
            raise FileNotFoundError(f"CRNN_MODEL_DIR 指向的目录不存在：{directory}")
    else:
        print("模型缓存准备中（首次需要联网，权重约 26 MB）……", flush=True)
        directory = Path(snapshot_download(
            repo_id=REPO,
            allow_patterns=["config.json", "hf_model.py", "classes.txt", "model.safetensors"],
            max_workers=2,
        ))
    print("模型目录：", directory, flush=True)
    model = AutoModel.from_pretrained(
        str(directory),
        trust_remote_code=True,
        local_files_only=True,
        use_safetensors=True,
    ).to("cpu")
    model.eval()
    labels = list(model.classes)
    missing = [s for s in DISPLAY_LABELS if s not in labels]
    if missing:
        raise RuntimeError(f"模型类别表与预期不符，缺少：{missing}")
    return model, labels


def analyze(path: Path, model, labels: list[str], seconds: float):
    # librosa 在 Windows 上同时读取 WAV 和 MP3，不依赖 torchaudio.load / torchcodec。
    sr = int(model.config.sample_rate)
    audio, _ = librosa.load(str(path), sr=sr, mono=True, duration=seconds)
    if audio.size == 0:
        raise ValueError("音频为空")
    waveform = torch.from_numpy(audio).unsqueeze(0).float()
    with torch.inference_mode():
        result = model(waveform=waveform)
    # 模型同时预测多个事件；这些分数不是互斥类别的 softmax 概率。
    raw_scores = result["clipwise_output"][0].cpu().tolist()
    by_label = dict(zip(labels, raw_scores))
    events = {
        event: max(by_label[name] for name in names)
        for event, names in EVENT_LABELS.items()
    }
    best = max(events, key=events.get)
    top_all = sorted(by_label.items(), key=lambda item: item[1], reverse=True)[:6]
    return len(audio) / sr, by_label, events, best, top_all


def main():
    parser = argparse.ArgumentParser(description="CNN8-RNN 观众声音识别 V1")
    parser.add_argument("audio", nargs="?", help="单独测试文件，如 cheer6.wav；省略则测试全部")
    parser.add_argument("--seconds", type=float, default=8.0,
                        help="每条音频取前多少秒，默认 8 秒")
    args = parser.parse_args()
    if not (0.5 <= args.seconds <= 30.0):
        parser.error("--seconds 应在 0.5 到 30 之间")

    files = collect_audio(args.audio)
    if not files:
        print("未找到任何音频文件。")
        return 1
    print("=" * 72)
    print(f"CNN8-RNN V1 | 待测音频 {len(files)} 条 | 前 {args.seconds:g} 秒")
    print("模型：wsntxxn/cnn8rnn-audioset-sed | CPU 推理")
    print("=" * 72)
    started = perf_counter()
    model, labels = load_model()
    print(f"模型加载成功：{len(labels)} 种事件标签，采样率 {model.config.sample_rate} Hz。\n")

    total, correct, failed = 0, 0, 0
    for path in files:
        expect = expected_event(path.name)
        try:
            duration, raw, events, predicted, top = analyze(
                path, model, labels, args.seconds)
        except Exception as exc:
            failed += 1
            print(f"{path.name}：处理失败：{exc}", file=sys.stderr)
            continue
        total += 1
        if expect == predicted:
            correct += 1
        status = "符合" if expect == predicted else "不符" if expect else "无标签"
        print("-" * 72)
        print(f"{path.name}  |  实际输入 {duration:.2f} 秒  |  "
              f"预期 {CHINESE.get(expect, '未知')}  |  "
              f"预测 {CHINESE[predicted]} [{status}]")
        print("指定声音标签分数（多标签、可同时成立）：")
        for name in DISPLAY_LABELS:
            print(f"  {name:<38s} {raw[name]:.4f}")
        print("机器人事件分数（同一事件取其相关标签最高值）：")
        for name in ("positive", "negative", "neutral"):
            print(f"  {CHINESE[name]:<4s} {events[name]:.4f}")
        print("全部447类中最高的六项：")
        for label, score in top:
            print(f"  {label:<38s} {score:.4f}")

    print("=" * 72)
    print(f"成功处理：{total}，符合文件标签：{correct}，处理失败：{failed}")
    if total:
        print(f"本批文件标签符合率：{correct / total:.1%}")
    print(f"耗时：{perf_counter() - started:.1f} 秒")
    print("注意：模型是多标签检测；Crowd 可能与 Cheering/Booing 同时存在。")
    print("事件最高分归类仅用于 V1 探索，不是已校准的机器人动作触发策略。")
    print("本批数据也不能证明对新录音的泛化准确率。")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:
        print(f"\n启动失败：{type(error).__name__}: {error}", file=sys.stderr)
        sys.exit(1)
