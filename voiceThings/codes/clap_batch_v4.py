"""CLAP V4: 21-audio study of window length and cautious event decisions.

Run in D:\\aVoiceTry with the project's .venv:
    python .\\codes\\clap_batch_v4.py
    python .\\codes\\clap_batch_v4.py cheer6.wav
    python .\\codes\\clap_batch_v4.py --margin 0.02

This is an OFFLINE experiment, not a live microphone listener.
The window sequence always uses the audio observed so far (from its start).
No recordings or old script files are modified and no result files are created.
"""

import argparse
from collections import defaultdict
from pathlib import Path
from time import perf_counter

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
SAMPLE_RATE = 48_000
WINDOW_SIZES = (3, 5, 8)
MAX_WINDOWS = 3  # 仅处理从开头起的最多 3 个连续窗口；不偷看整段声音的结尾
MIN_FINAL_SECONDS = 1.5  # 末尾不足此长度的残片不单独评估

# 与 V3 一致，避免把测试策略改动和候选描述改动混在一起。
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
LABELS = list(PROMPTS)
GROUPS = {
    "cheer": "欢呼",
    "boo": "嘘声",
    "applause": "掌声",
    "crowdsimple": "普通人群",
}
METHODS = ("V2单描述8秒", "V3多描述8秒", "V3多描述分段", "V4连续3秒", "V4连续5秒", "V4连续8秒")


def find_files(selected_name):
    if not VOICES.is_dir():
        raise FileNotFoundError(f"找不到音频目录：{VOICES}")

    if selected_name:
        requested = VOICES / selected_name
        # 禁止传入 voices 外部路径：本脚本仅测试项目素材。
        if requested.name != selected_name or not requested.is_file():
            raise FileNotFoundError(f"找不到指定音频：{requested}")
        name = requested.stem.lower()
        for prefix, label in GROUPS.items():
            suffix = name[len(prefix):] if name.startswith(prefix) else ""
            if suffix.isdecimal():
                return [(requested, label)]
        raise ValueError("文件名需要以 cheer、boo、applause 或 crowdsimple 开头并带编号")

    files = []
    for prefix, expected in GROUPS.items():
        candidates = sorted(
            (p for p in VOICES.iterdir()
             if p.is_file() and p.suffix.lower() in (".mp3", ".wav")
             and p.stem.lower().startswith(prefix)
             and p.stem.lower()[len(prefix):].isdecimal()),
            key=lambda p: (int(p.stem.lower()[len(prefix):]), p.suffix.lower()),
        )
        seen = set()
        for path in candidates:
            number = int(path.stem.lower()[len(prefix):])
            if number in seen:
                print(f"[提醒] {prefix}{number} 存在不同扩展名，跳过重复编号：{path.name}")
                continue
            seen.add(number)
            files.append((path, expected))
    return files


def load_model():
    if not MODEL_DIR.is_dir():
        raise FileNotFoundError(f"找不到本地模型：{MODEL_DIR}")
    print("加载本地 CLAP 模型及文本向量……")
    processor = ClapProcessor.from_pretrained(str(MODEL_DIR), local_files_only=True)
    model = ClapModel.from_pretrained(str(MODEL_DIR), local_files_only=True)
    model.eval()

    phrases = [prompt for prompts in PROMPTS.values() for prompt in prompts]
    text_inputs = processor(text=phrases, padding=True, return_tensors="pt")
    with torch.inference_mode():
        text_vectors = F.normalize(model.get_text_features(**text_inputs), dim=-1)

    # 每类第 1 条提示词：V2；每类 4 条提示词均值：V3 / V4。
    baseline = torch.stack([text_vectors[i * 4] for i in range(len(LABELS))])
    ensemble = torch.stack([
        text_vectors[i * 4:(i + 1) * 4].mean(dim=0)
        for i in range(len(LABELS))
    ])
    ensemble = F.normalize(ensemble, dim=-1)
    return processor, model, baseline, ensemble


def encode_segment(samples, processor, model):
    if len(samples) == 0:
        raise ValueError("音频片段为空")
    inputs = processor(
        audio=samples, sampling_rate=SAMPLE_RATE, return_tensors="pt", padding=True
    )
    with torch.inference_mode():
        features = model.get_audio_features(**inputs)
    return F.normalize(features, dim=-1)[0]


def segments_start_middle_end(samples, seconds):
    """重现 V3 的离线取样法：开头、中间、结尾（可能重叠）。"""
    total_samples = len(samples)
    n = seconds * SAMPLE_RATE
    if total_samples <= n:
        return [(0.0, samples)]
    last = (total_samples - n) / SAMPLE_RATE
    offsets = sorted(set((0.0, round(last / 2, 2), round(last, 2))))
    return [(offset, samples[int(offset * SAMPLE_RATE):int(offset * SAMPLE_RATE) + n])
            for offset in offsets]


def segments_causal(samples, seconds):
    """模拟依次取得的窗口：0-3、3-6、6-9 秒等，不能看到将来的声音。"""
    n = seconds * SAMPLE_RATE
    output = []
    for idx in range(MAX_WINDOWS):
        start = idx * n
        if start >= len(samples):
            break
        piece = samples[start:start + n]
        # 最后一段极短残片不单独评估，避免纯边界截断。
        if idx > 0 and len(piece) / SAMPLE_RATE < MIN_FINAL_SECONDS:
            break
        output.append((start / SAMPLE_RATE, piece))
    return output


def top_info(scores):
    values, indices = torch.topk(scores, k=2)
    best = int(indices[0])
    runner_up = int(indices[1])
    return {
        "label": LABELS[best],
        "top": float(values[0]),
        "second": float(values[1]),
        "gap": float(values[0] - values[1]),
        "runner_up": LABELS[runner_up],
    }


def cautious_decision(scores_list, min_margin):
    """均值相似度 + 时序多数票；差距太小则不触发角色化动作。"""
    averaged = torch.stack(scores_list).mean(dim=0)
    info = top_info(averaged)
    votes = [top_info(x)["label"] for x in scores_list]
    support = votes.count(info["label"])
    enough_votes = support >= (len(votes) // 2 + 1)
    reliable = info["gap"] >= min_margin and enough_votes
    info["decision"] = info["label"] if reliable else "不确定"
    info["votes"] = votes
    info["vote_count"] = support
    return info


def analyze(path, processor, model, baseline, ensemble, margin):
    # 只解码一次，避免长音频反复读取；当前测试文件最长约 136 秒。
    audio, _ = librosa.load(str(path), sr=SAMPLE_RATE, mono=True)
    if len(audio) == 0:
        raise ValueError("音频内容为空")
    duration = len(audio) / SAMPLE_RATE

    # 同一条文件中相同窗口只算一次嵌入，减少 CPU 推理次数。
    feature_cache = {}

    def feature(offset, piece):
        key = (round(offset, 4), len(piece))
        if key not in feature_cache:
            feature_cache[key] = encode_segment(piece, processor, model)
        return feature_cache[key]

    old_segments = segments_start_middle_end(audio, 8)
    first_vector = feature(*old_segments[0])
    v2 = top_info(first_vector @ baseline.T)
    v3_single = top_info(first_vector @ ensemble.T)
    v3_segments = [feature(offset, piece) @ ensemble.T
                   for offset, piece in old_segments]
    v3_multi = top_info(torch.stack(v3_segments).mean(dim=0))

    results = {
        "V2单描述8秒": v2["label"],
        "V3多描述8秒": v3_single["label"],
        "V3多描述分段": v3_multi["label"],
    }
    details = {}
    for window in WINDOW_SIZES:
        pieces = segments_causal(audio, window)
        scores = [feature(offset, piece) @ ensemble.T for offset, piece in pieces]
        info = cautious_decision(scores, margin)
        results[f"V4连续{window}秒"] = info["decision"]
        details[window] = info

    return duration, results, details


def main():
    parser = argparse.ArgumentParser(description="CLAP V4 声音分类与短窗口分析")
    parser.add_argument("audio", nargs="?", help="可选，指定单条音频，例如 cheer6.wav")
    parser.add_argument("--margin", type=float, default=0.03,
                        help="不确定判断的相似度差距阈值，默认 0.03，仅供实验")
    args = parser.parse_args()
    if args.margin < 0:
        parser.error("--margin 不能小于 0")

    files = find_files(args.audio)
    if not files:
        print("没有找到要测试的音频文件")
        return
    print("=" * 70)
    print(f"CLAP V4 | 音频数：{len(files)} | 3/5/8 秒连续窗口")
    print(f"不确定相似度差距阈值：{args.margin:.3f}（实验值，未校准）")
    print("=" * 70)
    processor, model, baseline, ensemble = load_model()
    started = perf_counter()

    # stats[method][expected] = {'correct':..., 'wrong':..., 'abstain':...}
    stats = {method: defaultdict(lambda: {"correct": 0, "wrong": 0, "abstain": 0})
             for method in METHODS}
    completed, failed = 0, 0
    for path, expected in files:
        print(f"\n{'-' * 70}\n{path.name}  |  预期：{expected}")
        try:
            duration, results, details = analyze(
                path, processor, model, baseline, ensemble, args.margin
            )
            completed += 1
            print(f"音频长度：{duration:.1f} 秒")
            for method in METHODS:
                pred = results[method]
                if pred == "不确定":
                    outcome = "abstain"
                    label = "暂不触发"
                elif pred == expected:
                    outcome = "correct"
                    label = "符合"
                else:
                    outcome = "wrong"
                    label = "不符"
                stats[method][expected][outcome] += 1
                print(f"  {method:<17} -> {pred:<5} [{label}]")

            # 显示分数差距：数值为单位化音频/文本向量的余弦相似度。
            for window in WINDOW_SIZES:
                info = details[window]
                timeline = " → ".join(info["votes"])
                print(
                    f"  {window}s窗口：逐窗 [{timeline}] | "
                    f"第一名 {info['label']}={info['top']:.4f} | "
                    f"第二名 {info['runner_up']}={info['second']:.4f} | "
                    f"差距={info['gap']:.4f}"
                )
        except Exception as exc:
            failed += 1
            print(f"  [失败] {type(exc).__name__}: {exc}")

    print("\n" + "=" * 70)
    print("汇总：符合 / 不符 / 不确定（不确定的样本不算正确）")
    print("=" * 70)
    for method in METHODS:
        print(f"\n{method}")
        c = w = a = 0
        for category in GROUPS.values():
            s = stats[method][category]
            c += s["correct"]
            w += s["wrong"]
            a += s["abstain"]
            print(f"  {category:<6} {s['correct']} / {s['wrong']} / {s['abstain']}")
        n = c + w + a
        print(f"  合计：{c}/{n} 符合，{w} 不符，{a} 不确定")
        if n:
            print(f"  全样本符合率：{c / n * 100:.1f}% | "
                  f"覆盖率：{(c + w) / n * 100:.1f}%")

    print(f"\n成功处理：{completed} 条；失败：{failed} 条")
    print(f"运行耗时：{perf_counter() - started:.1f} 秒")
    print("\n注意：这是现有素材上的离线对照，未使用独立测试集。")
    print("'不确定' 阈值未经校准，不能直接当成正式机器人的安全判断。")
    print("CLAP 相似度不等于类别正确率；3/5/8 秒窗口会被模型内部补齐。")


if __name__ == "__main__":
    main()
