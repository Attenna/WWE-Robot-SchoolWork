r"""CLAP V2.1 | 机器人观众反馈事件识别（离线实验）

项目目录（文件名已确认）：
    D:/aVoiceTry/codes/clap_v2_1.py
    D:/aVoiceTry/voices/*.mp3, *.wav

运行：
    python .\codes\clap_v2_1.py
    python .\codes\clap_v2_1.py cheer6.wav
    python .\codes\clap_v2_1.py --window 5 --margin 0.03

核心变化：
    欢呼、掌声 -> positive（正面反馈）
    嘘声       -> negative（负面反馈）
    普通人群声 -> neutral （中性反馈）
    安静、模糊 -> unknown （不触发角色化动作）

保留模型原始五类输出，合并只发生在机器人交互事件层。
使用 CLAP 本地权重，不训练模型、不更改原始音频、不覆盖旧版本。
V3 开头/中间/结尾是离线对照；V2.1 连续窗口按时间顺序读取，
但本脚本仍是离线文件实验，不是实时麦克风监听器。
"""

import argparse
import re
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import librosa
import torch
import torch.nn.functional as F
from transformers import ClapModel, ClapProcessor


ROOT = Path(__file__).resolve().parent.parent
VOICES_DIR = ROOT / "voices"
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
MAX_WINDOWS = 3
MIN_LAST_WINDOW_SECONDS = 1.5

# 沿用之前的候选描述，确保对照结果有意义。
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
LABELS = tuple(PROMPTS)

# 声音标签到机器人事件的映射：注意这是应用层合并，不是修改模型预测。
EVENT_BY_LABEL = {
    "欢呼": "positive",
    "掌声": "positive",
    "嘘声": "negative",
    "普通人群": "neutral",
    "安静背景": "unknown",
}
EVENT_CN = {
    "positive": "正面反馈",
    "negative": "负面反馈",
    "neutral": "中性反馈",
    "unknown": "不确定/安静",
}
EVENT_TYPE = {
    "positive": "crowd_positive",
    "negative": "crowd_negative",
    "neutral": "crowd_neutral",
    "unknown": "no_action",
}

# 必须把 cheer6 也计入；从实际文件名读取，不固定 1～5。
FILE_PREFIX = {
    "cheer": "positive",
    "applause": "positive",
    "boo": "negative",
    "crowdsimple": "neutral",
}
FILENAME_RE = re.compile(
    r"^(cheer|applause|boo|crowdsimple)(\d+)\.(mp3|wav)$", re.I
)
STRATEGIES = ("V2首段映射", "V3分段映射", "V2.1短窗审慎")


def list_audio_files(single):
    if not VOICES_DIR.is_dir():
        raise FileNotFoundError(f"音频文件夹不存在：{VOICES_DIR}")

    if single is not None:
        # 只允许 voices 中的文件名，避免意外读取其它目录。
        if Path(single).name != single:
            raise ValueError("请只提供音频文件名，例如 cheer6.wav")
        path = VOICES_DIR / single
        if not path.is_file():
            raise FileNotFoundError(f"找不到音频：{path}")
        match = FILENAME_RE.fullmatch(path.name)
        if match is None:
            raise ValueError("文件名必须类似 cheer6.wav、boo2.wav 或 applause1.mp3")
        return [(path, FILE_PREFIX[match.group(1).lower()])]

    found = []
    for path in VOICES_DIR.iterdir():
        if not path.is_file():
            continue
        match = FILENAME_RE.fullmatch(path.name)
        if match:
            prefix = match.group(1).lower()
            number = int(match.group(2))
            found.append((path, FILE_PREFIX[prefix], prefix, number))

    order = {prefix: index for index, prefix in enumerate(FILE_PREFIX)}
    found.sort(key=lambda item: (order[item[2]], item[3], item[0].suffix.lower()))

    result = []
    seen = set()
    for path, expected, prefix, number in found:
        identity = (prefix, number)
        if identity in seen:
            print(f"[提醒] 同编号存在多个格式，跳过：{path.name}")
            continue
        seen.add(identity)
        result.append((path, expected))
    return result


def load_clap():
    if not MODEL_DIR.is_dir():
        raise FileNotFoundError(
            f"本地 CLAP 模型不存在：{MODEL_DIR}\n"
            "请检查之前 ModelScope 下载成功时打印的 MODEL_DIR 路径。"
        )
    print("正在加载本地 CLAP 模型和英文文本向量……")
    processor = ClapProcessor.from_pretrained(str(MODEL_DIR), local_files_only=True)
    model = ClapModel.from_pretrained(str(MODEL_DIR), local_files_only=True)
    model.eval()

    phrases = [sentence for group in PROMPTS.values() for sentence in group]
    input_text = processor(text=phrases, padding=True, return_tensors="pt")
    with torch.inference_mode():
        features = F.normalize(model.get_text_features(**input_text), dim=-1)

    # 旧版单描述基线及 V3 多描述平均嵌入；无需重复编码文本。
    single = torch.stack([features[4 * i] for i in range(len(LABELS))])
    ensemble = torch.stack([
        features[4 * i:4 * (i + 1)].mean(dim=0)
        for i in range(len(LABELS))
    ])
    ensemble = F.normalize(ensemble, dim=-1)
    return processor, model, single, ensemble


def get_audio_features(samples, processor, model):
    if len(samples) == 0:
        raise ValueError("音频片段为空")
    x = processor(
        audio=samples,
        sampling_rate=SAMPLE_RATE,
        return_tensors="pt",
        padding=True,
    )
    with torch.inference_mode():
        vector = model.get_audio_features(**x)
    return F.normalize(vector, dim=-1)[0]


def v3_segments(samples):
    """离线对照：8 秒窗口取开头、中间、结尾；窗口可重叠。"""
    window_size = 8 * SAMPLE_RATE
    if len(samples) <= window_size:
        return [(0.0, samples)]
    end = (len(samples) - window_size) / SAMPLE_RATE
    offsets = sorted(set((0.0, round(end / 2, 2), round(end, 2))))
    return [
        (offset, samples[int(offset * SAMPLE_RATE):int(offset * SAMPLE_RATE) + window_size])
        for offset in offsets
    ]


def consecutive_segments(samples, seconds):
    """连续获取最多 3 个窗口，不使用音频末尾的未来信息。"""
    width = seconds * SAMPLE_RATE
    result = []
    for i in range(MAX_WINDOWS):
        start = i * width
        if start >= len(samples):
            break
        piece = samples[start:start + width]
        if i > 0 and len(piece) / SAMPLE_RATE < MIN_LAST_WINDOW_SECONDS:
            break
        result.append((start / SAMPLE_RATE, piece))
    return result


def raw_prediction(five_scores):
    index = int(torch.argmax(five_scores))
    label = LABELS[index]
    return label, EVENT_BY_LABEL[label]


def merge_event_scores(five_scores):
    """合并后的事件相似度，positive 取欢呼/掌声最大值，避免双类别加分。"""
    values = dict(zip(LABELS, (float(v) for v in five_scores)))
    return {
        "positive": max(values["欢呼"], values["掌声"]),
        "negative": values["嘘声"],
        "neutral": values["普通人群"],
        "unknown": values["安静背景"],
    }


def cautious_event(five_scores_by_window, margin):
    """事件层投票与差距门槛；未校准，现阶段仅用于实验。"""
    per_window = [merge_event_scores(scores) for scores in five_scores_by_window]
    events = list(EVENT_CN)
    averaged = {
        event: sum(scores[event] for scores in per_window) / len(per_window)
        for event in events
    }
    ordered = sorted(events, key=lambda event: averaged[event], reverse=True)
    best, second = ordered[:2]
    gap = averaged[best] - averaged[second]
    votes = [max(events, key=lambda event: scores[event]) for scores in per_window]
    votes_for_best = votes.count(best)
    enough_votes = votes_for_best >= len(votes) // 2 + 1

    # 安静背景、未达阈值或时序结果不一致：暂时不给角色化动作。
    decision = best if best != "unknown" and gap >= margin and enough_votes else "unknown"
    return {
        "decision": decision,
        "top_event": best,
        "top_score": averaged[best],
        "second_event": second,
        "second_score": averaged[second],
        "gap": gap,
        "votes": votes,
        "mean_scores": averaged,
    }


def analyze(path, processor, model, baseline, ensemble, seconds, margin):
    audio, _ = librosa.load(str(path), sr=SAMPLE_RATE, mono=True)
    if len(audio) == 0:
        raise ValueError("音频为空")
    duration = len(audio) / SAMPLE_RATE

    cache = {}

    def encode(offset, clip):
        key = (round(offset, 4), len(clip))
        if key not in cache:
            cache[key] = get_audio_features(clip, processor, model)
        return cache[key]

    # V2 旧版首段、V3 开头/中间/结尾（仅用于离线对照）。
    old_pieces = v3_segments(audio)
    first_vector = encode(*old_pieces[0])
    old_label, old_event = raw_prediction(first_vector @ baseline.T)
    v3_scores = torch.stack([
        encode(offset, piece) @ ensemble.T for offset, piece in old_pieces
    ]).mean(dim=0)
    v3_label, v3_event = raw_prediction(v3_scores)

    # V2.1：时间顺序处理短窗；在“事件层”合并欢呼与掌声后再判定差距。
    slices = consecutive_segments(audio, seconds)
    series = [encode(offset, piece) @ ensemble.T for offset, piece in slices]
    cautious = cautious_event(series, margin)

    return {
        "duration": duration,
        "raw_v2": old_label,
        "raw_v3": v3_label,
        "events": {
            "V2首段映射": old_event,
            "V3分段映射": v3_event,
            "V2.1短窗审慎": cautious["decision"],
        },
        "cautious": cautious,
    }


def pretty_event(event):
    return f"{EVENT_CN[event]}({event})"


def report_summary(stats, total, failure):
    print("\n" + "=" * 76)
    print("汇总：符合 / 误判 / 不确定；不确定不计入正确")
    print("=" * 76)
    for strategy in STRATEGIES:
        correct = wrong = unknown = 0
        print(f"\n{strategy}")
        for expected in ("positive", "negative", "neutral"):
            counts = stats[strategy][expected]
            a, b, c = counts["correct"], counts["wrong"], counts["unknown"]
            print(f"  {EVENT_CN[expected]:<6} {a} 符合 / {b} 误判 / {c} 不确定")
            correct += a
            wrong += b
            unknown += c
        n = correct + wrong + unknown
        print(f"  总计：{correct}/{n} 符合，{wrong} 误判，{unknown} 不确定")
        if n:
            print(f"  全样本符合率：{correct / n * 100:.1f}%")
            print(f"  覆盖率：{(n - unknown) / n * 100:.1f}%")
            if n > unknown:
                print(f"  已分类样本符合率：{correct / (n - unknown) * 100:.1f}%")
    print(f"\n成功处理：{total} 条；失败：{failure} 条")
    print("注意：本批结果受当前录音标签及样本选择影响，不代表新场景准确率。")
    print("相似度差距阈值未经校准；目前仍是离线实验，不是实时麦克风推理。")


def main():
    parser = argparse.ArgumentParser(description="CLAP V2.1 观众声音 → 机器人反馈事件")
    parser.add_argument("audio", nargs="?", help="可选：单条音频，例如 cheer6.wav")
    parser.add_argument("--window", type=int, default=3, choices=[3, 5, 8],
                        help="V2.1 连续窗口时长，默认 3 秒")
    parser.add_argument("--margin", type=float, default=0.03,
                        help="事件相似度差距阈值，默认 0.03（未校准）")
    args = parser.parse_args()
    if not 0 <= args.margin <= 1:
        parser.error("--margin 必须在 0 到 1 之间")

    paths = list_audio_files(args.audio)
    if not paths:
        print(f"未找到可测试的音频，请检查 {VOICES_DIR}")
        return

    print("=" * 76)
    print(f"CLAP V2.1 | 声音标签合并为机器人事件 | 音频数：{len(paths)}")
    print(f"连续窗口：{args.window} 秒 × 最多 {MAX_WINDOWS} 段；相似度差距阈值：{args.margin:.3f}")
    print("正面 = 欢呼或掌声；负面 = 嘘声；中性 = 普通人群；不确定 = 不触发")
    print("=" * 76)
    processor, model, baseline, ensemble = load_clap()
    start = perf_counter()

    stats = {
        strategy: defaultdict(lambda: {"correct": 0, "wrong": 0, "unknown": 0})
        for strategy in STRATEGIES
    }
    total = failed = 0
    for path, expected in paths:
        print(f"\n{'-' * 76}\n{path.name} | 预期：{pretty_event(expected)}")
        try:
            outcome = analyze(
                path, processor, model, baseline, ensemble,
                args.window, args.margin
            )
            total += 1
            print(f"长度：{outcome['duration']:.1f} 秒")
            print(f"  原始五类预测：V2={outcome['raw_v2']}；V3={outcome['raw_v3']}")
            for strategy in STRATEGIES:
                event = outcome["events"][strategy]
                status = "unknown" if event == "unknown" else (
                    "correct" if event == expected else "wrong"
                )
                stats[strategy][expected][status] += 1
                display = {"correct": "符合", "wrong": "误判", "unknown": "暂不触发"}[status]
                print(f"  {strategy:<13} -> {pretty_event(event):<23} [{display}]")

            detail = outcome["cautious"]
            votes = " → ".join(EVENT_CN[event] for event in detail["votes"])
            print(f"  逐窗事件：{votes}")
            print(
                f"  事件相似度前二：{EVENT_CN[detail['top_event']]}={detail['top_score']:.4f}；"
                f"{EVENT_CN[detail['second_event']]}={detail['second_score']:.4f}；"
                f"差距={detail['gap']:.4f}"
            )
            print(f"  机器人输出事件：{EVENT_TYPE[outcome['events']['V2.1短窗审慎']]}")
        except Exception as error:
            failed += 1
            print(f"  [失败] {type(error).__name__}: {error}")

    report_summary(stats, total, failed)
    print(f"程序耗时：{perf_counter() - start:.1f} 秒")


if __name__ == "__main__":
    main()
