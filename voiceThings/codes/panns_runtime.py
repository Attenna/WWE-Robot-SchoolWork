"""PANNs V3 离线推理。与原实验一样，将 codes 目录作为模块搜索路径。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

import ensemble_v3 as v3
import panns_svm_v1 as data

WINDOWS = v3.WINDOWS
SOUND_TO_EMOTION = data.SOUND_TO_EVENT
DIMENSION = 2048
MODEL_VERSION = "panns_dynamic_v3"
CHECKPOINT_SHA256 = "0dc499e40e9761ef5ea061ffc77697697f277f6a960894903df3ada000e34b31"


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def feature_config():
    return {"sample_rate": data.SAMPLE_RATE, "mono": True, "prefix_start": 0,
            "windows_seconds": list(WINDOWS), "pad_short_audio": False,
            "waveform_dtype": "float32", "embedding_dtype": "float64",
            "dimension": DIMENSION, "normalization": "L2"}


def load_encoder(checkpoint=data.CHECKPOINT):
    # 第三方库在缺少标签或权重不完整时可能下载，先核验本地文件。
    if not data.LABEL_CSV.is_file():
        raise FileNotFoundError(data.LABEL_CSV)
    if sha256(checkpoint) != CHECKPOINT_SHA256:
        raise ValueError("CNN14 权重 SHA-256 不符")
    import torch
    from panns_inference import AudioTagging
    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder = AudioTagging(checkpoint_path=str(checkpoint), device=device)
    if torch.cuda.is_available() and not str(encoder.device).startswith("cuda"):
        raise RuntimeError("CNN14 未加载到 CUDA")
    return encoder


def read_prefix(path, seconds):
    import librosa
    if seconds not in WINDOWS:
        raise ValueError(f"未知窗口 {seconds}")
    audio, _ = librosa.load(str(path), sr=data.SAMPLE_RATE, mono=True, duration=float(seconds))
    return audio


def embed_waveform(encoder, audio):
    """输入已经按 32 kHz 采样的单声道窗口。"""
    import torch
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim != 1 or not audio.size or not np.isfinite(audio).all():
        raise ValueError("单声道波形为空或无效")
    with torch.inference_mode():
        _, embedding = encoder.inference(audio[None, :])
    x = np.asarray(embedding, dtype=np.float64)
    if x.shape != (1, DIMENSION):
        raise ValueError(f"无效特征形状 {x.shape}")
    norm = np.linalg.norm(x)
    if not np.isfinite(x).all() or norm <= 1e-12:
        raise ValueError("无效 CNN14 特征")
    return x / norm


def file_feature(encoder, path, seconds):
    return embed_waveform(encoder, read_prefix(path, seconds))


class PannsRuntime:
    def __init__(self, encoder, pairs):
        if set(pairs) != set(WINDOWS):
            raise ValueError("分类器窗口不完整")
        self.encoder = encoder
        self.pairs = pairs

    def predict_window(self, path, seconds):
        """单次编码，同时记录两个分类头的实际输出。"""
        x = file_feature(self.encoder, path, seconds)
        emotion_head, sound_head = self.pairs[seconds]
        emotion = str(emotion_head.predict(x)[0])
        sound = str(sound_head.predict(x)[0])
        mapped = SOUND_TO_EMOTION[sound]
        agreement = emotion == mapped
        return dict(seconds=seconds, emotion_label=emotion, sound_label=sound,
                    sound_emotion=mapped, agreement=agreement, accepted=agreement,
                    final_event=v3.EVENT_API[emotion] if agreement else v3.REJECT)

    def predict_detailed(self, path):
        visits = []

        def predict(seconds):
            visit = self.predict_window(path, seconds)
            visits.append(visit)
            return visit["emotion_label"] if visit["agreement"] else v3.REJECT

        event, _ = v3.dynamic(predict)
        return v3.EVENT_API[event], visits

    def predict_file(self, path):
        """兼容原实验的最终 API 事件和内部标签轨迹。"""
        event, visits = self.predict_detailed(path)
        return event, [(v["seconds"], v["emotion_label"] if v["agreement"] else v3.REJECT)
                       for v in visits]

    @classmethod
    def load(cls, directory):
        """加载本项目导出的可信部署包。"""
        import joblib
        directory = Path(directory)
        config = json.loads((directory / "model.json").read_text(encoding="utf-8"))
        if (config["model_version"] != MODEL_VERSION or config["features"] != feature_config()
                or config["event_api"] != v3.EVENT_API or config["sound_to_event"] != data.SOUND_TO_EVENT
                or config["checkpoint"]["sha256"] != CHECKPOINT_SHA256):
            raise ValueError("部署配置与 V3 不一致")
        encoder = load_encoder(directory / config["checkpoint"]["path"])
        pairs = {}
        for seconds in WINDOWS:
            entry = config["classifiers"][str(seconds)]
            path = directory / entry["path"]
            if sha256(path) != entry["sha256"]:
                raise ValueError(f"分类器摘要不符 {path}")
            heads = joblib.load(path)
            for key, labels in (("event", data.EVENT_LABELS), ("sound", data.SOUND_LABELS)):
                head = heads[key]
                if head.n_features_in_ != DIMENSION or set(head.classes_) != set(labels):
                    raise ValueError(f"分类头不匹配 {seconds}s {key}")
            pairs[seconds] = heads["event"], heads["sound"]
        return cls(encoder, pairs)
