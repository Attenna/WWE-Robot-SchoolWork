"""训练全量部署分类器。默认仅内存训练，显式 --export 才写出新包。"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import joblib
import numpy as np

import ensemble_v3 as v3
import panns_svm_v1 as data
import panns_runtime as rt

# 首次只读核查时，按文件名排序后计算的素材清单摘要。
AUDIO_SET_SHA256 = "caa41a27ff0b5f05397599833482e92f6b54d3ebda63ab90e4cbd1a337b4196f"


def collect_inputs():
    rows, missing = data.collect_audio()
    if missing or len(rows) != 21 or len({row["group"] for row in rows}) != 20:
        raise ValueError(f"素材数量或来源组异常，缺失 {missing}")
    manifest = []
    for row in rows:
        path = row["path"]
        manifest.append({**row, "path": path.relative_to(data.ROOT_DIR).as_posix(),
                         "bytes": path.stat().st_size, "sha256": rt.sha256(path)})
    lines = [f"{Path(item['path']).name} {item['sha256']}\n"
             for item in sorted(manifest, key=lambda item: item["path"])]
    if hashlib.sha256("".join(lines).encode()).hexdigest() != AUDIO_SET_SHA256:
        raise ValueError("训练素材与首次核查摘要不一致")
    return rows, manifest


def train(rows):
    encoder = rt.load_encoder()
    sound = np.array([row["sound"] for row in rows])
    event = np.array([row["event"] for row in rows])
    pairs = {}
    for seconds in rt.WINDOWS:
        x = np.concatenate([rt.file_feature(encoder, row["path"], seconds) for row in rows])
        if x.shape != (21, rt.DIMENSION) or not np.allclose(np.linalg.norm(x, axis=1), 1):
            raise ValueError(f"{seconds} 秒训练特征无效")
        pairs[seconds] = v3.fit_pair(x, sound, event)
        print(f"{seconds}s {x.shape}，已训练两个分类头")
    return rt.PannsRuntime(encoder, pairs)


def replay(runtime, rows):
    records = {}
    for row in rows:
        path = row["path"]
        windows = {}
        for seconds, pair in runtime.pairs.items():
            x = rt.file_feature(runtime.encoder, path, seconds)
            windows[str(seconds)] = {"event_head": str(pair[0].predict(x)[0]),
                                     "sound_head": str(pair[1].predict(x)[0]),
                                     "decision": v3.classify(pair, x)}
        event, trace = runtime.predict_file(path)
        records[path.name] = {"windows": windows, "event": event, "trace": trace}
    return records


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def export_new(directory, runtime, rows, manifest):
    directory = directory.resolve()
    if directory.exists():
        raise FileExistsError(directory)
    before = replay(runtime, rows)
    directory.parent.mkdir(parents=True, exist_ok=True)
    # 同一文件系统临时组包，核验完成再发布。临时包与目标包深度相同。
    with TemporaryDirectory(dir=directory.parent) as temp:
        stage = Path(temp)
        (stage / "classifiers").mkdir()
        classifiers = {}
        for seconds, (event, sound) in runtime.pairs.items():
            relative = f"classifiers/window_{seconds}s.joblib"
            path = stage / relative
            with path.open("xb") as stream:
                joblib.dump({"event": event, "sound": sound}, stream)
            classifiers[str(seconds)] = {"path": relative, "sha256": rt.sha256(path)}
        packages = ("numpy", "scipy", "torch", "torchaudio", "librosa", "scikit-learn",
                    "joblib", "panns-inference", "soundfile", "soxr", "torchlibrosa")
        config = {"model_version": rt.MODEL_VERSION,
                  "exported_at": datetime.now(timezone.utc).isoformat(),
                  "features": rt.feature_config(), "sound_to_event": data.SOUND_TO_EVENT,
                  "event_api": v3.EVENT_API, "classifiers": classifiers,
                  "checkpoint": {"path": Path(os.path.relpath(data.CHECKPOINT, stage)).as_posix(),
                                 "sha256": rt.CHECKPOINT_SHA256},
                  "svm": runtime.pairs[2][0].get_params(),
                  "python": platform.python_version(),
                  "dependencies": {name: version(name) for name in packages}}
        write_json(stage / "model.json", config)
        write_json(stage / "training_manifest.json",
                   {"audio_set_sha256": AUDIO_SET_SHA256, "files": manifest})
        after = replay(rt.PannsRuntime.load(stage), rows)
        for name in before:
            if before[name] != after[name]:
                raise ValueError(f"重载预测不一致 {name}: {before[name]} / {after[name]}")
        if collect_inputs()[1] != manifest:
            raise ValueError("训练期间素材发生变化")
        write_json(stage / "verification.json", {
            "reference_logo_reported": {"correct": 17, "wrong": 0, "rejected": 4},
            "training_replay": after, "window_mismatches": 0, "trace_mismatches": 0})
        # Windows 的 rename 在目标已存在时失败，保留并发创建的目标。
        stage.rename(directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, metavar="NEW_DIRECTORY", help="导出至新目录")
    args = parser.parse_args()
    if args.export is not None and args.export.exists():
        raise FileExistsError(args.export)
    rows, manifest = collect_inputs()
    runtime = train(rows)
    if args.export is not None:
        export_new(args.export, runtime, rows, manifest)


if __name__ == "__main__":
    main()
