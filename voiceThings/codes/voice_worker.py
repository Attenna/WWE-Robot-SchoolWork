"""独立声音进程：只接受内置素材的单文件 JSONL 请求。"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys
from threading import Lock
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
EVENTS = ("crowd_positive", "crowd_negative", "crowd_neutral", "no_action")


class RequestError(ValueError):
    """可安全返回给客户端的错误码。"""


def emit(stream, kind, **fields):
    message = {"schema_version": 1, "type": kind, **fields}
    print(json.dumps(message, ensure_ascii=True, allow_nan=False), file=stream, flush=True)


def checked_file(root, name, row, sha256):
    path = root / name
    if path.resolve().parent != root:
        raise RequestError("invalid_path")
    if not path.is_file():
        raise RequestError("missing_file")
    if sha256(path) != row["sha256"]:
        raise RequestError("hash_mismatch")
    return path


class Worker:
    def __init__(self, directory, audio_root):
        import panns_runtime as rt

        self.root = audio_root.resolve(strict=True)
        config = json.loads((directory / "model.json").read_bytes())
        labels = config["labels_csv"]
        if (Path(labels["path"]).expanduser().resolve() != rt.data.LABEL_CSV.resolve()
                or rt.sha256(rt.data.LABEL_CSV) != labels["sha256"]):
            raise ValueError("invalid labels CSV")
        manifest = json.loads((ROOT / "deployment/panns_dynamic_v3/training_manifest.json").read_bytes())
        self.files = {}
        self.sha256 = rt.sha256
        for row in manifest["files"]:
            name = row["filename"]
            if (Path(name).name != name or row["path"] != f"voices/{name}"
                    or name in self.files or row["event"] != rt.data.SOUND_TO_EVENT[row["sound"]]):
                raise ValueError("invalid manifest row")
            checked_file(self.root, name, row, self.sha256)
            self.files[name] = row
        formats = Counter(Path(name).suffix.lower() for name in self.files)
        if (formats != {".mp3": 14, ".wav": 7}
                or len({row["group"] for row in self.files.values()}) != 20
                or self.files["applause2.mp3"]["group"] != self.files["applause5.mp3"]["group"]):
            raise ValueError("invalid training set")
        start = perf_counter()
        self.runtime = rt.PannsRuntime.load(directory)
        self.load_ms = (perf_counter() - start) * 1000
        self.seq = 0

    def predict(self, name, request_id):
        start = perf_counter()
        if not isinstance(name, str) or not name:
            raise RequestError("missing_file_field")
        if name not in self.files:
            raise RequestError("file_not_allowed")
        path = checked_file(self.root, name, self.files[name], self.sha256)
        event, visits = self.runtime.predict_detailed(path)
        if event not in EVENTS:
            raise ValueError("unexpected runtime event")
        self.seq += 1
        last = visits[-1]
        return {"request_id": request_id, "seq": self.seq, "input_kind": "file_replay",
                "source_file": name, "final_event": event, "exit_window": last["seconds"],
                "emotion_label": last["emotion_label"], "sound_emotion": last["sound_emotion"],
                "sound_label": last["sound_label"], "prediction_trace": visits,
                "file": name, "event": event, "accepted": event != "no_action",
                "visited_windows": [v["seconds"] for v in visits],
                "trace": [{"seconds": v["seconds"], "event": v["final_event"]} for v in visits],
                "duration_ms": (perf_counter() - start) * 1000}


def prediction_response(worker, name, request_id):
    try:
        result = worker.predict(name, request_id)
    except Exception as exc:
        code = str(exc) if isinstance(exc, RequestError) else "prediction_failed"
        print(f"prediction: {type(exc).__name__} ({code})", file=sys.stderr)
        return "error", dict(request_id=request_id, code=code)
    return "result", result


def commands():
    for line in sys.stdin.buffer:
        try:
            yield json.loads(line.decode("utf-8")), None
        except (ValueError, RecursionError):
            yield None, "invalid_json"


def serve(worker, stream):
    lock = Lock()
    busy = False

    def predict(name, request_id):
        nonlocal busy
        kind, fields = prediction_response(worker, name, request_id)
        with lock:
            busy = False
            emit(stream, kind, **fields)

    # 独立读命令，正在推理时立即回复 busy，禁止积压第二条预测。
    with ThreadPoolExecutor(max_workers=1) as executor:
        for request, error in commands():
            with lock:
                if error or not isinstance(request, dict) or not isinstance(request.get("type"), str):
                    emit(stream, "error", code=error or "missing_type")
                    continue
                kind = request["type"]
                request_id = request.get("request_id")
                if kind == "shutdown":
                    break
                if kind not in ("ping", "predict_file"):
                    emit(stream, "error", code="unknown_type",
                         request_id=request_id if isinstance(request_id, str) else None)
                elif not isinstance(request_id, str) or not request_id:
                    emit(stream, "error", code="missing_request_id")
                elif kind == "ping":
                    emit(stream, "pong", request_id=request_id)
                elif busy:
                    emit(stream, "error", request_id=request_id, code="busy")
                else:
                    busy = True
                    executor.submit(predict, request.get("file"), request_id)
    emit(stream, "stopped", status="ok")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deployment-dir", type=Path, default=ROOT / "deployment/panns_dynamic_v3")
    parser.add_argument("--audio-root", type=Path, default=ROOT / "voices")
    args = parser.parse_args()
    stream = sys.stdout
    with redirect_stdout(sys.stderr):
        try:
            worker = Worker(args.deployment_dir, args.audio_root)
        except Exception as exc:
            print(f"startup failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            emit(stream, "error", code="startup_failed")
            return 1
        try:
            emit(stream, "ready", status="ready", model="panns_dynamic_v3", load_ms=worker.load_ms)
            return serve(worker, stream)
        finally:
            del worker
            import torch
            torch.cuda.empty_cache()


if __name__ == "__main__":
    raise SystemExit(main())
