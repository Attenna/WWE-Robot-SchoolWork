"""独立声音进程的 JSONL 通信。主线程每步只取最新结果。"""
import json
import math
import os
from pathlib import Path
from queue import Queue, Full, Empty
import subprocess
from threading import Event, Lock, Thread
import time


ROOT = Path(__file__).resolve().parents[1]
EVENTS = ("crowd_positive", "crowd_negative", "crowd_neutral", "no_action")
SOUND_EMOTIONS = {"cheering": "positive", "applause": "positive", "booing": "negative", "crowd": "neutral"}


def _result_detail(msg, filename):
    visits = msg["prediction_trace"]
    windows = [visit["seconds"] for visit in visits]
    if windows not in ([2], [2, 4], [2, 4, 8]):
        raise ValueError("invalid prediction windows")
    for index, visit in enumerate(visits):
        mapped = SOUND_EMOTIONS[visit["sound_label"]]
        emotion = visit["emotion_label"]
        agree = mapped == emotion
        event = f"crowd_{emotion}" if agree else "no_action"
        if (emotion not in SOUND_EMOTIONS.values() or visit["sound_emotion"] != mapped
                or visit["agreement"] is not agree or visit["accepted"] is not agree
                or visit["final_event"] != event or (agree and index < len(visits) - 1)):
            raise ValueError("invalid head decision")
    last = visits[-1]
    duration = msg["duration_ms"]
    if (msg["source_file"] != filename or msg["final_event"] != last["final_event"]
            or msg["accepted"] is not last["accepted"] or msg["exit_window"] != windows[-1]
            or (not last["accepted"] and windows[-1] != 8)
            or any(msg[k] != last[k] for k in ("emotion_label", "sound_label", "sound_emotion"))
            or type(duration) not in (int, float) or not math.isfinite(duration) or duration < 0):
        raise ValueError("invalid prediction summary")
    return {key: msg[key] for key in ("source_file", "final_event", "exit_window", "emotion_label",
                                      "sound_label", "sound_emotion", "prediction_trace", "duration_ms")}


class AudioBridge:
    def __init__(self, python=None, logger=None):
        self.logger = logger
        self._closing = False
        self._offline_reported = False
        default = Path(os.environ.get("LOCALAPPDATA", "")) / "venvs/g1-wwe-audio-py311/Scripts/python.exe"
        self.python = Path(python or os.environ.get("G1_AUDIO_PYTHON") or default)
        self.process = None
        self.threads = []
        self.handshake = Event()
        self.online = False
        self.last_error = None
        self.last_stderr = ""
        self.last_pong = None
        self.dropped = 0
        self.failed_request = None
        self.deadline = 0.0
        self.session_id = 0
        self._serial = 0
        self._last_seq = 0
        self._pending = {}
        self._prediction = None
        self._latest = None
        self._lock = Lock()
        self._write_lock = Lock()
        self._commands = Queue(maxsize=64)

    @property
    def is_alive(self):
        return self.online

    def _log(self, kind, **fields):
        if self.logger is not None:
            fields.setdefault("session_id", self.session_id)
            return self.logger.emit(kind, **fields)

    def _offline(self):
        if not self._closing and not self._offline_reported:
            self._offline_reported = True
            self._log("audio_worker_offline", message=self.last_error or self.last_stderr or "Worker unavailable")

    def _end_prediction(self, reason):
        if self._prediction:
            session, rid = self._prediction
            self.failed_request = rid
            self._log("audio_request_error", session_id=session, request_id=rid,
                      source_file=self._pending[rid]["file"], message=reason)
            self._prediction = None

    @property
    def busy(self):
        with self._lock:
            return self._prediction is not None

    def start(self, timeout=30):
        if self.process is not None:
            return self.online
        try:
            if not self.python.is_file():
                raise FileNotFoundError(self.python)
            self.process = subprocess.Popen(
                [str(self.python.resolve()), "-B", str(ROOT / "voiceThings/codes/voice_worker.py")],
                cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, encoding="utf-8", errors="replace",
                env={**os.environ, "HF_HUB_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1",
                     "PYTHONIOENCODING": "utf-8"},
            )
            for target in (self._read, self._drain, self._write):
                thread = Thread(target=target, name=f"audio-{target.__name__}")
                thread.start()
                self.threads.append(thread)
            if not self.handshake.wait(timeout):
                self.last_error = "ready timeout"
        except OSError as exc:
            self.last_error = str(exc)
        if not self.online:
            with self._lock:
                self._offline()
            self.close()
        return self.online

    def _drain(self):
        for line in self.process.stderr:
            self.last_stderr = line.rstrip()[-1024:]

    def _write(self):
        while True:
            command = self._commands.get()
            if self.process.poll() is not None:
                return
            try:
                with self._write_lock:
                    self.process.stdin.write(json.dumps(command) + "\n")
                    self.process.stdin.flush()
            except (ValueError, OSError) as exc:
                with self._lock:
                    self.last_error = str(exc)
                    self.online = False
                    self._end_prediction(str(exc))
                    self._offline()
                    self._pending.clear()
                return
            if command["type"] == "shutdown":
                return

    def _read(self):
        try:
            for line in self.process.stdout:
                try:
                    message = json.loads(line)
                    with self._lock:
                        self._receive(message)
                except (ValueError, TypeError, KeyError, RecursionError) as exc:
                    self.last_error = str(exc)
                    self._log("audio_request_error", message=str(exc))
        finally:
            with self._lock:
                self.online = False
                self._end_prediction("Worker connection closed")
                self._offline()
                self._pending.clear()
            self.handshake.set()

    def _receive(self, msg):
        if not isinstance(msg, dict) or msg.get("schema_version") != 1:
            raise ValueError("invalid schema")
        kind = msg.get("type")
        if kind == "ready":
            if self.handshake.is_set() or msg.get("status") != "ready" or msg.get("model") != "panns_dynamic_v3":
                raise ValueError("invalid ready")
            self.online = True
            self._log("audio_worker_ready")
            self.handshake.set()
            return
        if kind == "stopped":
            self.online = False
            self._end_prediction("Worker stopped")
            self._pending.clear()
            return
        rid = msg.get("request_id")
        if kind == "error":
            if self._prediction and self._prediction[1] == rid:
                session, _ = self._prediction
                self.failed_request = rid
                self._log("audio_request_error", session_id=session, request_id=rid,
                          source_file=self._pending[rid]["file"], message=str(msg.get("code", "worker error")))
                self._prediction = None
                self._pending.pop(rid, None)
                if session != self.session_id:
                    return
            elif rid is not None and self._pending.pop(rid, None) is None:
                return
            else:
                self._log("audio_request_error", request_id=rid, message=str(msg.get("code", "worker error")))
            self.last_error = str(msg.get("code", "worker error"))
            return
        if kind not in ("pong", "result"):
            raise ValueError("unknown response")
        request = self._pending.get(rid)
        if request is None:
            return
        if kind == "pong" and request["type"] == "ping":
            self.last_pong = rid
        elif kind == "result" and request["type"] == "predict_file":
            event = msg.get("event")
            seq = msg.get("seq")
            windows = msg.get("visited_windows")
            if (event not in EVENTS or msg.get("accepted") is not (event != "no_action")
                    or msg.get("file") != request["file"] or type(seq) is not int
                    or seq <= self._last_seq or windows not in ([2], [2, 4], [2, 4, 8])):
                raise ValueError("invalid result")
            detail = _result_detail(msg, request["file"])
            if event != detail["final_event"] or windows != [v["seconds"] for v in detail["prediction_trace"]]:
                raise ValueError("inconsistent prediction fields")
            session, _ = self._prediction
            self._prediction = None
            self._last_seq = seq
            record = self._log("audio_result" if msg["accepted"] else "audio_unconfirmed",
                               request_id=rid, session_id=session, seq=seq, accepted=msg["accepted"],
                               mapped_emotion=detail["sound_emotion"], exit_window_seconds=windows[-1],
                               expired=session != self.session_id, **detail)
            if session != self.session_id:
                del self._pending[rid]
                return
            self.dropped += self._latest is not None
            self._latest = dict(event=event, accepted=msg["accepted"], request_id=rid, seq=seq,
                                window=windows[-1], received_monotonic=time.monotonic(),
                                session_id=session, worker_status="online", **detail)
            if record is not None:
                self._latest.update(record)
        else:
            raise ValueError("response type mismatch")
        del self._pending[rid]

    def _send(self, kind, **fields):
        with self._lock:
            if not self.online or len(self._pending) >= 64:
                if kind == "predict_file":
                    self._log("audio_request_error", source_file=fields["file"], message="Worker unavailable or queue full")
                return None
            if kind == "predict_file" and self._prediction is not None:
                self._log("audio_request_busy", source_file=fields["file"],
                          active_request_id=self._prediction[1])
                return None
            self._serial += 1
            rid = f"{self.session_id}-{self._serial}"
            command = dict(type=kind, request_id=rid, **fields)
            try:
                self._commands.put_nowait(command)
            except Full:
                if kind == "predict_file":
                    self._log("audio_request_error", source_file=fields["file"], message="Command queue full")
                return None
            self._pending[rid] = command
            if kind == "predict_file":
                self._prediction = (self.session_id, rid)
                self.deadline = time.monotonic() + 30
                self.last_error = None
                self._log("audio_request_submitted", request_id=rid, source_file=fields["file"])
            return rid

    def ping(self):
        return self._send("ping")

    def predict_file(self, filename):
        if not filename or Path(filename).name != filename:
            self._log("audio_request_error", source_file=str(filename), message="Invalid filename")
            raise ValueError("需要清单中的素材文件名")
        return self._send("predict_file", file=filename)

    def poll_latest(self):
        if not self._lock.acquire(blocking=False):
            return None
        try:
            if self._prediction and time.monotonic() >= self.deadline:
                self.last_error = "声音识别超时"
                self._end_prediction(self.last_error)
                self._pending.clear()
                self.online = False
                self._offline()
                if self.process and self.process.poll() is None:
                    self.process.terminate()
            result, self._latest = self._latest, None
            return result
        finally:
            self._lock.release()

    def reset(self):
        with self._lock:
            self.session_id += 1
            self._log("audio_reset")
            self._latest = self.last_pong = None
            # 已发送的推理占用到相应 result/error 或断线为止。
            self._pending = {rid: cmd for rid, cmd in self._pending.items()
                             if cmd["type"] == "predict_file"}

    def close(self):
        proc = self.process
        if not proc or not self.threads:
            return
        with self._lock:
            self._closing = True
            self.online = False
            while True:
                try:
                    self._commands.get_nowait()
                except Empty:
                    break
            self._commands.put_nowait({"type": "shutdown"})
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        for thread in self.threads:
            thread.join()
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            try:
                stream.close()
            except OSError as exc:
                # Windows 管道另一端提前退出时，关闭写端的最终 flush 也可能失败。
                self.last_error = str(exc)
        self.threads.clear()
        self._log("audio_worker_shutdown", returncode=proc.returncode)
