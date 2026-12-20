"""声音事件的控制台、HUD 状态和 UTF-8 JSONL 输出。"""
from collections import deque
from datetime import datetime
import json
import logging
import os
from pathlib import Path
import threading


LOG_DIR = Path(__file__).resolve().parents[1] / "output/audio_logs"


LABELS = {"cheering": "欢呼", "applause": "掌声", "booing": "嘘声", "crowd": "普通人群",
          "positive": "正面", "negative": "负面", "neutral": "中性", "crowd_positive": "正面人群声音",
          "crowd_negative": "负面人群声音", "crowd_neutral": "中性人群声音", "no_action": "未能确认"}
MESSAGES = {
    "high_five_preempt": "HIGH FIVE 抢占上层关节", "high_five_done": "HIGH FIVE 完成并交还关节",
    "action_paused": "声音动作暂时中断", "action_resumed": "声音动作恢复执行",
    "route_ended": "路线执行结束",
    "route_phase_changed": "路线阶段变化",
    "plan_loaded": "已加载声音计划", "plan_due": "已到计划时间",
    "plan_delayed": "声音计划延迟", "plan_triggered": "已处理计划触发",
    "demo_ended": "声音演示结束",
    "logger_started": "声音日志已启用", "logger_error": "声音日志写入失败", "logger_closed": "声音日志已关闭",
    "demo_started": "出场开始", "worker_ready": "声音识别模块已就绪", "worker_offline": "声音模块离线",
    "worker_shutdown": "声音模块已关闭", "selected": "已选择素材", "request_submitted": "已提交声音识别请求",
    "request_busy": "上一条声音仍在处理", "request_error": "声音请求失败", "result": "识别完成",
    "unconfirmed": "两个分类结果存在分歧，未能确认声音类别", "reset": "演示已复位", "hud_error": "声音面板异常",
    "play_started": "开始播放声音", "play_ended": "音频播放结束", "play_failed": "音频播放失败",
    "quota_used": "已使用一次声音互动",
    "quota": "本次出场声音次数已用完", "action_queued": "动作已加入等待队列", "action_wait": "动作正在等待",
    "action_started": "开始执行动作", "action_completed": "动作执行完成", "action_cancelled": "动作已取消",
    "safety_stop": "安全停止",
}


class AudioLogger:
    def __init__(self, directory=None):
        self.path = None
        self._file = None
        self.closed = False
        self._lock = threading.RLock()
        self.last_event = None
        self._history = deque(maxlen=15)
        self.console = logging.Logger("g1.audio", level=logging.INFO)
        self.console.addHandler(logging.StreamHandler())
        try:
            directory = Path(directory) if directory is not None else LOG_DIR
            directory.mkdir(parents=True, exist_ok=True)
            while True:
                stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
                path = directory / f"audio_response_{stamp}_{os.getpid()}.jsonl"
                try:
                    self._file = path.open("x", encoding="utf-8")
                    self.path = path
                    break
                except FileExistsError:
                    continue
        except OSError as exc:
            self.emit("audio_logger_error", message=str(exc))
        self.emit("audio_logger_started", message=str(self.path) if self.path else "Console only")

    @property
    def available(self):
        return self._file is not None

    def _console(self, row):
        self.last_event = row
        title = row["message_zh"]
        parts = []
        for key, label in (("planned_seconds", "计划秒数"), ("actual_seconds", "实际秒数"), ("role", "角色"), ("source_file", "素材"), ("request_id", "请求"),
                           ("seq", "序号"), ("sound_label", "声音"), ("emotion_label", "情绪"),
                           ("final_event", "结论"), ("exit_window_seconds", "窗口（秒）"),
                           ("duration_ms", "耗时（毫秒）"), ("reason", "原因")):
            if key in row:
                value = row[key]
                value = round(value, 2) if isinstance(value, float) else LABELS.get(value, value)
                parts.append(f"{label}={value}")
        if "action" in row:
            parts.append(row["action"].upper().replace("_", " "))
        if "limit" in row:
            parts.append(f"次数={row['used']}/{row['limit']}")
        detail = " | ".join(parts)
        self._history.appendleft(row)
        level = logging.ERROR if row["event_type"].endswith("error") else logging.INFO
        self.console.log(level, "[%s] [声音] %s  %s", row["timestamp"][11:23], title, detail)

    def history(self):
        with self._lock:
            return list(self._history)

    def emit(self, event_type, **fields):
        with self._lock:
            if "message" in fields:
                fields["diagnostic"] = fields.pop("message")
            fields["message_zh"] = MESSAGES[event_type.removeprefix("audio_")]
            row = dict(schema_version=1, timestamp=datetime.now().astimezone().isoformat(
                timespec="microseconds"), event_type=event_type, **fields)
            if self.closed:
                return row
            self._console(row)
            if self._file is not None:
                try:
                    self._file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                    self._file.flush()
                except (OSError, ValueError) as exc:
                    self._release()
                    self.emit("audio_logger_error", message=str(exc))
            return row

    def _release(self):
        stream, self._file = self._file, None
        if stream is not None:
            try:
                stream.close()
            except (OSError, ValueError) as exc:
                self.emit("audio_logger_error", message=str(exc))

    def close(self):
        with self._lock:
            if not self.closed:
                self.emit("audio_logger_closed")
                self._release()
                self.closed = True
                for handler in self.console.handlers[:]:
                    self.console.removeHandler(handler)
                    handler.close()
