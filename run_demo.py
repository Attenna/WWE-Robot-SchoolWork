"""运行 G1 入场互动演示。

示例：
  python run_demo.py
  python run_demo.py --action wave
  python run_demo.py --headless --seconds 3 --screenshot output/wave.png
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
import ctypes
import threading
from contextlib import ExitStack
import json
import math
from pathlib import Path
import time

import mujoco
import mujoco.viewer
from PIL import Image

from g1_arena import Action, ArenaSimulation


@dataclass
class AudioCue:
    seconds: float
    filename: str
    due: bool = False
    actual: float | None = None
    request_id: str | None = None
    playback: str = "等待播放"
    recognition: str = "等待触发"
    result: dict | None = None
    response: str = ""


def builtin_files():
    root = Path(__file__).resolve().parent / "voiceThings"
    manifest = json.loads((root / "deployment/panns_dynamic_v3/training_manifest.json").read_bytes())
    return {row["filename"]: root / "voices" / row["filename"] for row in manifest["files"]}


def parse_schedule(values, limit, files):
    if len(values) > limit or len(values) > 2:
        raise ValueError("声音计划超出本次出场额度，最多两条")
    plans = []
    for value in values:
        number, separator, name = value.partition(":")
        try:
            seconds = float(number)
        except ValueError:
            raise ValueError("计划时间应为秒数") from None
        if not separator or not 0 <= seconds <= 120:
            raise ValueError("声音计划格式为 秒数:文件名，时间范围为 0 至 120 秒")
        if plans and seconds < plans[-1].seconds + 10:
            raise ValueError("声音计划须按时间递增，两条至少相隔 10 秒")
        if Path(name).name != name or name not in files or not files[name].is_file():
            raise ValueError(f"无效或缺失的内置素材：{name}")
        plans.append(AudioCue(seconds, name))
    return plans


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="宇树 G1 WWE 风格入场互动仿真")
    parser.add_argument("--seed", type=int, help="观众布局种子，省略时随机生成")
    parser.add_argument("--action", choices=["full", "entrance", "walk", "wave", "celebrate", "bow", "idle", "interaction"], default="full")
    parser.add_argument(
        "--perception",
        choices=["none", "ground_truth", "color"],
        default=None,
        help="感知适配器；ground_truth 用仿真 FK，color 用合成图像颜色/轮廓基线",
    )
    parser.add_argument("--green-debug", action="store_true",
                        help="color 模式显示当前查看器相机的绿牌调试面板，无界面时导出检测图")
    parser.add_argument("--headless", action="store_true", help="不打开窗口，仅运行仿真")
    parser.add_argument("--seconds", type=float, default=None, help="无界面模式的仿真时长")
    parser.add_argument("--screenshot", type=Path, help="结束时保存相机图像")
    parser.add_argument("--camera", choices=["overview", "entrance", "ringside", "interaction_neg"], default="overview")
    parser.add_argument("--view", choices=["source", "fixed", "free", "rear", "front", "director"], default="source",
                        help="source/fixed=原源码固定机位；free=自由观察；rear/front/director=转播机位，不改变机器人感知相机")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--audio", action="store_true", help="启用独立声音进程")
    parser.add_argument("--audio-python", type=Path, help="声音环境解释器")
    parser.add_argument("--audio-test-file", help="声音清单中的回放文件名")
    parser.add_argument("--role", choices=("face", "heel"), default="face")
    parser.add_argument("--max-audio-triggers", type=int, choices=(1, 2), default=2)
    parser.add_argument("--play-audio", action="store_true", help="使用默认输出设备播放素材")
    parser.add_argument("--audio-at", metavar="秒数:文件名", action="append", default=[],
                        help="按仿真时间播放并识别内置素材，最多两条")
    args = parser.parse_args()
    if args.view not in ("fixed", "source") and (args.headless or args.screenshot):
        parser.error("--view 动态展示仅支持交互窗口；截图请使用 --camera")
    if args.green_debug and args.perception != "color":
        parser.error("--green-debug 需要 --perception color")
    if args.audio_at:
        args.audio = True
        args.play_audio = True
        if args.audio_test_file:
            parser.error("--audio-at 与 --audio-test-file 不能同时使用")
    if args.play_audio and not args.audio:
        parser.error("--play-audio 需要 --audio")
    if args.audio_test_file is not None:
        if not args.audio:
            parser.error("--audio-test-file 需要 --audio")
        if not args.audio_test_file or Path(args.audio_test_file).name != args.audio_test_file:
            parser.error("--audio-test-file 需要素材文件名")
    args.plans = []
    if args.audio:
        values = args.audio_at or ([f"0:{args.audio_test_file}"] if args.audio_test_file else [])
        if not values:
            parser.error("声音演示需要使用 --audio-at 指定计划")
        try:
            args.plans = parse_schedule(values, args.max_audio_triggers, builtin_files())
        except (OSError, ValueError, KeyError) as exc:
            parser.error(f"无法加载声音计划：{exc}")
    return args


class FilePlayer:
    """MCI 在独立线程中解码、播放和查询设备状态。"""

    def __init__(self, paths):
        self.state = "就绪"
        self.thread = None
        self.stop_event = threading.Event()
        self.ready = False
        try:
            self.api = ctypes.windll.winmm
            if not self.api.waveOutGetNumDevs():
                raise OSError("没有输出设备")
            for ext in (".mp3", ".wav"):
                sample = next(p for p in paths if p.suffix.lower() == ext)
                self.open(sample)
                self.command("close g1audio")
            self.ready = True
        except (AttributeError, StopIteration, OSError, ValueError):
            self.state = "播放后端不可用"

    def command(self, text):
        reply = ctypes.create_unicode_buffer(256)
        code = self.api.mciSendStringW(text, reply, len(reply), None)
        if code:
            raise OSError(code, "音频设备命令失败")
        return reply.value

    def open(self, path):
        self.command(f'open "{path}" type mpegvideo alias g1audio')

    @property
    def busy(self):
        return self.thread is not None and self.thread.is_alive()

    def start(self, path, log):
        self.stop_event.clear()
        self.state = "正在打开"
        def play():
            try:
                self.open(path)
                try:
                    self.command("set g1audio time format milliseconds")
                    limit = min(8000, int(self.command("status g1audio length")))
                    self.command(f"play g1audio from 0 to {limit}")
                    self.state = "正在播放"
                    log("audio_play_started", limit_ms=limit)
                    deadline = time.monotonic() + limit / 1000 + 2
                    while self.command("status g1audio mode") == "playing":
                        if self.stop_event.wait(0.025):
                            self.command("stop g1audio")
                            break
                        if time.monotonic() > deadline:
                            raise OSError("播放超时")
                    position = int(self.command("status g1audio position"))
                    if not self.stop_event.is_set() and position < limit - 100:
                        raise OSError("播放提前终止")
                    self.state = "播放已停止" if self.stop_event.is_set() else "播放完成"
                    log("audio_play_ended", position_ms=position, reason=self.state)
                finally:
                    self.command("close g1audio")
            except (OSError, ValueError) as exc:
                self.state = "播放失败"
                log("audio_play_failed", diagnostic=str(exc))
        self.thread = threading.Thread(target=play, name="audio-playback")
        self.thread.start()

    def close(self):
        self.stop_event.set()
        if self.thread:
            self.thread.join()


RESPONSES = {
    "face": {
        "cheering": Action.HEARTFELT_SALUTE,
        "applause": Action.HEARTFELT_SALUTE,
        "booing": Action.DISAPPOINTED,
        "crowd": Action.WELCOME,
        "crowd_positive": Action.HEARTFELT_SALUTE,
        "crowd_negative": Action.DISAPPOINTED,
        "crowd_neutral": Action.WELCOME,
    },
    "heel": {
        "cheering": Action.DISMISSIVE,
        "applause": Action.DISMISSIVE,
        "booing": Action.BOO_TAUNT,
        "crowd": Action.ARROGANCE,
        "crowd_positive": Action.DISMISSIVE,
        "crowd_negative": Action.BOO_TAUNT,
        "crowd_neutral": Action.ARROGANCE,
    },
}


class DemoAudio:
    """主循环拥有的声音状态，与运动和视觉状态独立。"""

    def __init__(self, bridge, role="face", limit=2, playback=False):
        self.role = role
        self.limit = limit
        self.used = 0
        self.files = builtin_files()
        self.plans = []
        self.elapsed = 0.0
        self.time_offset = 0.0
        self.next_index = 0
        self.by_request = {}
        self.player = FilePlayer(self.files.values()) if playback else None
        self.queue = deque()
        self.running = None
        self.requests = set()
        self.wait = ""
        self.high_five_pending = False
        self.high_five_seen = False
        self.stopped = False
        self.controller = None
        self.route_phase = "无活动路线"
        self.bridge = bridge
        self.latest_audio = None
        self.max_queue = 8
        self.cooldown_seconds = 2.0
        self.last_event_time = {}
        self.last_event_action = {}
        self.seen_request_ids = set()


    def tick_plans(self, sim_time):
        self.elapsed = self.time_offset + sim_time
        if self.next_index == len(self.plans):
            return
        cue = self.plans[self.next_index]
        if self.elapsed + 1e-9 < cue.seconds:
            return
        fields = dict(source_file=cue.filename, planned_seconds=cue.seconds)
        busy = self.requests or self.bridge.busy or (self.player and self.player.busy)
        if not cue.due:
            cue.due = True
            self.log("audio_plan_due", **fields)
            if busy:
                self.log("audio_plan_delayed", **fields, reason="等待上一条播放与识别结束")
        if busy:
            return
        self.next_index += 1
        cue.actual = self.elapsed
        cue.recognition = "正在识别"
        cue.request_id = self.submit(cue.filename, cue)
        if cue.request_id:
            self.by_request[cue.request_id] = cue
        else:
            cue.recognition = "提交失败"
            cue.playback = "未播放"
        self.log("audio_plan_triggered", **fields, request_id=cue.request_id,
                 actual_seconds=round(self.elapsed, 6), reason=cue.recognition)

    def _holder_priority(self, ctrl):
        if ctrl and ctrl.high_five_reserved:
            return "high_five", 2
        if ctrl and ctrl.upper_action is not None:
            return "audio", 3
        if ctrl and ctrl.route is not None:
            return "navigation", 4
        return "idle", 4

    def log(self, kind, **fields):
        cue = self.by_request.get(fields.get("request_id"))
        if cue and kind.startswith("audio_action_"):
            label = fields["action"].value.upper().replace("_", " ")
            status = {"audio_action_queued": "已入队", "audio_action_started": "执行中",
                      "audio_action_completed": "已完成", "audio_action_cancelled": "已取消",
                      "audio_action_resumed": "恢复执行", "audio_action_paused": "暂时中断",
                      "audio_action_wait": fields.get("reason")}
            cue.response = f"{label} · {status[kind]}"
        logger = getattr(self.bridge, "logger", None)
        if logger:
            fields.setdefault("session_id", self.bridge.session_id)
            fields.setdefault("sim_seconds", round(self.elapsed, 6))
            logger.emit(kind, **fields)

    def submit(self, name, cue=None):
        self.log("audio_selected", source_file=name)
        if self.used >= self.limit:
            self.log("audio_quota")
            return
        path = self.files.get(name)
        if not path or not path.is_file() or (self.player and not self.player.ready):
            self.log("audio_request_error", source_file=name)
            return
        if self.player and self.player.busy:
            self.log("audio_request_busy", source_file=name)
            return
        rid = self.bridge.predict_file(name)
        if rid:
            self.used += 1
            self.log("audio_quota_used", used=self.used, limit=self.limit, request_id=rid, source_file=name)
            self.requests.add(rid)
            if self.player:
                session = self.bridge.session_id
                def playback_event(kind, **fields):
                    if cue:
                        cue.playback = self.player.state
                    self.log(kind, session_id=session, request_id=rid, source_file=name, **fields)
                if cue:
                    cue.playback = "正在打开"
                try:
                    self.player.start(path, playback_event)
                except (RuntimeError, OSError) as exc:
                    self.player.state = "播放失败"
                    playback_event("audio_play_failed", diagnostic=str(exc))
            elif cue:
                cue.playback = "静音"
        return rid

    def cancel(self, reason, clear_upper=False):
        holder, priority = self._holder_priority(self.controller)
        for item in ([self.running] if self.running else []) + list(self.queue):
            self.log("audio_action_cancelled", reason=reason, holder=holder, priority=priority, **item)
        self.queue.clear()
        self.running = None
        for rid in self.requests:
            if rid in self.by_request:
                self.by_request[rid].recognition = reason
        self.requests.clear()
        if clear_upper and self.controller:
            self.controller.clear_upper()
        self.wait = ""

    def reset(self):
        self.high_five_pending = False
        self.high_five_seen = False
        self.time_offset = self.elapsed
        self.cancel("用户复位", clear_upper=True)
        if self.player:
            self.player.stop_event.set()
        self.bridge.reset()
        self.stopped = False

    def schedule(self, sim):
        self.elapsed = self.time_offset + sim.data.time
        ctrl = self.controller = sim.controller
        previous_phase = self.route_phase
        self.route_phase = ctrl.route_phase
        if previous_phase != self.route_phase:
            self.log(
                "audio_route_phase_changed",
                previous_phase=previous_phase,
                route_phase=self.route_phase,
            )
        if previous_phase != "无活动路线" and not ctrl.route:
            self.log("audio_route_ended")
        if sim.last_event and sim.last_event.event == "high_five":
            self.high_five_seen = True
        reserved = ctrl.high_five_reserved
        if self.high_five_pending and not reserved and self.high_five_seen:
            self.log("audio_high_five_done")
        self.high_five_pending = reserved
        if sim.safety_latched or sim.action == Action.STOP:
            if not self.stopped:
                self.log("audio_safety_stop")
                self.stopped = True
                self.cancel("安全停止", clear_upper=True)
            return
        self.stopped = False
        if not self.bridge.is_alive:
            self.cancel("声音模块离线", clear_upper=False)
            return
        holder, priority = self._holder_priority(ctrl)
        if self.running and ctrl.upper_action is None:
            item, self.running = self.running, None
            if ctrl.interrupted_at is None:
                self.log(
                    "audio_action_completed",
                    holder=holder,
                    priority=priority,
                    upper_action=ctrl.upper_action,
                    release_left=ctrl.release_left,
                    interrupted_at=ctrl.interrupted_at,
                    **item,
                )
            else:
                item["resume_at"] = ctrl.interrupted_at
                if reserved:
                    self.log("audio_high_five_preempt", holder="high_five", priority=2)
                self.log(
                    "audio_action_paused",
                    reason=ctrl.upper_blocker,
                    holder="high_five",
                    priority=2,
                    **item,
                )
                self.queue.appendleft(item)
        if not self.queue:
            self.wait = ""
            return
        item = self.queue[0]
        reason = ctrl.upper_blocker
        if self.running:
            reason = "等待前一个声音动作"
        elif ctrl.release_left:
            reason = "正在交还上层关节"
        if reason and (reason != self.wait or item.get("request_id") != getattr(self, "_waiting_id", None)):
            self.log("audio_action_wait", reason=reason, holder=holder, priority=priority, **item)
        self.wait = reason
        self._waiting_id = item.get("request_id")
        if not reason and ctrl.start_audio_action(item["action"], item.get("resume_at", 0.0)):
            self.running = self.queue.popleft()
            self.log(
                "audio_action_resumed" if "resume_at" in item else "audio_action_started",
                holder="audio",
                priority=3,
                **item,
            )

    def poll(self):
        result = self.bridge.poll_latest()
        if result is not None and result["session_id"] == self.bridge.session_id:
            self.latest_audio = result
            rid = result.get("request_id")
            raw_label = result.get("sound_label")
            if rid in self.requests:
                self.requests.remove(rid)
                cue = self.by_request.get(rid)
                if cue:
                    cue.result = result
                    cue.recognition = "识别完成" if result["accepted"] else "拒识"
                action = RESPONSES[self.role].get(raw_label) or RESPONSES[self.role].get(result["event"])
                if result["accepted"] and action:
                    now = self.elapsed
                    if rid in self.seen_request_ids:
                        self.log(
                            "audio_action_duplicate_dropped",
                            request_id=rid,
                            source_file=result["source_file"],
                            raw_sound=raw_label,
                            raw_event=result.get("event"),
                            action=action,
                            role=self.role,
                            reason="重复 request_id",
                        )
                    elif len(self.queue) >= self.max_queue:
                        self.log(
                            "audio_action_queue_full_dropped",
                            request_id=rid,
                            source_file=result["source_file"],
                            raw_sound=raw_label,
                            raw_event=result.get("event"),
                            action=action,
                            role=self.role,
                            reason=f"队列已满 max_queue={self.max_queue}",
                        )
                    else:
                        key = (self.role, raw_label or result.get("event"))
                        last = self.last_event_time.get(key)
                        if last is not None and now - last < self.cooldown_seconds:
                            self.log(
                                "audio_action_cooldown_dropped",
                                request_id=rid,
                                source_file=result["source_file"],
                                raw_sound=raw_label,
                                raw_event=result.get("event"),
                                action=action,
                                role=self.role,
                                reason=f"同类声音冷却中 {self.cooldown_seconds}s",
                            )
                        else:
                            self.seen_request_ids.add(rid)
                            self.last_event_time[key] = now
                            self.last_event_action[key] = action
                            item = dict(
                                action=action,
                                request_id=rid,
                                seq=result["seq"],
                                source_file=result["source_file"],
                                role=self.role,
                                raw_sound=raw_label,
                                raw_event=result.get("event"),
                                emotion=result.get("emotion_label"),
                                queued_at=round(self.elapsed, 6),
                            )
                            self.queue.append(item)
                            self.log("audio_action_queued", **item)
        for rid in tuple(self.requests):
            if rid == getattr(self.bridge, "failed_request", None) or not self.bridge.is_alive:
                self.requests.remove(rid)
                if rid in self.by_request:
                    self.by_request[rid].recognition = "识别失败"
        if self.latest_audio and self.latest_audio["session_id"] != self.bridge.session_id:
            self.latest_audio = None
        if self.latest_audio and not self.bridge.is_alive:
            self.latest_audio["worker_status"] = "offline"

    def hud_error(self, message):
        logger = getattr(self.bridge, "logger", None)
        if logger:
            logger.emit("audio_hud_error", session_id=self.bridge.session_id, message=message)
        else:
            print(f"[AUDIO HUD] {message}")


def interaction_target() -> list[float]:
    """从清单取中间一名观众，走到护栏前的互动带。"""
    from perception import load_manifest

    manifest = load_manifest()
    return list(manifest.zone.dock)


def make_perception(args: argparse.Namespace, manifest=None):
    source = args.perception or ("ground_truth" if args.action in ("full", "interaction") else "none")
    if source == "none":
        return None
    from perception import create_perception

    try:
        return create_perception(
            source,
            manifest=manifest,
            camera="interaction_neg",
            width=1280,
            height=720,
        )
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc


def poll_perception(sim: ArenaSimulation, perception) -> None:
    if perception is None:
        return
    route = sim.controller.route
    if route and not (route.wave - 0.15 <= sim.controller.route_time < route.depart):
        return
    if route and round(sim.controller.route_time / sim.timestep) % 4:
        return
    for event in perception.poll(sim):
        print(json.dumps(event.to_dict(), ensure_ascii=False))
        sim.submit_event(event)


def start_action(sim: ArenaSimulation, action: str) -> None:
    if action in ("interaction", "full"):
        from dataclasses import replace
        from g1_arena.route import EntranceRoute, generate_obstacle
        if not sim.safety_latched:
            from perception.gate import HighFiveGate
            from perception import load_manifest
            scene = getattr(sim, "manifest", None) or load_manifest(sim.scene_path.with_name("scene_manifest.json"))
            obstacle = generate_obstacle(getattr(sim, "layout_seed", None))
            if obstacle.side == "left" and obstacle.x0 < scene.zone.x[1] and obstacle.x1 > scene.zone.x[0]:
                obstacle = replace(obstacle, side="right", y0=-obstacle.y1, y1=-obstacle.y0)
            source = getattr(sim, "interaction_source", "ground_truth")
            target_fan_id = None
            target_sign_bbox = None
            dock = list(scene.zone.dock)
            # 颜色视觉模式必须先从当前 RGB 帧关联绿牌持有者，再决定停靠位置。
            # 没有可靠的绿牌+举手目标时不创建 HIGH FIVE gate，绝不回退到固定 fan_id。
            if source is not None and hasattr(source, "select_green_target"):
                target = source.select_green_target(sim)
                if target is None:
                    print("[HIGH FIVE] 未找到可由 RGB 绿牌和举手观测共同确认的目标；本次跳过击掌。")
                    source = None
                else:
                    target_fan_id = target.id
                    target_sign_bbox = source.selected_target["sign_bbox"]
                    # 原 HIGH FIVE 左掌相对基座的 X 偏移约 -0.00655 m；
                    # 观众掌心相对身体 X 偏移 -0.12 m，故停靠点取 hand.x - 0.01 m。
                    dock[0] = float(target.hand[0]) - 0.01
            route = EntranceRoute(dock, action == "interaction", obstacle)
            if target_fan_id is not None or not hasattr(getattr(sim, "interaction_source", None), "select_green_target"):
                route.gate = HighFiveGate(
                    sim, scene, getattr(sim, "interaction_source", "ground_truth"),
                    target_fan_id=target_fan_id, target_sign_bbox=target_sign_bbox,
                )
            sim.controller.start_route(route)
    elif action == "entrance":
        sim.execute(Action.WALK)
    elif action == "walk":
        sim.execute(Action.WALK)
    elif action != "idle":
        sim.execute(action)


def run_headless(sim: ArenaSimulation, args: argparse.Namespace, audio=None) -> None:
    perception = make_perception(args, getattr(sim, "manifest", None))
    sim.interaction_source = perception
    start_action(sim, args.action)
    seconds = args.seconds
    if seconds is None:
        seconds = sim.controller.route.end if sim.controller.route else 8.0
    scheduled = bool(audio and audio.plans)
    steps = math.ceil(seconds / sim.timestep)
    step = 0
    while True:
        if scheduled:
            audio.tick_plans(sim.data.time)
        if step >= steps:
            if not scheduled:
                break
            audio_pending = (audio.next_index < len(audio.plans) or audio.requests or audio.bridge.busy
                             or (audio.player and audio.player.busy) or audio.queue or audio.running)
            if not audio_pending and sim.controller.route is None and sim.action in (Action.IDLE, Action.STOP):
                break
        sim.step()
        step += 1
        poll_perception(sim, perception)
        if audio is not None:
            audio.poll()
            audio.schedule(sim)
        if scheduled and (
                audio.bridge.busy
                or (audio.player and audio.player.busy)
                or audio.requests):
            time.sleep(sim.timestep)
    print(json.dumps(sim.get_state(), ensure_ascii=False, indent=2))
    if getattr(args, "green_debug", False):
        from perception.green_debug import analyze_green_signs, save_debug
        rgb = sim.render(args.camera, args.width, args.height)
        folder = sim.scene_path.parent / "green_debug" / args.camera
        save_debug(folder, rgb, analyze_green_signs(rgb), f"{args.camera}    t={sim.data.time:.2f}s")
        print(f"绿牌调试图已保存至 {folder}")
    if args.screenshot:
        args.screenshot.parent.mkdir(parents=True, exist_ok=True)
        image = sim.render(args.camera, args.width, args.height)
        Image.fromarray(image).save(args.screenshot)
        print(f"图像已保存：{args.screenshot.resolve()}")


def run_viewer(sim: ArenaSimulation, args: argparse.Namespace, audio=None) -> None:
    perception = make_perception(args, getattr(sim, "manifest", None))
    sim.interaction_source = perception
    start_action(sim, args.action)
    mode = args.action
    demo_stage = 0
    previous_action = sim.action
    hud = None
    if audio is not None:
        try:
            from perception.audio_hud import AudioHUD
            hud = AudioHUD(audio)
        except Exception as exc:
            audio.hud_error(f"初始化失败：{exc}")

    main_thread = threading.get_ident()
    pending_keys = deque()

    def on_key(key: int) -> None:
        nonlocal demo_stage, mode
        if threading.get_ident() != main_thread:
            pending_keys.append(key)
            return
        if key in (ord(" "),):
            sim.execute(Action.STOP)
            if audio:
                audio.schedule(sim)
        elif key in (ord("W"), ord("w")):
            sim.execute(Action.WAVE)
        elif key in (ord("C"), ord("c")):
            sim.execute(Action.CELEBRATE)
        elif key in (ord("B"), ord("b")):
            sim.execute(Action.BOW)
        elif key in (ord("R"), ord("r")):
            sim.reset()
            if audio is not None:
                audio.reset()
            if perception is not None:
                perception.reset()
            if mode in ("interaction", "full"):
                start_action(sim, mode)
        elif key == 257:  # Enter
            sim.reset()
            if audio is not None:
                audio.reset()
            if perception is not None:
                perception.reset()
            mode = args.action if args.action in ("entrance", "interaction") else "full"
            start_action(sim, mode)
            demo_stage = 0

    from g1_arena.director import Director
    director = Director(args.view) if args.view in ("rear", "front", "director") else None

    print("按键：Enter=完整入场，W=挥手，C=庆祝，B=鞠躬，空格=停止，R=复位；关闭窗口退出。")
    # 声音面板使用右侧空间；原生控制栏仍可通过 viewer 的快捷键展开。
    options = {"show_right_ui": False} if hud is not None else {}
    with mujoco.viewer.launch_passive(sim.model, sim.data, key_callback=on_key, **options) as viewer, ExitStack() as cleanup:
        if hud is not None:
            cleanup.callback(hud.close, viewer)
        debug = None
        if getattr(args, "green_debug", False):
            from perception.green_debug import LiveSigns
            debug = LiveSigns()
            cleanup.callback(debug.close)
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        viewer.cam.fixedcamid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_CAMERA, args.camera)
        if args.view not in ("fixed", "source"):
            with viewer.lock():
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                if director is not None:
                    director.update(sim, viewer.cam)
        while viewer.is_running():
            frame_start = time.perf_counter()
            while pending_keys:
                on_key(pending_keys.popleft())
            if audio:
                audio.tick_plans(sim.data.time)
            sim.step()
            poll_perception(sim, perception)
            if audio is not None:
                audio.poll()
            if mode == "entrance":
                if previous_action != Action.IDLE and sim.action == Action.IDLE:
                    demo_stage += 1
                    if demo_stage == 1:
                        sim.execute(Action.WAVE, duration=4.0)
                    elif demo_stage == 2:
                        sim.execute(Action.CELEBRATE, duration=3.0)
                previous_action = sim.action
            if audio:
                audio.schedule(sim)
            if hud is not None:
                try:
                    hud.draw(viewer, mode, sim.action.value, sim.controller.route is not None)
                except Exception as exc:
                    audio.hud_error(f"显示失败：{exc}")
                    cleanup.close()
                    hud = None
            if director is not None:
                with viewer.lock():
                    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                    director.update(sim, viewer.cam)
            if debug is not None:
                debug.draw(sim, viewer, fixed_camera="interaction_neg" if director is not None else None)
            viewer.sync()
            if args.seconds is not None and sim.data.time + 1e-9 >= args.seconds:
                break
            remaining = sim.timestep - (time.perf_counter() - frame_start)
            if remaining > 0:
                time.sleep(remaining)


def main() -> None:
    args = parse_args()
    audio = None
    with ExitStack() as resources:
        if args.audio:
            from perception.audio_bridge import AudioBridge
            from perception.audio_logger import AudioLogger
            logger = AudioLogger()
            resources.callback(logger.close)
            audio = DemoAudio(AudioBridge(args.audio_python, logger=logger), args.role,
                              args.max_audio_triggers, args.play_audio)
            resources.callback(audio.log, "audio_demo_ended")
            audio.log("audio_demo_started", role=args.role.upper(), used=0, limit=audio.limit)
            if audio.player:
                resources.callback(audio.player.close)
                if not audio.player.ready:
                    audio.log("audio_play_failed")
                    raise SystemExit("音频播放后端不可用，请检查 Windows 默认输出设备")
            resources.callback(audio.bridge.close)
            resources.callback(audio.cancel, "系统退出", clear_upper=False)
            if not audio.bridge.start():
                raise SystemExit("声音识别模块启动失败，未收到模型就绪确认；请检查声音环境和部署包")
            audio.plans = args.plans
            for cue in audio.plans:
                audio.log("audio_plan_loaded", source_file=cue.filename, planned_seconds=cue.seconds)
        from scripts.generate_scene import generate_run
        from perception import load_manifest
        scene_path = generate_run(args.seed)
        print(f"seed={scene_path.parent.name}")
        with ArenaSimulation(scene_path) as sim:
            sim.manifest = load_manifest(scene_path.with_name("scene_manifest.json"))
            sim.layout_seed = int(scene_path.parent.name)
            if args.headless or args.screenshot:
                run_headless(sim, args, audio)
            else:
                run_viewer(sim, args, audio)


if __name__ == "__main__":
    main()
