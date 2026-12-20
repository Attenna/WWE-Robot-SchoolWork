"""无需图形窗口的基础验收测试。"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from g1_arena import Action, ArenaSimulation, SimulationEvent
from g1_arena.config import RING_APPROACH, ROBOT_START, WALK_DURATION_SECONDS, WALK_SPEED
from scripts.generate_scene import (
    INTERACTION_BARRICADE_Y,
    INTERACTION_FAN_COUNT,
    INTERACTION_X_MAX,
    INTERACTION_X_MIN,
    INTERACTION_ZONE_Y_MAX,
    INTERACTION_ZONE_Y_MIN,
)


ROOT = Path(__file__).resolve().parents[1]
ARENA_PATH = ROOT / "assets" / "unitree_g1" / "arena.xml"
MANIFEST_PATH = ROOT / "assets" / "unitree_g1" / "scene_manifest.json"


def project_point(point: list[float], camera: dict[str, object]) -> tuple[float, float, float]:
    """按 manifest 的 MuJoCo 相机约定投影到像素。"""
    rotation = np.asarray(camera["R_wc"], dtype=float)
    translation = np.asarray(camera["t_wc"], dtype=float)
    camera_point = rotation.T @ (np.asarray(point, dtype=float) - translation)
    assert camera_point[2] < 0.0
    focal = 0.5 * float(camera["height"]) / math.tan(math.radians(float(camera["fovy_deg"])) / 2.0)
    u = 0.5 * float(camera["width"]) + focal * camera_point[0] / -camera_point[2]
    v = 0.5 * float(camera["height"]) - focal * camera_point[1] / -camera_point[2]
    return float(u), float(v), float(-camera_point[2])


def test_model_and_scene() -> None:
    with ArenaSimulation() as sim:
        assert sim.model.nq == 36
        assert sim.model.nu == 29
        assert sim.model.ngeom >= 300
        camera_names = {sim.model.camera(index).name for index in range(sim.model.ncam)}
        assert {"overview", "entrance", "ringside", "interaction_neg"} == camera_names


def test_interaction_front_row_manifest() -> None:
    xml = ARENA_PATH.read_text(encoding="utf-8")
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert manifest["schema_version"] == 1
    assert manifest["scene_hash"] == hashlib.sha256(xml.encode("utf-8")).hexdigest()

    zone = manifest["interaction_zone"]
    assert zone["side"] == "pos"
    assert zone["x"] == [round(INTERACTION_X_MIN, 3), round(INTERACTION_X_MAX, 3)]
    assert zone["y"] == [INTERACTION_ZONE_Y_MIN, INTERACTION_ZONE_Y_MAX]
    assert zone["barricade_y"] == INTERACTION_BARRICADE_Y
    assert len(manifest["fans"]) == INTERACTION_FAN_COUNT
    assert manifest["audience"] == {"seated": 48, "interaction": INTERACTION_FAN_COUNT}

    with ArenaSimulation() as sim:
        geom_names = {sim.model.geom(index).name for index in range(sim.model.ngeom)}
        required_geoms = {
            "barricade_int_neg",
            "barricade_int_neg_top",
            "interaction_zone_edge_aisle",
            "interaction_zone_edge_barricade",
            "interaction_zone_end_west",
            "interaction_zone_end_east",
        }
        assert required_geoms <= geom_names
        assert any(fan["hand_reaching"] for fan in manifest["fans"])
        assert any(not fan["hand_reaching"] for fan in manifest["fans"])
        assert any(fan["sign_raised"] for fan in manifest["fans"])
        assert any(not fan["sign_raised"] for fan in manifest["fans"])
        for fan in manifest["fans"]:
            for suffix in ("legs", "body", "head", "arm", "hand", "sign", "sign_handle"):
                assert f"{fan['id']}_{suffix}" in geom_names
            hand = fan["hand"]
            sign = fan["sign"]
            if fan["hand_reaching"]:
                assert zone["y"][0] < hand[1] < zone["y"][1]
                assert 1.0 <= hand[2] <= 1.5
                assert hand[1] < zone["barricade_y"]
            if fan["sign_raised"]:
                assert 1.7 <= sign[2] <= 2.0

        camera = manifest["cameras"]["interaction_neg"]
        for fan in manifest["fans"]:
            for point in (fan["hand"], fan["sign"]):
                u, v, depth = project_point(point, camera)
                assert depth > 0.0
                assert 0.0 <= u < camera["width"]
                assert 0.0 <= v < camera["height"]


def test_render_multiple_resolutions() -> None:
    with ArenaSimulation() as sim:
        small = sim.render("overview", 320, 240)
        large = sim.render("overview", 640, 480)
        assert small.shape == (240, 320, 3)
        assert large.shape == (480, 640, 3)


def test_default_walk_takes_40_seconds() -> None:
    with ArenaSimulation() as sim:
        assert sim.get_state()["position"] == list(ROBOT_START)
        sim.execute(Action.WALK)
        assert math.isclose(sim.controller.action_duration, WALK_DURATION_SECONDS, abs_tol=1e-9)
        sim.step(round(1.0 / sim.timestep))
        assert math.isclose(sim.get_state()["position"][0], ROBOT_START[0] + WALK_SPEED, abs_tol=1e-6)
        sim.step(round(39.0 / sim.timestep))
        state = sim.get_state()
        assert state["action"] == "idle"
        assert math.isclose(state["time"], WALK_DURATION_SECONDS, abs_tol=1e-6)
        assert math.isclose(state["position"][0], RING_APPROACH[0], abs_tol=1e-6)


def test_walk_reaches_aisle_end() -> None:
    with ArenaSimulation() as sim:
        start_x = sim.get_state()["position"][0]
        sim.execute(Action.WALK, target=[-6.0, 0.0, 0.87], speed=0.8)
        sim.step(math.ceil(sim.controller.action_duration / sim.timestep))
        state = sim.get_state()
        assert state["action"] == "idle"
        assert math.isclose(state["position"][0], -6.0, abs_tol=1e-6)
        assert state["position"][0] > start_x


def test_wave_and_return_to_idle() -> None:
    with ArenaSimulation() as sim:
        sim.execute(Action.WAVE, duration=0.2)
        sim.step(6)
        changed = sim.get_state()["joint_positions"]["right_shoulder_roll_joint"]
        assert abs(changed + 1.30) < 1e-6
        sim.step(20)
        assert sim.action == Action.IDLE


def test_event_mapping_and_safety_priority() -> None:
    with ArenaSimulation() as sim:
        sim.submit_event(SimulationEvent("crowd_cheering", 0.9, 0.0, "audio"))
        assert sim.action == Action.CELEBRATE
        sim.submit_event({"event": "emergency_stop", "confidence": 1.0, "timestamp": 0.1, "source": "test"})
        assert sim.action == Action.STOP
        sim.submit_event({"event": "audience_wave", "confidence": 1.0, "timestamp": 0.2, "source": "test"})
        assert sim.action == Action.STOP
        sim.reset()
        assert not sim.safety_latched


def test_interaction_finishes_at_dock():
    from run_demo import start_action

    with ArenaSimulation() as sim:
        start_action(sim, "interaction")
        route = sim.controller.route
        sim.step(math.ceil(route.end / sim.timestep) + 120)
        assert sim.action == Action.IDLE
        assert np.allclose(sim.controller.base_position, route.dock)


def test_audio_trajectory(monkeypatch):
    """每个步长注入轮换事件，逐步比对整条轨迹及视觉事件。"""
    import run_demo
    from types import SimpleNamespace
    from perception.audio_bridge import EVENTS

    class Source:
        session_id = 1
        is_alive = True
        last_error = None
        count = 0

        def poll_latest(self):
            event = EVENTS[self.count % len(EVENTS)]
            self.count += 1
            return dict(event=event, accepted=event != "no_action", window=2, session_id=1)

    original = run_demo.poll_perception
    for mode in ("entrance", "interaction", "full"):
        traces = []
        source = Source()
        for audio in (None, run_demo.DemoAudio(source)):
            digest = hashlib.sha256()
            phases = []

            def observe(sim, perception):
                original(sim, perception)
                ctrl = sim.controller
                phase = (sim.action.value, ctrl.route is not None)
                if not phases or phases[-1][1] != phase:
                    phases.append((sim.data.time, phase))
                digest.update(sim.data.qpos.tobytes())
                digest.update(sim.data.qvel.tobytes())
                event = sim.last_event.to_dict() if sim.last_event else None
                digest.update(repr((phase, getattr(ctrl, "route_time", None), ctrl.walk_target.tolist(),
                                    sim.safety_latched, event)).encode())

            monkeypatch.setattr(run_demo, "poll_perception", observe)
            args = SimpleNamespace(action=mode, perception=None, screenshot=None,
                                   seconds=41 if mode == "entrance" else None)
            with ArenaSimulation() as sim:
                run_demo.run_headless(sim, args, audio)
                traces.append((digest.hexdigest(), phases, sim.get_state()))
                if audio:
                    assert source.count == round(sim.data.time / sim.timestep)
                    assert audio.latest_audio is not None
        assert traces[0] == traces[1], mode


def audio_result(rid, seq, emotion="neutral", sound="crowd"):
    mapped = {"cheering": "positive", "applause": "positive", "booing": "negative", "crowd": "neutral"}[sound]
    accepted = mapped == emotion
    event = "crowd_" + emotion if accepted else "no_action"
    windows = [2] if accepted else [2, 4, 8]
    labels = dict(sound_label=sound, emotion_label=emotion, sound_emotion=mapped)
    visits = [dict(seconds=s, agreement=accepted, accepted=accepted, final_event=event, **labels)
              for s in windows]
    return dict(type="result", schema_version=1, request_id=rid, seq=seq, source_file="test.wav",
                file="test.wav", event=event, final_event=event, accepted=accepted, **labels,
                exit_window=windows[-1], prediction_trace=visits, visited_windows=windows, duration_ms=2.5)


def test_audio_mailbox_protocol():
    from perception.audio_bridge import AudioBridge
    bridge = AudioBridge()
    bridge._receive(dict(type="ready", schema_version=1, status="ready", model="panns_dynamic_v3"))

    def message(seq):
        return audio_result(bridge.predict_file("test.wav"), seq)

    old = message(1)
    bridge.reset()
    assert bridge.busy and bridge.predict_file("test.wav") is None
    bridge._receive(old)
    assert not bridge.busy
    assert bridge.poll_latest() is None
    bridge._receive(message(2))
    newest = message(3)
    bridge._receive(newest)
    bridge._receive(newest)
    assert bridge.dropped == 1
    assert bridge.poll_latest()["seq"] == 3
    assert bridge.poll_latest() is None


def test_default_demo_does_not_launch_worker(monkeypatch):
    import subprocess
    import sys
    import run_demo
    import perception.audio_logger as audio_logger

    def unexpected(*args, **kwargs):
        raise AssertionError("默认模式启动了子进程")

    monkeypatch.setattr(subprocess, "Popen", unexpected)
    monkeypatch.setattr(audio_logger, "AudioLogger", unexpected)
    monkeypatch.setattr(sys, "argv", ["run_demo.py", "--headless", "--seconds", "0.1"])
    run_demo.main()


def test_audio_pipe_faults(monkeypatch):
    """替身先填满 stderr，再发无效与有效消息，最后异常退出。"""
    import subprocess
    import sys
    import time
    from perception.audio_bridge import AudioBridge

    program = """
import json, sys
sys.stderr.write('diagnostic\\n' * 30000)
def emit(**msg):
    print(json.dumps(dict(schema_version=1, **msg)), flush=True)
emit(type='ready', model='panns_dynamic_v3', status='ready')
request = json.loads(input())
print('invalid json', flush=True)
emit(type='unexpected')
base = dict(type='result', file=request['file'], request_id=request['request_id'],
            seq=1, accepted=True, visited_windows=[2], source_file=request['file'],
            final_event='crowd_positive', exit_window=2, duration_ms=1.0,
            emotion_label='positive', sound_label='cheering', sound_emotion='positive',
            prediction_trace=[dict(seconds=2, emotion_label='positive', sound_label='cheering',
                                   sound_emotion='positive', accepted=True, agreement=True,
                                   final_event='crowd_positive')])
emit(event='crowd_cheering', **base)
emit(event='crowd_positive', **base)
sys.exit(7)
"""
    launch = subprocess.Popen
    monkeypatch.setattr(subprocess, "Popen", lambda cmd, **kw:
                        launch([sys.executable, "-B", "-c", program], **kw))
    bridge = AudioBridge(sys.executable)
    try:
        assert bridge.start()
        request = bridge.predict_file("test.wav")
        bridge.process.wait(timeout=5)
        deadline = time.monotonic() + 3
        while bridge.is_alive and time.monotonic() < deadline:
            time.sleep(0.005)
        result = bridge.poll_latest()
        assert result["event"] == "crowd_positive" and result["request_id"] == request
        assert not bridge.is_alive and bridge.process.returncode == 7
    finally:
        bridge.close()
    assert not bridge.threads and bridge.last_stderr == "diagnostic"
    assert not bridge.busy


def test_cli_schedule_validation():
    import pytest
    from run_demo import builtin_files, parse_schedule
    files = builtin_files()
    assert len(files) == 21
    for name in files:
        cue, = parse_schedule([f"0:{name}"], 2, files)
        assert cue.seconds == 0 and cue.filename == name
    assert len(parse_schedule(["110:cheer1.mp3", "120:boo2.wav"], 2, files)) == 2
    for invalid in (["-1:boo2.wav"], ["121:boo2.wav"], ["nan:boo2.wav"], ["inf:boo2.wav"],
                    ["1:../boo2.wav"], ["2:C:/boo2.wav"], ["0:other.wav"], ["0:x:boo2.wav"],
                    ["60:boo2.wav", "50:boo2.wav"], ["1:boo2.wav", "10:cheer1.mp3"],
                    ["0:boo2.wav", "10:boo2.wav", "20:boo2.wav"]):
        with pytest.raises(ValueError):
            parse_schedule(invalid, 2, files)


def test_sim_clock_delay_reset_and_failure():
    from types import SimpleNamespace
    from run_demo import AudioCue, DemoAudio
    from perception.audio_bridge import AudioBridge
    from perception.audio_hud import AudioHUD
    bridge = AudioBridge()
    bridge.online = True
    show = DemoAudio(bridge)
    show.plans = [AudioCue(15, "cheer1.mp3"), AudioCue(45, "boo2.wav")]
    show.tick_plans(14.99)
    assert not show.used
    show.tick_plans(15)
    first = show.plans[0].request_id
    show.tick_plans(15)
    assert show.used == 1
    show.tick_plans(45)
    assert show.plans[1].due and show.plans[1].actual is None
    bridge._receive(dict(type="error", schema_version=1, request_id=first, code="decode_failed"))
    show.poll()
    assert show.plans[0].recognition == "识别失败" and not bridge.busy
    show.player = SimpleNamespace(busy=True, ready=True)
    show.tick_plans(45.5)
    assert show.used == 1
    show.player = None
    show.reset()
    show.tick_plans(.5)
    assert show.used == 2 and show.plans[1].actual == 46
    assert show.next_index == 2
    hud = AudioHUD(show)
    assert any("实际 46.00 秒" in line for line in hud.lines("idle", False))
    show.reset()
    show.tick_plans(120)
    assert show.used == 2


def test_headless_late_plan_and_route_end(monkeypatch):
    import run_demo
    from types import SimpleNamespace
    from perception.audio_bridge import AudioBridge
    bridge = AudioBridge()
    bridge.online = True
    show = run_demo.DemoAudio(bridge)
    show.plans = [run_demo.AudioCue(0, "cheer1.mp3"), run_demo.AudioCue(120, "boo2.wav")]
    ticks = []
    def predict(name):
        rid = AudioBridge.predict_file(bridge, name)
        emotion, sound = ("positive", "cheering") if name.startswith("cheer") else ("negative", "booing")
        reply = audio_result(rid, len(ticks) + 1, emotion, sound)
        reply.update(file=name, source_file=name)
        bridge._receive(reply)
        ticks.append(show.elapsed)
        return rid
    monkeypatch.setattr(bridge, "predict_file", predict)
    original = show.schedule
    finished = []
    def observe(sim):
        if sim.controller.route is None and not finished:
            finished.append(sim.data.time)
        original(sim)
    monkeypatch.setattr(show, "schedule", observe)
    args = SimpleNamespace(action="full", seconds=1, perception="ground_truth", screenshot=None)
    with ArenaSimulation() as sim:
        run_demo.run_headless(sim, args, show)
        assert np.allclose(ticks, [0, 120])
        assert abs(finished[0] - 50.40) < 0.00001
        assert sim.last_event.event == "high_five" and abs(sim.last_event.timestamp - 16.16666667) < 1e-6
        assert sim.data.time >= 125 and sim.action == Action.IDLE
        assert [p.response for p in show.plans] == ["HEARTFELT SALUTE · 已完成", "RESPECT · 已完成"]


def test_audio_hud_viewer_lifecycle(monkeypatch):
    from contextlib import contextmanager
    from types import SimpleNamespace
    from unittest.mock import Mock
    import glfw
    import mujoco
    import run_demo
    from perception.audio_hud import AudioHUD
    from perception.audio_bridge import AudioBridge

    bridge = AudioBridge()
    audio = run_demo.DemoAudio(bridge)
    viewer = Mock(viewport=mujoco.MjrRect(0, 0, 960, 600))
    args = SimpleNamespace(action="full", perception="none", audio_test_file=None, camera="overview", seconds=None)
    keys = iter([glfw.KEY_HOME, glfw.KEY_DOWN, glfw.KEY_END, ord("W"), ord("C"), ord("B"),
                 glfw.KEY_SPACE, ord("R"), glfw.KEY_ENTER])
    with ArenaSimulation() as sim:
        actions = []
        @contextmanager
        def launch(*_, key_callback, **opts):
            def running():
                key = next(keys, None)
                if key is None:
                    return False
                route = sim.controller.route
                event = sim.last_event
                key_callback(key)
                actions.append(sim.action.value)
                if key in (glfw.KEY_HOME, glfw.KEY_DOWN, glfw.KEY_END):
                    assert route is sim.controller.route and event is sim.last_event
                return True
            viewer.is_running.side_effect = running
            yield viewer
        monkeypatch.setattr(run_demo.mujoco.viewer, "launch_passive", launch)
        run_demo.run_viewer(sim, args, audio)
        assert actions == ["walk"] * 3 + ["wave", "celebrate", "bow", "stop", "walk", "walk"]
        assert sim.last_event is None and bridge.session_id == 2
    assert viewer.set_images.called and viewer.clear_images.call_count == 1
    hud = AudioHUD(audio)
    hud.draw(viewer, "full", "idle", False)
    count = viewer.set_images.call_count
    hud.draw(viewer, "full", "idle", False)
    assert viewer.set_images.call_count == count


def test_hud_optional_and_headless(monkeypatch):
    from contextlib import contextmanager
    from types import SimpleNamespace
    from unittest.mock import Mock
    import run_demo
    import perception.audio_hud as module
    from perception.audio_bridge import AudioBridge

    constructor = Mock(side_effect=OSError("字体不可用"))
    monkeypatch.setattr(module, "AudioHUD", constructor)
    viewer = Mock()
    viewer.is_running.return_value = True

    @contextmanager
    def launch(*args, **kwargs):
        yield viewer

    monkeypatch.setattr(run_demo.mujoco.viewer, "launch_passive", launch)
    args = SimpleNamespace(action="idle", perception="none", audio_test_file=None,
                           camera="overview", seconds=0.001, screenshot=None)
    audio = run_demo.DemoAudio(AudioBridge())
    with ArenaSimulation() as sim:
        run_demo.run_viewer(sim, args)
        run_demo.run_headless(sim, args, audio)
        constructor.assert_not_called()
        run_demo.run_viewer(sim, args, audio)
        constructor.assert_called_once()
        assert sim.action == Action.IDLE
    assert viewer.sync.call_count == 2


def test_structured_audio_log(tmp_path, capsys):
    from datetime import datetime
    import re
    from perception.audio_bridge import AudioBridge
    from perception.audio_hud import AudioHUD
    from perception.audio_logger import AudioLogger

    directory = tmp_path / "logs"
    logger = AudioLogger(directory)
    bridge = AudioBridge(logger=logger)
    bridge._receive(dict(type="ready", schema_version=1, status="ready", model="panns_dynamic_v3"))
    from run_demo import DemoAudio, AudioCue
    show = DemoAudio(bridge)
    hud = AudioHUD(show)
    expected = []
    for seq, (emotion, sound) in enumerate([
        ("positive", "cheering"), ("positive", "applause"), ("negative", "booing"),
        ("neutral", "crowd"), ("negative", "cheering"),
    ], 1):
        rid = bridge.predict_file("test.wav")
        assert bridge.predict_file("other.wav") is None
        bridge._receive(audio_result(rid, seq, emotion, sound))
        result = bridge.poll_latest()
        cue = AudioCue(0, "test.wav", actual=0, request_id=rid, result=result)
        show.plans = [cue]
        from perception.audio_logger import LABELS
        assert any(LABELS[result["event"]] in line for line in hud.lines("idle", False))
        expected.append(cue.result)
    bridge.reset()
    rid = bridge.predict_file("missing.mp3")
    bridge._receive(dict(schema_version=1, type="error", request_id=rid, code="invalid_file"))
    logger.close()
    logger.close()
    assert not logger.available and logger.closed
    assert re.fullmatch(r"audio_response_\d{8}-\d{6}-\d{6}_\d+\.jsonl", logger.path.name)
    records = [json.loads(line) for line in logger.path.read_text(encoding="utf8").splitlines()]
    assert all(datetime.fromisoformat(r["timestamp"]).utcoffset() is not None for r in records)
    types = [r["event_type"] for r in records]
    assert types[:2] == ["audio_logger_started", "audio_worker_ready"]
    assert types[-4:] == ["audio_reset", "audio_request_submitted", "audio_request_error", "audio_logger_closed"]
    assert records[-2]["request_id"] == rid and records[-2]["session_id"] == 1
    assert types.count("audio_request_busy") == 5
    results = [r for r in records if r["event_type"] in ("audio_result", "audio_unconfirmed")]
    assert len(results) == 5 and results[-1]["event_type"] == "audio_unconfirmed"
    lines = capsys.readouterr().err.splitlines()
    assert len(lines) == len(records)
    for line, row in zip(lines, records, strict=True):
        assert row["message_zh"] in line
        if "seq" in row:
            from perception.audio_logger import LABELS
            assert f"序号={row['seq']}" in line and LABELS[row["final_event"]] in line
    for seq, (row, history) in enumerate(zip(results, expected, strict=True), 1):
        assert seq == row["seq"] and all(history[k] == v for k, v in row.items())
    original = logger.path.read_bytes()
    second = AudioLogger(directory)
    second.close()
    assert second.path != logger.path and logger.path.read_bytes() == original


def test_six_audio_poses():
    from g1_arena.controller import PRESETS
    signatures = set()
    with ArenaSimulation() as sim:
        m = sim.model
        pelvis = m.body("pelvis").id
        for action in PRESETS:
            sim.reset()
            previous = sim.data.qpos.copy()
            assert sim.controller.start_audio_action(action)
            trajectory = hashlib.sha256()
            while sim.controller.upper_action == action:
                sim.step()
                q = sim.data.qpos.copy()
                trajectory.update(q.tobytes())
                assert np.max(np.abs(q - previous)) < 0.04
                previous = q
                assert np.all(q[7:] >= m.jnt_range[1:, 0]) and np.all(q[7:] <= m.jnt_range[1:, 1])
                x, y = (sim.data.subtree_com[pelvis] - q[:3])[:2]
                assert -0.05 < x < 0.12 and abs(y) < 0.12
                for contact in sim.data.contact:
                    assert not all(m.body_rootid[b] == pelvis for b in m.geom_bodyid[contact.geom])
            signatures.add(trajectory.digest())
            assert sim.action == Action.IDLE
            np.testing.assert_allclose(previous[7:], sim.controller.home[7:], atol=1e-10)
    assert len(signatures) == 6


def test_show_quota_reset_and_rejection():
    from run_demo import DemoAudio
    from perception.audio_bridge import AudioBridge
    bridge = AudioBridge()
    show = DemoAudio(bridge)
    assert not show.submit("boo2.wav") and show.used == 0
    bridge.online = True
    assert not show.submit("../unknown.wav") and show.used == 0
    first = show.submit("cheer5.mp3")
    assert first and not show.submit("boo2.wav") and show.used == 1
    def reply(rid, seq, name):
        message = audio_result(rid, seq, "negative", "cheering")
        message.update(file=name, source_file=name)
        bridge._receive(message)
        show.poll()
    reply(first, 1, "cheer5.mp3")
    assert not show.queue
    show.reset()
    second = show.submit("boo2.wav")
    show.reset()
    reply(second, 2, "boo2.wav")
    assert not show.queue and show.used == 2 and not show.submit("cheer1.mp3")
    assert DemoAudio(bridge).used == 0


def test_upper_fifo_matches_silent_route():
    import run_demo
    from perception.audio_bridge import AudioBridge
    from types import SimpleNamespace
    args = SimpleNamespace(action="full", perception="ground_truth")
    for role, mapping in run_demo.RESPONSES.items():
        bridge = AudioBridge()
        bridge.online = True
        show = run_demo.DemoAudio(bridge, role)
        with ArenaSimulation() as sim, ArenaSimulation() as silent:
            sources = [run_demo.make_perception(args) for _ in range(2)]
            for stage in (sim, silent):
                run_demo.start_action(stage, "full")
            route = sim.controller.route
            starts = []
            changed = set()
            for tick in range(1, math.ceil(route.end / sim.timestep) + 1):
                for stage, source in zip((sim, silent), sources):
                    stage.step()
                    run_demo.poll_perception(stage, source)
                if tick in (360, 5400):
                    positive = tick == 360
                    name = "cheer1.mp3" if positive else "boo2.wav"
                    rid = show.submit(name)
                    msg = audio_result(rid, show.used, "positive" if positive else "negative",
                                       "cheering" if positive else "booing")
                    msg.update(file=name, source_file=name)
                    bridge._receive(msg)
                show.poll()
                show.schedule(sim)
                upper = sim.controller.upper_action
                if upper and upper not in starts:
                    starts.append(upper)
                    assert route.depart <= sim.controller.route_time < route.arrival
                # 自由基座七维及双腿十二个关节。
                assert np.array_equal(sim.data.qpos[:19], silent.data.qpos[:19])
                assert sim.controller.route_time == silent.controller.route_time
                assert sim.last_event == silent.last_event
                if not np.array_equal(sim.data.qpos[19:], silent.data.qpos[19:]):
                    assert upper and not sim.controller.upper_blocker
                    changed.add(upper)
            assert starts == [mapping["crowd_positive"], mapping["crowd_negative"]]
            assert changed == set(starts) and not show.queue and not show.running
            assert sim.last_event.event == "high_five" and abs(sim.last_event.timestamp - 16.16666667) < 1e-6
            assert sim.controller.route is silent.controller.route is None
            assert abs(sim.data.time - 50.40) < 1e-5
            np.testing.assert_array_equal(sim.data.qpos, silent.data.qpos)


def test_high_five_preempts_and_resumes_upper():
    import run_demo
    from perception.audio_bridge import AudioBridge
    bridge = AudioBridge()
    bridge.online = True
    show = run_demo.DemoAudio(bridge)
    with ArenaSimulation() as sim:
        ctrl = sim.controller
        show.queue.extend([dict(action=Action.RESPECT), dict(action=Action.WELCOME)])
        show.schedule(sim)
        sim.step(150)
        run_demo.start_action(sim, "interaction")
        route = ctrl.route
        sim.execute(Action.CUP_EAR)
        assert ctrl.route is route and ctrl.upper_action == Action.RESPECT and ctrl.route_time == 0
        sim.step()
        show.schedule(sim)
        assert show.running is None and ctrl.release_left > 0
        assert [x["action"] for x in show.queue] == [Action.RESPECT, Action.WELCOME]
        elapsed = show.queue[0]["resume_at"]
        assert abs(elapsed - 1.25) < 1e-9
        sim.step(60)
        assert not ctrl.release_left and not ctrl.upper_delta and ctrl.route is route
        while ctrl.route:
            sim.step()
            show.schedule(sim)
        assert ctrl.upper_action == Action.RESPECT and ctrl.upper_time == elapsed
        bridge.online = False
        show.schedule(sim)
        assert not ctrl.upper_action and not show.queue and not show.running
        bridge.online = True
        show.queue.append(dict(action=Action.RESPECT))
        show.schedule(sim)
        sim.submit_event(SimulationEvent("emergency_stop", 1, 0, "test"))
        show.schedule(sim)
        assert show.stopped and not ctrl.upper_action and not show.running
        sim.reset()
        show.reset()
        assert not ctrl.upper_delta and not ctrl.upper_action


def test_audio_arrival_during_route_phases():
    from run_demo import DemoAudio, start_action
    from perception.audio_bridge import AudioBridge
    with ArenaSimulation() as sim:
        for phase in ("entry", "wave", "depart", "turn_end", "arrival"):
            sim.reset()
            start_action(sim, "full")
            route = sim.controller.route
            sim.step(math.ceil((getattr(route, phase) + 0.7) / sim.timestep))
            bridge = AudioBridge()
            bridge.online = True
            show = DemoAudio(bridge, "heel", 1)
            rid = show.submit("boo2.wav")
            msg = audio_result(rid, 1, "negative", "booing")
            msg.update(file="boo2.wav", source_file="boo2.wav")
            bridge._receive(msg)
            show.poll()
            before = sim.data.qpos.copy()
            show.schedule(sim)
            np.testing.assert_array_equal(before, sim.data.qpos)
            assert sim.controller.route is route
            if phase in ("depart", "turn_end"):
                assert show.running["action"] == Action.CUP_EAR and not show.queue
            else:
                assert not show.running and show.queue[0]["action"] == Action.CUP_EAR
            sim.execute(Action.STOP)
            show.schedule(sim)
            assert not show.queue and show.stopped
            show.reset()
            assert show.used == 1 and not show.submit("boo2.wav")


def test_logging_failure_and_offline(tmp_path, capsys):
    from perception.audio_logger import AudioLogger
    from perception.audio_bridge import AudioBridge
    logger = AudioLogger(tmp_path)
    bridge = AudioBridge(tmp_path / "missing.exe", logger=logger)
    assert not bridge.start()
    assert logger.last_event["event_type"] == "audio_worker_offline"
    logger._file.close()  # 模拟运行中的文件写入失败。
    with ArenaSimulation() as sim:
        bridge.reset()
        assert not logger.available and logger.last_event["event_type"] == "audio_logger_error"
        sim.step()
        assert sim.data.time > 0
    logger.close()
    assert "声音日志写入失败" in capsys.readouterr().err


def test_prediction_slot_errors_and_sessions():
    from perception.audio_bridge import AudioBridge
    bridge = AudioBridge()
    assert bridge.predict_file("test.wav") is None
    bridge.online = True
    for reset in (False, True):
        rid = bridge.predict_file("test.wav")
        if reset:
            bridge.reset()
        assert bridge.busy and bridge.predict_file("again.wav") is None
        bridge._receive(dict(type="error", schema_version=1, request_id="other", code="prediction_failed"))
        assert bridge.busy
        bridge._receive(dict(type="error", schema_version=1, request_id=rid, code="prediction_failed"))
        assert not bridge.busy and bridge.poll_latest() is None
    rid = bridge.predict_file("test.wav")
    bridge._receive(dict(type="stopped", schema_version=1, status="ok"))
    assert rid and not bridge.is_alive and not bridge.busy


def test_worker_rejects_overlapping_predictions(monkeypatch):
    from io import StringIO
    from threading import Event
    monkeypatch.syspath_prepend(str(ROOT / "voiceThings/codes"))
    import voice_worker

    entered, release = Event(), Event()
    calls = []

    class Worker:
        def predict(self, name, rid):
            calls.append(rid)
            entered.set()
            assert release.wait(5)
            raise RuntimeError("injected failure")

    def commands():
        yield dict(type="predict_file", request_id="first", file="test.wav"), None
        assert entered.wait(5)
        yield dict(type="predict_file", request_id="second", file="test.wav"), None
        release.set()
        yield dict(type="shutdown"), None

    monkeypatch.setattr(voice_worker, "commands", commands)
    output = StringIO()
    assert voice_worker.serve(Worker(), output) == 0
    messages = [json.loads(line) for line in output.getvalue().splitlines()]
    assert [(m["request_id"], m["code"]) for m in messages[:-1]] == [
        ("second", "busy"), ("first", "prediction_failed")]
    assert messages[-1]["type"] == "stopped" and calls == ["first"]


def test_deployed_audio_individual_requests():
    """有本地声音环境时，逐条核验真实 JSONL 结果与第四阶段的轨迹。"""
    import time
    import pytest
    from perception.audio_bridge import AudioBridge
    bridge = AudioBridge()
    if not bridge.python.is_file():
        pytest.skip("未配置可选声音环境")
    deployment = ROOT / "voiceThings/deployment/panns_dynamic_v3"
    reference = json.loads((deployment / "verification.json").read_bytes())
    assert len({r["filename"] for r in reference["traces"]}) == 21
    try:
        assert bridge.start(), bridge.last_error
        for seq, row in enumerate(reference["traces"], 1):
            request = bridge.predict_file(row["filename"])
            assert request
            deadline = time.monotonic() + 15
            while (result := bridge.poll_latest()) is None:
                assert bridge.is_alive and time.monotonic() < deadline, bridge.last_error
                time.sleep(0.002)
            expected = row["after"]
            assert result["request_id"] == request and result["seq"] == seq
            assert result["source_file"] == row["filename"] and not bridge.busy
            assert result["final_event"] == expected["final_event"]
            assert result["exit_window"] == expected["exit_seconds"]
            assert result["accepted"] == expected["visits"][-1]["accepted"]
            assert result["duration_ms"] >= 0
            for visit, saved in zip(result["prediction_trace"], expected["visits"], strict=True):
                assert visit["seconds"] == saved["seconds"]
                assert visit["emotion_label"] == saved["event_head"]
                assert visit["sound_label"] == saved["sound_head"]
                assert "crowd_" + visit["sound_emotion"] == saved["mapped_sound_event"]
                assert visit["agreement"] == visit["accepted"] == saved["accepted"]
                assert visit["final_event"] == saved["event"]
        assert bridge.dropped == 0 and bridge.poll_latest() is None
    finally:
        bridge.close()


def test_high_five_dock_handover():
    """停靠期间仅抢占一次，起步第一帧按中断时钟恢复。"""
    import run_demo
    from perception.audio_bridge import AudioBridge
    from perception.ground_truth import GroundTruthPerception

    bridge = AudioBridge()
    bridge.online = True
    show = run_demo.DemoAudio(bridge)
    with ArenaSimulation() as sim:
        run_demo.start_action(sim, "full")
        ctrl = sim.controller
        route = ctrl.route
        sim.step(math.floor((route.stop - 1.5) / sim.timestep))
        show.queue.append(dict(action=Action.BOO_TAUNT))
        show.schedule(sim)
        source = GroundTruthPerception()
        transitions = []
        events = []
        paused = None
        while ctrl.route_time < route.depart + 0.5:
            previous = ctrl.upper_action
            sim.step()
            for event in source.poll(sim):
                events.append(event)
                sim.submit_event(event)
            show.schedule(sim)
            if previous != ctrl.upper_action:
                transitions.append(ctrl.upper_action)
                if ctrl.upper_action is None:
                    paused = show.queue[0]["resume_at"]
                else:
                    assert ctrl.upper_time == paused
            if route.stop <= ctrl.route_time < route.depart:
                assert not ctrl.upper_action and len(show.queue) == 1
        assert transitions == [None, Action.BOO_TAUNT]
        assert len(events) == 1 and 0 <= events[0].metadata["surface_gap_m"] < 1e-5
        assert ctrl.route is route and ctrl.route_time > route.depart
        assert not show.queue and ctrl.upper_time > paused
