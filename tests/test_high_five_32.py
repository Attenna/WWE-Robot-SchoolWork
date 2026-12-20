"""随机平台、分阶段抢占以及图像检测的回归测试。"""
import math

import numpy as np
import pytest

from g1_arena import ArenaSimulation, Action
from g1_arena.config import ROBOT_START, RING_APPROACH
from perception import create_perception, load_manifest
from run_demo import DemoAudio, RESPONSES, start_action
from scripts.generate_scene import build, build_manifest, generate_run, random_layout


def test_seed_extent_spacing_and_orientation():
    span = RING_APPROACH[0] - ROBOT_START[0]
    layouts = [random_layout(i) for i in range(100)]
    assert len(set(layouts)) == 100
    for layout in layouts:
        assert layout == random_layout(layout.seed)
        assert layout.center - 2.25 >= ROBOT_START[0] + 0.2 * span
        assert layout.center + 2.25 <= ROBOT_START[0] + 0.8 * span
        assert min(np.diff(layout.xs)) > 0.55
        assert layout.variants[3][1]
        assert 3 in layout.colors
    assert len({layout.colors for layout in layouts}) > 10
    for layout in layouts[:3]:
        xml = build(layout)
        assert xml == build(random_layout(layout.seed))
        labels = build_manifest(xml, layout=layout)
        with ArenaSimulation(generate_run(layout.seed)) as sim:
            for fan in labels["fans"]:
                sign = sim.model.geom(fan["sign_geom"])
                np.testing.assert_allclose(sign.pos, fan["sign"])
                np.testing.assert_allclose(sim.data.geom_xmat[sign.id].reshape(3, 3), np.eye(3))


@pytest.mark.parametrize("role", ["face", "heel"])
def test_full_handover_at_stop(role):
    from perception.audio_bridge import AudioBridge
    bridge = AudioBridge()
    bridge.online = True
    show = DemoAudio(bridge, role)
    path = generate_run(7 if role == "face" else 42)
    with ArenaSimulation(path) as sim:
        sim.manifest = load_manifest(path.with_name("scene_manifest.json"))
        source = create_perception("ground_truth", manifest=sim.manifest)
        start_action(sim, "full")
        ctrl = sim.controller
        r = ctrl.route
        actions = RESPONSES[role]
        events, edges, started = [], [], set()
        seen_candidate = False
        for tick in range(math.ceil(r.end / sim.timestep)):
            if tick == 120:
                show.queue.append(dict(action=actions["crowd_negative"]))
            if tick == int((r.stop - 2.5) / sim.timestep):
                show.queue.append(dict(action=actions["crowd_positive"]))
            before = ctrl.high_five_reserved
            sim.step()
            if ctrl.high_five_reserved != before:
                edges.append(ctrl.high_five_reserved)
            if r.gate.candidate and not r.gate.confirmed:
                seen_candidate = True
                assert not ctrl.high_five_reserved
            if ctrl.route_time < r.stop:
                assert not ctrl.high_five_reserved
            if ctrl.high_five_reserved and tick % 4 == 0:
                for event in source.poll(sim):
                    sim.submit_event(event)
                    events.append(event)
            show.schedule(sim)
            if ctrl.upper_action:
                started.add(ctrl.upper_action)
            assert sim.data.qpos[1] == 0
        assert started == {actions["crowd_positive"], actions["crowd_negative"]}
        assert seen_candidate and edges == [True, False]
        assert 0 <= r.gate.trigger_distance < r.gate.confirm_distance <= 0.25
        assert len(events) == 1 and 0 <= events[0].metadata["surface_gap_m"] <= 1e-5
        assert not show.running and not show.queue
        assert sim.action == Action.IDLE
        np.testing.assert_allclose(sim.data.qpos[:3], RING_APPROACH)


@pytest.mark.parametrize("reason", ["none", "lowered", "unreachable"])
def test_no_unconditional_high_five(reason):
    from dataclasses import replace
    with ArenaSimulation() as sim:
        if reason == "none":
            sim.interaction_source = None
        start_action(sim, "interaction")
        r = sim.controller.route
        if reason == "lowered":
            r.gate.fan = replace(r.gate.fan, hand_reaching=False)
        if reason == "unreachable":
            sim.model.geom_pos[r.gate.hand, 2] += 0.20
        sim.step(math.ceil((r.wave + 0.6) / sim.timestep))
        assert not r.gate.committed and not sim.controller.high_five_reserved
        assert sim.action == Action.IDLE


def test_green_pixels_required():
    pytest.importorskip("cv2")
    with ArenaSimulation(generate_run(7)) as sim:
        scene = load_manifest(sim.scene_path.with_name("scene_manifest.json"))
        source = create_perception("color", manifest=scene, width=960, height=540)
        frame = sim.render("interaction_neg", 960, 540)
        assert len(source.detector.detect_green_signs(frame)) == 3
        assert not source.detector.detect_green_signs(np.zeros_like(frame))
