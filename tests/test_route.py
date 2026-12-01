"""整段入场、互动引导边界、感知和安全打断的回归验证。"""
import math

import mujoco
import numpy as np
import pytest

from g1_arena import ArenaSimulation
from g1_arena.config import GUIDE_RADIUS, RING_APPROACH, ROBOT_START
from perception import create_perception, load_manifest
from run_demo import start_action


def test_mirrored_front_row():
    manifest = load_manifest()
    center = ROBOT_START[0] + (RING_APPROACH[0] - ROBOT_START[0]) / 3
    with ArenaSimulation() as sim:
        bodies = [sim.model.geom(fan.id + "_body").pos for fan in manifest.fans]
        assert len(bodies) == 6
        assert np.mean(bodies, axis=0) == pytest.approx([center, 3.65, 0.95], abs=0.001)
        assert np.diff([p[0] for p in bodies]) == pytest.approx([0.74] * 5)
        for fan in manifest.fans:
            assert sim.model.geom(fan.hand_geom).pos == pytest.approx(fan.hand)
            assert sim.model.geom(fan.sign_geom).pos == pytest.approx(fan.sign)


def test_full_route_speed_and_locality():
    with ArenaSimulation() as sim:
        start_action(sim, "full")
        route = sim.controller.route
        dt = sim.timestep
        positions = [sim.controller.base_position.copy()]
        yaw = [0.0]
        for _ in range(math.ceil(route.end / dt)):
            sim.step()
            positions.append(sim.controller.base_position.copy())
            yaw.append(2 * math.atan2(sim.data.qpos[6], sim.data.qpos[3]))
        positions = np.array(positions)
        velocity = np.diff(positions, axis=0) / dt
        acceleration = np.diff(velocity, axis=0) / dt
        assert np.max(np.linalg.norm(velocity, axis=1)) <= 0.501
        assert np.max(np.linalg.norm(acceleration, axis=1)) <= 0.3
        assert GUIDE_RADIUS == 0.75
        outside = np.linalg.norm(positions[:, :2] - route.dock[:2], axis=1) >= GUIDE_RADIUS
        assert np.allclose(positions[outside, 2], ROBOT_START[2])
        assert route.start_x < route.dock[0] - 3
        yaw = np.unwrap(yaw)
        mid = (yaw[:-1] + yaw[1:]) / 2
        sideways = -velocity[:, 0]*np.sin(mid) + velocity[:, 1]*np.cos(mid)
        forward = velocity[:, 0]*np.cos(mid) + velocity[:, 1]*np.sin(mid)
        assert np.max(abs(sideways)) < 0.001
        times = np.arange(len(forward))*dt
        turn = (times >= route.depart) & (times < route.turn_end)
        assert forward[~turn].min() > -1e-6
        assert forward[turn].min() < -0.10
        assert forward[turn][-1] > 0.20
        assert np.max(velocity[turn, 1]) < 1e-5
        assert route.return_start[1] < route.dock[1] - 1.0
        assert np.max(abs(np.diff(yaw))) < 1.5*dt
        assert np.allclose(positions[math.ceil(route.stop/dt):int(route.depart/dt)], route.dock)
        assert positions[0] == pytest.approx(ROBOT_START)
        assert positions[120] == pytest.approx([-23.65, 0, 0.87])
        assert positions[math.ceil(route.wave / dt)] == pytest.approx(route.dock)
        assert positions[math.ceil(route.arrival / dt)] == pytest.approx(RING_APPROACH)
        assert sim.get_state()["action"] == "idle"


def test_stop_interrupts_full_route():
    with ArenaSimulation() as sim:
        start_action(sim, "full")
        sim.step(2000)
        sim.submit_event({"event": "emergency_stop", "confidence": 1, "source": "test", "timestamp": sim.data.time})
        stopped = sim.controller.base_position.copy()
        start_action(sim, "full")
        sim.step(60)
        assert sim.controller.route is None
        assert sim.controller.base_position == pytest.approx(stopped)
        sim.reset()
        assert not sim.safety_latched
        assert sim.controller.base_position == pytest.approx(ROBOT_START)


def test_color_high_five_on_route():
    pytest.importorskip("cv2")
    with ArenaSimulation() as sim:
        vision = create_perception("color", width=960, height=540)
        start_action(sim, "full")
        sim.step(math.floor(sim.controller.route.wave / sim.timestep))
        events = []
        for _ in range(24):
            sim.step(4)
            events.extend(vision.poll(sim))
        assert [event.event for event in events] == ["high_five"]
        assert events[0].metadata["fan_id"] == load_manifest().fans[3].id


def test_final_pose_blends_to_standing():
    with ArenaSimulation() as sim:
        start_action(sim, "full")
        route = sim.controller.route
        sim.step(math.ceil(route.arrival / sim.timestep))
        poses = [sim.data.qpos.copy()]
        actions = []
        for _ in range(math.ceil(4.2 / sim.timestep)):
            sim.step()
            poses.append(sim.data.qpos.copy())
            actions.append(sim.action.value)
        poses = np.array(poses)
        assert np.allclose(poses[:, :3], RING_APPROACH)
        assert actions[0] == actions[-1] == "idle"
        assert "celebrate" in actions
        assert np.max(abs(np.diff(poses[:, 7:], axis=0))) < 0.03
        assert np.max(abs(poses[:, 7:] - sim.controller.home[7:])) > 0.8
        assert np.allclose(poses[-1, 7:], sim.controller.home[7:])


def test_clearance_at_hand_and_feet():
    with ArenaSimulation() as sim:
        start_action(sim, "full")
        model = sim.model
        wrist = np.flatnonzero(model.geom_bodyid == model.body("right_wrist_yaw_link").id)
        feet = np.flatnonzero(np.isin(model.geom_bodyid, [
            model.body(side + "_ankle_roll_link").id for side in ("left", "right")
        ]))
        fan = load_manifest().fans[3]
        obstacles = [model.geom(n).id for n in ("barricade_int_neg", "barricade_int_neg_top",
                                                 fan.hand_geom, fan.id + "_arm")]
        edge = model.geom("aisle_edge_left")
        route = sim.controller.route
        for _ in range(math.ceil(route.rejoin / sim.timestep)):
            sim.step()
            if abs(sim.data.qpos[1] - edge.pos[1]) < 0.6:
                for foot in feet:
                    assert mujoco.mj_geomDistance(model, sim.data, foot, edge.id, 0.02, None) > 0
            if route.stop < sim.data.time < route.depart:
                for hand in wrist:
                    for obstacle in obstacles:
                        assert mujoco.mj_geomDistance(model, sim.data, hand, obstacle, 0.02, None) > 0
