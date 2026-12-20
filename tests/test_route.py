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
        assert np.mean(bodies, axis=0) == pytest.approx([center, 0.89, 0.95], abs=0.001)
        assert np.diff([p[0] for p in bodies]) == pytest.approx([0.74] * 5)
        for fan in manifest.fans:
            assert sim.model.geom(fan.hand_geom).pos == pytest.approx(fan.hand)
            assert sim.model.geom(fan.sign_geom).pos == pytest.approx(fan.sign)


def test_reaching_hands_enter_interaction_zone():
    manifest = load_manifest()
    reaching = [fan for fan in manifest.fans if fan.hand_reaching]
    assert len(reaching) >= 1
    # 伸手锚点进入互动带，不再停留在护栏后方；身体仍留在护栏后。
    assert all(fan.hand[1] == pytest.approx(0.51) for fan in reaching)
    assert all(fan.hand[0] == pytest.approx(fan.sign[0] - 0.12) for fan in reaching)
    assert all(fan.hand[1] < manifest.zone.barricade_y for fan in reaching)
    assert all(fan.hand[2] == pytest.approx(1.30) for fan in reaching)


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
        assert route.dock[2] == pytest.approx(ROBOT_START[2])
        assert route.depart - route.wave == pytest.approx(1.25)
        outside = np.linalg.norm(positions[:, :2] - route.dock[:2], axis=1) >= GUIDE_RADIUS
        assert np.allclose(positions[outside, 2], ROBOT_START[2])
        assert route.start_x < route.dock[0]
        yaw = np.unwrap(yaw)
        mid = (yaw[:-1] + yaw[1:]) / 2
        sideways = -velocity[:, 0]*np.sin(mid) + velocity[:, 1]*np.cos(mid)
        forward = velocity[:, 0]*np.cos(mid) + velocity[:, 1]*np.sin(mid)
        assert np.max(abs(sideways)) < 0.001
        times = np.arange(len(forward))*dt
        assert np.allclose(positions[:, 1], ROBOT_START[1])
        assert np.allclose(yaw, 0)
        assert forward.min() >= -1e-6
        assert forward[times > route.depart].max() == pytest.approx(0.5)
        assert route.depart - route.stop == pytest.approx(1.40)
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


def test_platform_on_aisle_and_obstacle_clearance():
    from g1_arena.route import EntranceRoute, Obstacle

    with ArenaSimulation() as sim:
        platform = sim.model.geom("interaction_platform")
        rail = sim.model.geom("barricade_int_neg_top")
        aisle = sim.model.geom("entrance_aisle")
        assert platform.pos[2] - platform.size[2] == pytest.approx(aisle.pos[2] + aisle.size[2])
        assert 0.45 < rail.pos[1] - rail.size[1] < platform.pos[1] - platform.size[1]
        assert platform.pos[1] + platform.size[1] < aisle.size[1]
        for fan in load_manifest().fans:
            assert sim.model.geom(fan.id + "_body").pos[1] == pytest.approx(platform.pos[1])
        route = EntranceRoute(load_manifest().zone.dock, obstacle=Obstacle(-12, -11.7, 0.1, 0.4, "left"))
        assert any(route.sample(t)[0][1] < 0 for t in np.arange(route.depart, route.arrival, 0.1))


def test_high_five_geometry():
    from perception.robot import hand_positions

    with ArenaSimulation() as sim:
        start_action(sim, "full")
        route = sim.controller.route
        m, d = sim.model, sim.data
        fan = load_manifest().fans[3]
        target = m.geom(fan.hand_geom).id
        robot = np.flatnonzero(m.geom_bodyid)
        obstacles = np.array([i for i in range(m.ngeom) if m.geom(i).name.startswith(
            ("fan_int_neg_", "barricade_int_neg", "interaction_platform", "aisle_edge_"))])
        palm, = [i for i in robot if m.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH
                 and m.geom_dataid[i] == m.mesh("left_rubber_hand").id]
        contact = []
        for _ in range(math.ceil(route.end / sim.timestep)):
            sim.step()
            if route.stop <= d.time < route.depart:
                np.testing.assert_allclose(d.qpos[:3], route.dock)
                np.testing.assert_allclose(d.qpos[7:22], sim.controller.home[7:22])
                assert np.all(d.qpos[-14:-7] >= m.jnt_range[-14:-7, 0])
                assert np.all(d.qpos[-14:-7] <= m.jnt_range[-14:-7, 1])
                assert not any(all(m.geom_bodyid[c.geom]) for c in d.contact)
                gap = mujoco.mj_geomDistance(m, d, palm, target, 1, None)
                assert gap >= 0
                if gap < 1e-5:
                    contact.append(d.time)
                    assert np.linalg.norm(hand_positions(m, d)["left"] - d.geom_xpos[target]) < 0.10
                    assert d.body("left_wrist_yaw_link").xmat.reshape(3, 3)[1, 1] < -0.99
            # 用包围球排除远处的几何体，包含不参与默认碰撞的视觉网格。
            platform = m.geom("interaction_platform")
            if abs(d.qpos[0] - platform.pos[0]) > platform.size[0] + 1.0:
                continue
            # 静态障碍物的局部包围盒转为世界轴对齐包围盒，避免长灯带的包围球覆盖全场。
            rot = d.geom_xmat[obstacles].reshape(-1, 3, 3)
            half = np.einsum("ijk,ik->ij", abs(rot), m.geom_aabb[obstacles, 3:])
            center = d.geom_xpos[obstacles] + np.einsum("ijk,ik->ij", rot, m.geom_aabb[obstacles, :3])
            delta = np.maximum(0, abs(d.geom_xpos[robot, None] - center) - half)
            bound = m.geom_rbound[robot, None] + 0.04
            rows, cols = np.nonzero(np.sum(delta**2, axis=2) < bound**2)
            for i, j in zip(robot[rows], obstacles[cols]):
                if i == palm and j == target:
                    continue
                gap = mujoco.mj_geomDistance(m, d, i, j, 1, None)
                assert gap > 0, (d.time, m.body(m.geom_bodyid[i]).name, m.geom(j).name, gap)
        assert contact[-1] - contact[0] >= 0.18
        assert d.qpos[:3] == pytest.approx(RING_APPROACH)
