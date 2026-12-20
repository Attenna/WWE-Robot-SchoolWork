"""接近观众、确认可达和停稳抢占分别判断。"""
from dataclasses import dataclass

import mujoco
import numpy as np

from g1_arena.controller import HIGH_FIVE_TARGET
from .robot import hand_positions


@dataclass(frozen=True)
class GateConfig:
    candidate_detection_distance: float = 0.80
    high_five_trigger_distance: float = 0.25
    exit_margin: float = 0.08
    frames: int = 3


class HighFiveGate:
    def __init__(self, sim, scene, source, config=GateConfig(), *, target_fan_id=None, target_sign_bbox=None):
        self.config = config
        self.source = source
        self.zone = scene.zone
        if target_fan_id is None:
            self.fan = min(scene.fans, key=lambda f: abs(f.hand[0] - self.zone.dock[0]))
        else:
            self.fan = scene.fan(target_fan_id)
        self.target_sign_bbox = tuple(target_sign_bbox) if target_sign_bbox is not None else None
        self.candidate = self.confirmed = self.committed = False
        self.hits = self.misses = 0
        self.confirm_distance = None
        self.trigger_distance = None
        self.last_sample = -1.0
        m = sim.model
        self.hand = m.geom(self.fan.hand_geom).id
        self.palm, = np.flatnonzero((m.geom_type == mujoco.mjtGeom.mjGEOM_MESH)
                                   & (m.geom_dataid == m.mesh("left_rubber_hand").id))
        self.arms = np.array([i for i in range(m.ngeom) if any(
            part in m.body(m.geom_bodyid[i]).name for part in ("shoulder", "elbow", "wrist"))])
        self.objects = np.array([i for i in range(m.ngeom)
                                 if m.geom(i).name.startswith(("fan_int_neg_", "barricade_int_neg"))])
        self.probe = None

    def near_platform(self, x):
        return self.zone.x[0] - 0.8 < x < self.zone.x[1] + 0.8

    def clear(self, m, d):
        # 包围球排除远处的手臂，随后检查真实几何间距。
        limit = self.zone.barricade_y - 0.20
        for i in self.arms[d.geom_xpos[self.arms, 1] + m.geom_rbound[self.arms] > limit]:
            for j in self.objects:
                if mujoco.mj_geomDistance(m, d, i, j, 0.02, None) < 0.015:
                    return False
        return True

    def reachable(self, sim):
        m = sim.model
        if self.probe is None:
            self.probe = mujoco.MjData(m)
        p = self.probe
        p.qpos[:] = sim.controller.home
        dock = sim.controller.route.dock if sim.controller.route is not None else self.zone.dock
        p.qpos[:3] = dock
        start = sim.controller.joint_addresses["left_shoulder_pitch_joint"]
        p.qpos[start:start + 7] = HIGH_FIVE_TARGET
        mujoco.mj_forward(m, p)
        gap = mujoco.mj_geomDistance(m, p, self.palm, self.hand, 1.0, None)
        return (0 <= gap <= 1e-5 and
                np.linalg.norm(hand_positions(m, p)["left"] - p.geom_xpos[self.hand]) <= 0.10)

    def update(self, sim):
        ctrl = sim.controller
        t = ctrl.route_time
        if t + sim.timestep >= ctrl.route.depart:
            self.candidate = self.confirmed = False
            self.hits = self.misses = 0
            return
        if self.source is None or self.committed or t >= ctrl.route.stop:
            return
        cfg = self.config
        pos = sim.data.qpos[:2]
        planar = np.linalg.norm(pos - sim.data.geom_xpos[self.hand, :2])
        dock = ctrl.route.dock
        dx = abs(pos[0] - dock[0])
        if planar > cfg.candidate_detection_distance + (cfg.exit_margin if self.candidate else 0):
            self.candidate = self.confirmed = False
            self.hits = self.misses = 0
            return
        self.candidate = True
        if t - self.last_sample >= 1 / 30 - 1e-9:
            self.last_sample = t
            if hasattr(self.source, "detector"):
                v = self.source
                frame = sim.render(v.camera, v.width, v.height)
                raised = any(h.fan_id == self.fan.id and h.hand == "raised"
                             and h.confidence >= v.config.min_confidence
                             for h in v.detector.detect(frame, sim.data.time))
                if hasattr(v.detector, "detect_green_signs"):
                    v.green_signs = v.detector.detect_green_signs(frame)
            else:
                raised = self.fan.hand_reaching
            valid = raised and dx <= cfg.high_five_trigger_distance and self.reachable(sim)
            self.hits = self.hits + 1 if valid else 0
            self.misses = 0 if valid else self.misses + 1
            if self.hits >= cfg.frames and not self.confirmed:
                self.confirm_distance = float(dx)
                self.confirmed = True
            if self.misses >= cfg.frames or dx > cfg.high_five_trigger_distance + cfg.exit_margin:
                self.confirmed = False
        if t + sim.timestep >= ctrl.route.stop and self.confirmed and self.hits >= cfg.frames:
            self.committed = dx <= cfg.high_five_trigger_distance and self.reachable(sim)
            if self.committed:
                self.trigger_distance = float(dx)
