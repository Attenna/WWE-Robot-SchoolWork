"""G1 的可替换脚本动作层。

当前实现直接写入关节角和浮动基座位姿，用于稳定的场景与流程演示。
它不是经过训练的动力学步行策略；后续可在本类位置替换为 RL/MPC 控制器。
"""

from __future__ import annotations

from enum import Enum
import math
from typing import Iterable

import mujoco
import numpy as np

from .route import smooth
from .config import RING_APPROACH, ROBOT_START, WALK_SPEED, WALK_STEP_FREQUENCY


class Action(str, Enum):
    IDLE = "idle"
    WALK = "walk"
    WAVE = "wave"
    CELEBRATE = "celebrate"
    BOW = "bow"
    STOP = "stop"


    HEARTFELT_SALUTE = "heartfelt_salute"
    RESPECT = "respect"
    WELCOME = "welcome"
    DISMISSIVE = "dismissive"
    CUP_EAR = "cup_ear"
    ARROGANCE = "arrogance"


# 每段用时一秒。缺省关节回到站姿，相邻相同姿态表示停留。
CHEST = dict(right_shoulder_pitch=-0.30, right_shoulder_roll=-0.35, right_shoulder_yaw=0.80, right_elbow=-0.63)
OPEN = dict(left_shoulder_roll=0.96, right_shoulder_roll=-0.96,
            left_elbow=0.60, right_elbow=0.60)
EAR = dict(right_shoulder_pitch=0.97, right_shoulder_roll=-1.816,
           right_shoulder_yaw=-2.112, right_elbow=-1.044, waist_pitch=0.13)
HIPS = dict(left_shoulder_roll=0.24, right_shoulder_roll=-0.24,
            left_shoulder_pitch=0.66, right_shoulder_pitch=0.66,
            left_shoulder_yaw=-0.26, right_shoulder_yaw=0.26,
            left_elbow=-0.16, right_elbow=-0.16, waist_pitch=-0.12)
SWEEP = dict(right_shoulder_roll=-1.05, right_shoulder_pitch=-0.46,
             right_elbow=0.55, right_wrist_yaw=-0.48, waist_yaw=0.18)
PRESETS = {
    Action.HEARTFELT_SALUTE: ({}, dict(CHEST, waist_pitch=0.12), OPEN, OPEN, {}),
    Action.RESPECT: ({}, CHEST, dict(CHEST, waist_pitch=0.26), dict(CHEST, waist_pitch=0.26), CHEST, {}),
    Action.WELCOME: ({}, OPEN, dict(OPEN, left_elbow=1.28, waist_yaw=0.22),
                     dict(OPEN, right_elbow=1.28, waist_yaw=-0.22), OPEN, OPEN, {}),
    Action.DISMISSIVE: ({}, dict(right_shoulder_pitch=-0.72, right_elbow=1.45),
                        SWEEP, SWEEP, {}),
    Action.CUP_EAR: ({}, dict(EAR, waist_pitch=0), EAR, EAR, {}),
    Action.ARROGANCE: ({}, dict(HIPS, waist_pitch=0), HIPS, HIPS, {}),
}


UPPER_JOINTS = {"waist_pitch", "waist_yaw"} | {
    f"{side}_{joint}" for side in ("left", "right")
    for joint in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_yaw")
}
HANDOVER = 0.35


class G1MotionController:
    """管理 G1 的 29 个关节和浮动基座，输出一帧目标 qpos。"""

    def __init__(self, model: mujoco.MjModel) -> None:
        self.model = model
        key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "stand")
        if key_id < 0:
            raise ValueError("G1 模型缺少 stand keyframe")
        self.home = model.key_qpos[key_id].copy()
        self.qpos = self.home.copy()
        self.joint_addresses = {
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id): int(model.jnt_qposadr[joint_id])
            for joint_id in range(model.njnt)
            if model.jnt_type[joint_id] != mujoco.mjtJoint.mjJNT_FREE
        }
        self.clear_upper()
        self.route = None
        self.action = Action.IDLE
        self.action_time = 0.0
        self.action_duration = math.inf
        self.speed = WALK_SPEED
        self.base_position = np.array(ROBOT_START, dtype=float)
        self.base_quaternion = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
        self.walk_start = self.base_position.copy()
        self.walk_target = self.base_position.copy()
        self.previous_position = self.base_position.copy()
        self.linear_velocity = np.zeros(3)

    def reset(self) -> None:
        self.clear_upper()
        self.route = None
        self.action = Action.IDLE
        self.action_time = 0.0
        self.action_duration = math.inf
        self.base_position = np.array(ROBOT_START, dtype=float)
        self.base_quaternion = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
        self.previous_position = self.base_position.copy()
        self.linear_velocity.fill(0.0)
        self.qpos = self.home.copy()

    def execute(
        self,
        action: Action | str,
        *,
        target: Iterable[float] | None = None,
        duration: float | None = None,
        speed: float | None = None,
    ) -> None:
        requested = Action(action)
        if requested in PRESETS:
            self.start_audio_action(requested)
            return
        if requested == Action.STOP:
            self.clear_upper()
        self.route = None
        self.action = requested
        self.action_time = 0.0
        self.speed = max(0.05, WALK_SPEED if speed is None else float(speed))
        self.action_duration = math.inf
        if self.action == Action.WALK:
            target_array = np.array(RING_APPROACH if target is None else list(target), dtype=float)
            if target_array.size == 2:
                target_array = np.array([target_array[0], target_array[1], self.base_position[2]])
            if target_array.shape != (3,):
                raise ValueError("target 必须是 [x, y] 或 [x, y, z]")
            self.walk_start = self.base_position.copy()
            self.walk_target = target_array
            distance = float(np.linalg.norm(self.walk_target[:2] - self.walk_start[:2]))
            self.action_duration = distance / self.speed
            if distance > 1e-6:
                direction = self.walk_target[:2] - self.walk_start[:2]
                yaw = math.atan2(direction[1], direction[0])
                self.base_quaternion = np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])
        elif self.action in (Action.WAVE, Action.CELEBRATE, Action.BOW):
            self.action_duration = duration or {Action.WAVE: 4.0, Action.CELEBRATE: 3.0, Action.BOW: 2.5}[self.action]

    def _joint(self, name: str) -> int:
        return self.joint_addresses[name]

    def _apply_walk(self, gait_time=None) -> None:
        phase = 2.0 * math.pi * WALK_STEP_FREQUENCY * (self.action_time if gait_time is None else gait_time)
        swing = math.sin(phase)
        left_lift = max(0.0, math.sin(phase))
        right_lift = max(0.0, -math.sin(phase))
        joints = {
            "left_hip_pitch_joint": -0.24 * swing,
            "right_hip_pitch_joint": 0.24 * swing,
            "left_knee_joint": 0.10 + 0.30 * left_lift,
            "right_knee_joint": 0.10 + 0.30 * right_lift,
            "left_ankle_pitch_joint": 0.12 * swing - 0.12 * left_lift,
            "right_ankle_pitch_joint": -0.12 * swing - 0.12 * right_lift,
            "left_hip_roll_joint": 0.035,
            "right_hip_roll_joint": -0.035,
            "left_shoulder_pitch_joint": self.home[self._joint("left_shoulder_pitch_joint")] + 0.18 * swing,
            "right_shoulder_pitch_joint": self.home[self._joint("right_shoulder_pitch_joint")] - 0.18 * swing,
        }
        for name, value in joints.items():
            self.qpos[self._joint(name)] = value
        self.qpos[2] += 0.012 * (1.0 - math.cos(2.0 * phase))

    def _apply_wave(self) -> None:
        self.qpos[self._joint("right_shoulder_pitch_joint")] = -0.45
        self.qpos[self._joint("right_shoulder_roll_joint")] = -1.30
        self.qpos[self._joint("right_shoulder_yaw_joint")] = 0.15
        self.qpos[self._joint("right_elbow_joint")] = 0.45
        self.qpos[self._joint("right_wrist_yaw_joint")] = 0.65 * math.sin(2.0 * math.pi * 1.8 * self.action_time)

    def _apply_celebrate(self) -> None:
        bounce = 0.025 * math.sin(2.0 * math.pi * 2.0 * self.action_time)
        self.qpos[self._joint("left_shoulder_pitch_joint")] = -0.40
        self.qpos[self._joint("right_shoulder_pitch_joint")] = -0.40
        self.qpos[self._joint("left_shoulder_roll_joint")] = 1.30
        self.qpos[self._joint("right_shoulder_roll_joint")] = -1.30
        self.qpos[self._joint("left_elbow_joint")] = 0.35
        self.qpos[self._joint("right_elbow_joint")] = 0.35
        self.qpos[2] += bounce

    def _apply_bow(self) -> None:
        progress = min(1.0, self.action_time / 0.6, max(0.0, (self.action_duration - self.action_time) / 0.6))
        self.qpos[self._joint("waist_pitch_joint")] = 0.42 * progress

    def clear_upper(self):
        self.upper_action = None
        self.upper_time = self.acquire_time = self.release_left = 0.0
        self.interrupted_at = None
        self.upper_delta = {}

    @property
    def route_phase(self):
        r = self.route
        if not r:
            return "无活动路线"
        t = self.route_time
        for end, name in ((r.entry, "入场"), (r.stop, "靠近观众"), (r.wave, "停靠"),
                          (r.depart, "HIGH FIVE"), (r.turn_end, "撤步"),
                          (r.rejoin, "返回通道"), (r.arrival, "返程"), (r.end, "终场致意")):
            if t < end:
                return name
        return "收势完成"

    @property
    def upper_blocker(self):
        if self.route:
            if self.route_time < self.route.depart:
                return "等待 HIGH FIVE 交还关节"
            if self.route_time >= self.route.arrival - HANDOVER:
                return "终场庆祝占用上肢"
        elif self.action not in (Action.IDLE, Action.WALK):
            return "基础动作占用上肢"
        return ""

    def start_audio_action(self, action, elapsed=0.0):
        if action not in PRESETS or self.upper_action or self.upper_blocker or self.release_left:
            return False
        self.upper_action = action
        self.upper_time = elapsed
        self.acquire_time = 0.0
        self.interrupted_at = None
        return True

    def _audio_pose(self, action, elapsed, blend=1.0):
        poses = PRESETS[action]
        t = min(elapsed, len(poses) - 1)
        i = min(int(t), len(poses) - 2)
        weight = smooth(t - i)
        a, b = poses[i:i + 2]
        for name in a.keys() | b.keys():
            if name not in UPPER_JOINTS:
                raise ValueError(f"声音动作包含非上层关节：{name}")
            joint = self.model.joint(name + "_joint")
            idx = int(joint.qposadr[0])
            base = self.qpos[idx]
            start = a.get(name, base)
            end = b.get(name, base)
            target = np.clip(start + weight * (end - start), *joint.range)
            self.qpos[idx] = base + blend * (target - base)
            self.upper_delta[idx] = self.qpos[idx] - base

    def start_route(self, route):
        self.execute(Action.WALK)
        self.route = route
        self.route_time = 0.0
        self.gait_time = 0.0
        self.route_yaw = 0.0

    def _step_over_edge(self, direction):
        edge = self.model.geom("aisle_edge_left")
        progress = direction * (self.base_position[1] - edge.pos[1])
        if abs(progress) >= 0.70:
            return
        # 左右脚依次越过灯带，另一只脚留在边缘外支撑。
        blend = smooth(min(1, (0.70 - abs(progress)) / 0.32))
        self.qpos[2] -= 0.08 * blend
        yaw = self.route_yaw
        for side, start, hip_y in (("left", -0.36, 0.118), ("right", 0.0, -0.118)):
            u = min(1, max(0, (progress - start) / 0.36))
            foot_offset = direction * 0.29 * (2 * smooth(u) - 1)
            hip_offset = self.base_position[1] + hip_y * math.cos(yaw) - edge.pos[1]
            reach = (foot_offset - hip_offset) / math.sin(yaw)
            lift = smooth(min(1, u / 0.38, (1-u) / 0.38))
            drop = 0.545 - 0.235 * lift
            # 在髋部矢状面内求两连杆逆解，踝部补偿脚掌俯仰。
            thigh, shin = 0.34, 0.30
            cosine = (reach**2 + drop**2 - thigh**2 - shin**2) / (2 * thigh * shin)
            knee = math.acos(min(1, max(-1, cosine)))
            hip = -math.atan2(reach, drop) - math.atan2(shin*math.sin(knee), thigh+shin*math.cos(knee))
            for joint, angle in (("hip_pitch", hip), ("knee", knee), ("ankle_pitch", -hip-knee)):
                j = self.model.joint(f"{side}_{joint}_joint")
                idx = int(j.qposadr[0])
                self.qpos[idx] += blend * (np.clip(angle, *j.range) - self.qpos[idx])

    def _update_route(self, dt):
        self.route_time += dt
        pos, yaw, action = self.route.sample(min(self.route_time, self.route.end))
        if self.route_time + 1e-9 >= self.route.end:
            action = "idle"
            self.route = None
        if Action(action) != self.action:
            self.action_time = 0.0
        self.action = Action(action)
        self.action_time += dt
        self.previous_position = self.base_position.copy()
        yaw_rate = (yaw - self.route_yaw) / dt
        self.route_yaw = yaw
        self.base_position = np.array(pos)
        self.base_quaternion = np.array([math.cos(yaw/2), 0, 0, math.sin(yaw/2)])
        self.qpos[:] = self.home
        self.qpos[:3] = self.base_position
        self.qpos[3:7] = self.base_quaternion
        self.linear_velocity = (self.base_position - self.previous_position) / dt
        if self.action == Action.WALK:
            forward = np.dot(self.linear_velocity[:2], [math.cos(yaw), math.sin(yaw)])
            # 转弯半径决定内外腿的步幅，原地转身时左右腿反向迈步。
            foot_speeds = [forward - 0.12*yaw_rate, forward + 0.12*yaw_rate]
            gain = min(1.0, max(map(abs, foot_speeds)) / WALK_SPEED)
            cadence = math.sqrt(gain)
            self.gait_time += dt * cadence
            self._apply_walk(self.gait_time)
            self.qpos[2] = pos[2] + cadence * (self.qpos[2] - pos[2])
            for side, foot_speed in zip(("left", "right"), foot_speeds):
                stride = foot_speed / (WALK_SPEED * cadence) if cadence else 0.0
                for name, idx in self.joint_addresses.items():
                    if name.startswith(side):
                        scale = stride if "hip_pitch" in name or "shoulder_pitch" in name else abs(stride)
                        self.qpos[idx] = self.home[idx] + scale * (self.qpos[idx] - self.home[idx])
            self._step_over_edge(1 if self.route_time < self.route.stop else -1)
        elif self.action == Action.WAVE:
            self._apply_wave()
            blend = min(1.0, self.action_time / 0.35, max(0, (self.route.depart - self.route_time) / 0.35))
            self.qpos[7:] = self.home[7:] + blend * (self.qpos[7:] - self.home[7:])
            # 手腕先沿护栏内侧上提，再向观众伸出。
            sweep = math.sin(math.pi * blend)
            self.qpos[self._joint("right_shoulder_roll_joint")] -= 0.08 * blend
            self.qpos[self._joint("right_shoulder_pitch_joint")] -= 0.55 * sweep + 0.6 * blend
            self.qpos[self._joint("right_elbow_joint")] -= sweep + 0.4 * blend
        elif self.action == Action.CELEBRATE:
            self._apply_celebrate()
            # 两臂逐渐展开、收回，脚下保持站定，腰部轻转向观众致意。
            blend = smooth(min(1, self.action_time / 0.85, (self.route.end - self.route_time) / 1.0))
            self.qpos[2] = pos[2]
            self.qpos[self._joint("waist_yaw_joint")] = 0.10 * math.sin(2.2 * self.action_time)
            self.qpos[7:] = self.home[7:] + blend * (self.qpos[7:] - self.home[7:])
        return self.qpos.copy()

    def update(self, dt: float) -> np.ndarray:
        base = self._base_update(dt)
        reason = self.upper_blocker
        if self.upper_action and reason:
            self.interrupted_at = self.upper_time
            self.upper_action = None
            self.release_left = HANDOVER
        if self.release_left > 0:
            self.release_left = max(0.0, self.release_left - dt)
            if self.route and (self.route.stop <= self.route_time < self.route.depart
                               or self.route_time >= self.route.arrival):
                self.release_left = 0.0
            gain = smooth(self.release_left / HANDOVER)
            for idx, delta in self.upper_delta.items():
                self.qpos[idx] += gain * delta
            if not self.release_left:
                self.upper_delta.clear()
            return self.qpos.copy()
        if self.upper_action is None:
            return base
        self.upper_time += dt
        self.acquire_time += dt
        if self.upper_time + 1e-9 >= len(PRESETS[self.upper_action]) - 1:
            self.clear_upper()
            return base
        self.upper_delta.clear()
        self._audio_pose(self.upper_action, self.upper_time, smooth(min(1, self.acquire_time / HANDOVER)))
        return self.qpos.copy()

    def _base_update(self, dt: float) -> np.ndarray:
        if self.route is not None:
            return self._update_route(dt)
        self.previous_position = self.base_position.copy()
        self.action_time += dt
        self.qpos[:] = self.home
        self.qpos[:3] = self.base_position
        self.qpos[3:7] = self.base_quaternion

        if self.action == Action.WALK:
            distance = float(np.linalg.norm(self.walk_target[:2] - self.walk_start[:2]))
            alpha = 1.0 if distance < 1e-6 else min(1.0, self.action_time / self.action_duration)
            self.base_position = self.walk_start + (self.walk_target - self.walk_start) * alpha
            self.qpos[:3] = self.base_position
            self._apply_walk()
        elif self.action == Action.WAVE:
            self._apply_wave()
        elif self.action == Action.CELEBRATE:
            self._apply_celebrate()
        elif self.action == Action.BOW:
            self._apply_bow()


        # 消除长时间累加浮点误差，保证第 40 秒整进入 idle，而非多走一帧。
        if self.action_time + 1e-9 >= self.action_duration:
            if self.action == Action.WALK:
                self.base_position = self.walk_target.copy()
                self.qpos[:3] = self.base_position
            self.action = Action.IDLE
            self.action_time = 0.0
            self.action_duration = math.inf

        self.linear_velocity = (self.base_position - self.previous_position) / dt
        return self.qpos.copy()
