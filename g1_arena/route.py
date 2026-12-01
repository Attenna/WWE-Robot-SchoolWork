"""以弧长描述前进行走，以路径切线控制机身朝向。"""
import math

import numpy as np

from .config import GUIDE_RADIUS, RING_APPROACH, ROBOT_START, WALK_SPEED


def smooth(u):
    return u**3 * (10 + u * (-15 + 6*u))


def integrate_xy(samples, yaw, speed):
    velocity = np.array([np.cos(yaw), np.sin(yaw)]) * speed
    steps = (velocity[:, 1:] + velocity[:, :-1]) * np.diff(samples) / 2
    return np.column_stack((np.zeros(2), steps.cumsum(axis=1)))


class RetreatTurn:
    """倒步脱离停靠点，随后向前迈入返程弧线。"""

    def __init__(self, start_yaw, end_yaw):
        self.duration = 10.0
        self.start_yaw = start_yaw
        self.end_yaw = end_yaw
        self.grid = np.linspace(0, 1, 4097)
        yaw = self.heading(self.grid)
        # 速度随机身朝向换向，世界坐标的 y 速度始终朝通道一侧。
        speed = -0.26 * np.sin(yaw) * smooth(np.minimum(1, self.grid / 0.25))
        self.xy = integrate_xy(self.grid * self.duration, yaw, speed)
        self.exit_speed = speed[-1]

    def heading(self, u):
        return self.start_yaw + (self.end_yaw - self.start_yaw) * smooth(u)

    def offset(self, u):
        return np.array([np.interp(u, self.grid, axis) for axis in self.xy])


class TurningArc:
    """对单位切向量积分，再按观众与中心线的间距缩放弧长。"""

    def __init__(self, lateral, inbound):
        self.inbound = inbound
        self.grid = np.linspace(0, 1, 4097)
        yaw = self.heading(self.grid)
        self.xy = integrate_xy(self.grid, yaw, 1.0)
        self.length = abs(lateral / self.xy[1, -1])
        self.xy *= self.length
        self.duration = 2 * self.length / WALK_SPEED

    def heading(self, u):
        if self.inbound:
            return 0.75 * math.pi * smooth(u*u)
        return 2 * math.pi - math.pi / 3 * (1 - smooth(u))

    def offset(self, u):
        return np.array([np.interp(u, self.grid, axis) for axis in self.xy])


class EntranceRoute:
    def __init__(self, dock, interaction_only=False):
        self.dock = np.array(dock, dtype=float)
        self.inbound = TurningArc(dock[1], True)
        self.turn = RetreatTurn(self.inbound.heading(1), 5 * math.pi / 3)
        self.return_start = self.dock[:2] + self.turn.offset(1)
        self.outbound = TurningArc(self.return_start[1], False)
        self.return_duration = 2 * self.outbound.length / (self.turn.exit_speed + WALK_SPEED)
        self.start_x = dock[0] - self.inbound.xy[0, -1]
        self.entry = (self.start_x - ROBOT_START[0]) / WALK_SPEED
        self.stop = self.entry + self.inbound.duration
        self.wave = self.stop + 0.4
        self.depart = self.wave + 4
        self.turn_end = self.depart + self.turn.duration
        self.rejoin = self.turn_end + self.return_duration
        self.finish_brake = 4.0
        remaining = RING_APPROACH[0] - self.return_start[0] - self.outbound.xy[0, -1]
        self.arrival = self.rejoin + remaining / WALK_SPEED + self.finish_brake / 2
        self.end = self.depart if interaction_only else self.arrival + 4.0

    def _arc(self, arc, u, origin):
        xy = origin + arc.offset(u)
        # 绿色标记只在停靠点附近引导机身下降至击掌高度。
        weight = smooth(max(0, 1 - np.linalg.norm(xy - self.dock[:2]) / GUIDE_RADIUS))
        height = ROBOT_START[2] + weight * (self.dock[2] - ROBOT_START[2])
        return [*xy, height], arc.heading(u), "walk"

    def sample(self, time):
        if time < self.entry:
            return [ROBOT_START[0] + WALK_SPEED*time, *ROBOT_START[1:]], 0, "walk"
        if time < self.stop:
            t = (time - self.entry) / self.inbound.duration
            return self._arc(self.inbound, t*(2-t), [self.start_x, 0])
        if time < self.depart:
            return self.dock, self.inbound.heading(1), "idle" if time < self.wave else "wave"
        if time < self.turn_end:
            t = (time - self.depart) / self.turn.duration
            return self._arc(self.turn, t, self.dock[:2])
        if time < self.rejoin:
            t = (time - self.turn_end) / self.return_duration
            # 对三次平滑速度曲线积分，两端与相邻段的加速度匹配。
            ramp = t**3 - 0.5*t**4
            length = self.return_duration * (self.turn.exit_speed*t + (WALK_SPEED-self.turn.exit_speed)*ramp)
            return self._arc(self.outbound, length / self.outbound.length, self.return_start)
        if time < self.arrival:
            left = self.arrival - time
            distance = WALK_SPEED * (left - self.finish_brake/2)
            if left < self.finish_brake:
                u = left / self.finish_brake
                distance = WALK_SPEED * self.finish_brake * (u**3 - 0.5*u**4)
            return [RING_APPROACH[0] - distance, *RING_APPROACH[1:]], 2*math.pi, "walk"
        action = "celebrate" if self.arrival + 0.5 <= time < self.end else "idle"
        return RING_APPROACH, 2*math.pi, action
