"""沿入场中心线直行，在互动点平滑停步和起步。"""
from dataclasses import dataclass
import random

import numpy as np

from .config import RING_APPROACH, ROBOT_START, WALK_SPEED


def smooth(u):
    return u**3 * (10 + u * (-15 + 6*u))


@dataclass(frozen=True)
class Obstacle:
    x0: float
    x1: float
    y0: float
    y1: float
    side: str  # "left" = +y， "right" = -y


def generate_obstacle(seed=None):
    rng = random.Random(seed)
    size = 0.3
    side = rng.choice(("left", "right"))
    x0 = rng.uniform(-12.0, -10.0 - size)
    if side == "left":
        y0, y1 = 1.0 - size, 1.0
    else:
        y0, y1 = -1.0, -1.0 + size
    return Obstacle(x0, x0 + size, y0, y1, side)


def bypass_offset(x, obstacle, margin=0.45, ramp=0.8):
    """根据 x 位置返回 y 偏移，平滑绕开障碍。"""
    if obstacle is None:
        return 0.0
    if x < obstacle.x0 - ramp or x > obstacle.x1 + ramp:
        return 0.0
    if x < obstacle.x0:
        w = smooth((x - (obstacle.x0 - ramp)) / ramp)
    elif x > obstacle.x1:
        w = smooth(((obstacle.x1 + ramp) - x) / ramp)
    else:
        w = 1.0
    if obstacle.side == "left":
        return -w * margin
    return w * margin


class EntranceRoute:
    def __init__(self, dock, interaction_only=False, obstacle=None):
        # 互动只指定纵向位置，横向和高度始终取入场中心线。
        self.dock = np.array([dock[0], *ROBOT_START[1:]])
        self.gate = None
        self.ramp = 3.0
        self.start_x = self.dock[0] - WALK_SPEED * self.ramp / 2
        self.entry = (self.start_x - ROBOT_START[0]) / WALK_SPEED
        self.stop = self.entry + self.ramp
        self.wave = self.stop + 0.15
        self.depart = self.wave + 1.25
        self.turn_end = self.depart  # 兼容阶段查询，直行没有转身段。
        self.rejoin = self.depart + self.ramp
        self.finish_brake = 4.0
        remaining = RING_APPROACH[0] - self.dock[0]
        self.arrival = self.depart + remaining / WALK_SPEED + (self.ramp + self.finish_brake) / 2
        self.end = self.depart if interaction_only else self.arrival + 4.0
        self.obstacle = obstacle if obstacle is not None else generate_obstacle()

    @staticmethod
    def _distance(seconds, duration):
        # 对平滑速度曲线积分，连接匀速段时加速度为零。
        if seconds >= duration:
            return WALK_SPEED * (seconds - duration / 2)
        u = seconds / duration
        return WALK_SPEED * duration * (u**3 - 0.5*u**4)

    def sample(self, time):
        if time < self.stop:
            x = self.dock[0] - self._distance(self.stop - time, self.ramp)
        elif time < self.depart:
            return self.dock, 0.0, "idle" if time < self.wave else "wave"
        elif time < self.rejoin:
            x = self.dock[0] + self._distance(time - self.depart, self.ramp)
        elif time + 1e-9 < self.arrival:
            x = RING_APPROACH[0] - self._distance(self.arrival - time, self.finish_brake)
        else:
            action = "celebrate" if self.arrival + 0.5 <= time < self.end else "idle"
            return RING_APPROACH, 0.0, action
        y = ROBOT_START[1]
        # 仅当障碍进入通行带才避让，通道边缘的随机障碍无需绕行。
        if self.obstacle.y0 < y + 0.45 and self.obstacle.y1 > y - 0.45:
            y += bypass_offset(x, self.obstacle)
        return [x, y, ROBOT_START[2]], 0.0, "walk"
