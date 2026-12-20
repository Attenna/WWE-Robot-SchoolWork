"""将 RGB 绿牌框关联到场景中的观众锚点；不读取绿牌颜色真值。"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .manifest import SceneManifest


@dataclass(frozen=True)
class GreenSignOwner:
    fan_id: str
    bbox: tuple[int, int, int, int]
    confidence: float
    center_error_px: float


def _projected_sign_box(fan, camera, width: int, height: int):
    """由标定相机投影牌面四角，得到该观众牌子的图像先验框。"""
    x, y, z = fan.sign
    corners = ((x - 0.22, y, z - 0.15), (x + 0.22, y, z - 0.15),
               (x + 0.22, y, z + 0.15), (x - 0.22, y, z + 0.15))
    points = []
    for point in corners:
        try:
            u, v, depth = camera.project(point, width=width, height=height)
        except ValueError:
            return None
        if depth <= 0:
            return None
        points.append((u, v))
    points = np.asarray(points, dtype=float)
    x1, y1 = points.min(axis=0)
    x2, y2 = points.max(axis=0)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return (float(x1), float(y1), float(x2), float(y2))


def _iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def associate_green_signs(
    boxes: list[tuple[int, int, int, int]] | tuple,
    manifest: SceneManifest,
    camera_name: str,
    width: int,
    height: int,
) -> list[GreenSignOwner]:
    """按检测框与标定投影框的位置/重叠做一对一关联。

    重要：不读取 FanAnchor.green、sign_raised 或 hand_reaching 来决定牌子颜色。
    场景锚点只提供已标定的空间-图像对应关系，牌子是否绿色完全由 RGB 检测器决定。
    """
    camera = manifest.camera(camera_name)
    projected = {}
    for fan in manifest.fans:
        # 只把位于观众头顶高度的牌面锚点用于身份关联；低位几何不是举起的应援牌。
        if fan.sign[2] < 1.50:
            continue
        box = _projected_sign_box(fan, camera, width, height)
        if box is not None:
            projected[fan.id] = box

    candidates = []
    for box in boxes:
        observed = tuple(float(v) for v in box)
        if len(observed) != 4 or observed[2] <= observed[0] or observed[3] <= observed[1]:
            continue
        ocx, ocy = (observed[0] + observed[2]) / 2, (observed[1] + observed[3]) / 2
        for fan_id, expected in projected.items():
            ecx, ecy = (expected[0] + expected[2]) / 2, (expected[1] + expected[3]) / 2
            diag = max(8.0, float(np.hypot(expected[2] - expected[0], expected[3] - expected[1])))
            error = float(np.hypot(ocx - ecx, ocy - ecy))
            overlap = _iou(observed, expected)
            # 相机/渲染边缘会造成少量框偏移；阈值按牌子投影尺寸自适应。
            if overlap < 0.015 and error > max(12.0, 0.70 * diag):
                continue
            score = 2.0 * overlap - error / diag
            candidates.append((score, error, tuple(int(v) for v in box), fan_id))

    # 全局贪心一对一匹配，避免相邻两个检测框认领同一名观众。
    candidates.sort(key=lambda item: (item[0], -item[1]), reverse=True)
    used_boxes, used_fans, result = set(), set(), []
    for score, error, box, fan_id in candidates:
        if box in used_boxes or fan_id in used_fans:
            continue
        used_boxes.add(box)
        used_fans.add(fan_id)
        confidence = float(np.clip(0.5 + 0.25 * score, 0.0, 1.0))
        result.append(GreenSignOwner(fan_id, box, confidence, error))
    return result


def choose_reachable_green_owner(owners, hands, manifest: SceneManifest):
    """只从绿牌视觉关联结果中，选择视觉检测到举手的观众。"""
    hand_by_id = {}
    for hand in hands:
        if hand.confidence >= 0.5 and hand.hand == "raised":
            hand_by_id[hand.fan_id] = hand
    fans = {fan.id: fan for fan in manifest.fans}
    eligible = []
    for owner in owners:
        fan = fans.get(owner.fan_id)
        hand = hand_by_id.get(owner.fan_id)
        if fan is None or hand is None:
            continue
        # 只用空间锚点表达举手位置，不用 green 真值判断颜色/所有权。
        if hand.world[2] < 1.15:
            continue
        eligible.append((float(fan.hand[0]), owner, fan))
    if not eligible:
        return None
    # 机器人沿 +X 行进，优先选择沿路线最先遇到的合格绿牌持有者。
    _, owner, fan = min(eligible, key=lambda item: item[0])
    return owner, fan
