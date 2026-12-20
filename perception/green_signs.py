"""只读相机 RGB 像素的绿牌检测。框为左闭右开像素坐标。"""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Candidate:
    contour: np.ndarray
    box: tuple[int, int, int, int]
    area: float
    aspect: float
    reason: str = ""
    score: float = 0.0

    @property
    def center(self):
        x, y, x2, y2 = self.box
        return (x + x2) // 2, (y + y2) // 2


@dataclass
class SignAnalysis:
    mask: np.ndarray
    candidates: list[Candidate]

    @property
    def accepted(self):
        return [c for c in self.candidates if not c.reason]

    @property
    def boxes(self):
        return [c.box for c in self.accepted]


def _check(c, hsv, mask):
    x, y, x2, y2 = c.box
    w, h = x2 - x, y2 - y
    height, width = mask.shape
    if min(w, h) < 4 or c.area < 10:
        return "small"
    if c.area > 0.18 * width * height:
        return "background"
    small = min(w, h) < 14
    clipped = x == 0 or x2 == width
    # 侧视时透视压缩牌宽。窄目标还必须具有稳定的平面颜色和下方头部。
    narrow = c.aspect < (0.78 if small else 0.89) and not clipped
    minimum = 0.70 if clipped else 0.40
    if not minimum <= c.aspect <= 2.45:
        return "aspect"
    if y == 0 or y2 == height:
        return "clipped"

    # 独立连通域，不做跨物体的闭运算；透视下使用轮廓与自身凸包的面积比。
    local = c.contour - (x, y)
    hull = cv2.convexHull(local.astype(np.int32))
    solidity = c.area / max(cv2.contourArea(hull), 1)
    if solidity < (0.70 if small else 0.88) or c.area < w * h * (0.34 if small else 0.40):
        return "irregular"
    if not small:
        perimeter = cv2.arcLength(hull, True)
        polygon = cv2.approxPolyDP(hull, perimeter * 0.035, True)
        if len(polygon) != 4:
            return "corners"
        edges = np.roll(polygon[:, 0].astype(float), -1, axis=0) - polygon[:, 0]
        lengths = np.linalg.norm(edges, axis=1)
        if min(lengths) < max(lengths) * 0.30:
            return "edges"
        unit = edges / lengths[:, None]
        if np.max(np.sum(unit * np.roll(unit, 2, axis=0), axis=1)) > -0.83:
            return "perspective"

    # 缩进凸包边缘，避开反光边框。检验内部连续性和明暗变化。
    inside = cv2.fillConvexPoly(np.zeros((h, w), np.uint8), hull, 1)
    inset = max(1, round(min(w, h) * 0.12))
    core = cv2.erode(inside, np.ones((3, 3), np.uint8), iterations=inset,
                     borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    color = mask[y:y2, x:x2][core] > 0
    if not color.size or color.mean() < 0.90:
        return "green ratio"
    if not mask[y+h//2, x+w//2]:
        return "split"
    # 侧视和小目标的形状线索较弱，要求中心色调与实测牌面相符。
    # 牌面主色 H 为 75~76，衣服主色为 78~80；只在低几何信息时使用。
    if (small or narrow) and np.median(hsv[y:y2, x:x2, 0][core]) > 77:
        return "hue"
    values = hsv[y:y2, x:x2, 2][core]
    spread = float(np.percentile(values, 90) - np.percentile(values, 10))
    if narrow:
        core_v = hsv[y+h//3:y2-h//3, x+w//3:x2-w//3, 2]
        if np.mean(np.abs(core_v.astype(float) - np.median(core_v)) <= 8) < 0.82:
            return "nonuniform"
    if spread > (60 if small else 42):
        return "shading"

    # 举牌下方应有观众头部肤色，衣服通常在头部下方。
    below = hsv[y + int(0.78*h):y2 + h, x + w//6:x2 - w//6]
    support = cv2.inRange(below, (0, 28, 55), (28, 205, 255))
    if small and h < 12:
        # 远景仅有几个像素时，要求牌下中央有头部，排除看台上方的衣服。
        column = hsv[y2:y2 + max(3, h//2), x + w//2:x + w//2 + 1]
        if cv2.countNonZero(cv2.inRange(column, (0, 28, 55), (28, 205, 255))) < 2:
            return "no head below"
    if cv2.countNonZero(support) < max(2, 0.025 * support.size):
        return "no head below"
    c.score = float(0.4 * solidity + 0.4 * color.mean() + 0.2 * (1 - spread / 100))
    return ""


def analyze_green_signs(rgb: np.ndarray) -> SignAnalysis:
    """不使用清单、站位、标注或分割真值。保留每条轮廓用于调试。"""
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("需要 uint8 RGB 图像")
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, (42, 80, 55), (89, 255, 255))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        c = Candidate(contour, (x, y, x + w, y + h), cv2.contourArea(contour), w / h)
        c.reason = _check(c, hsv, mask)
        candidates.append(c)
        if c.reason not in ("aspect", "irregular", "corners", "edges", "shading", "split") or min(w, h) < 10:
            continue
        # 远处衣服与牌子投影相连时，按该连通域的主亮度分离平整牌面。
        component = cv2.drawContours(np.zeros((h, w), np.uint8), [contour], -1, 255, -1,
                                     offset=(-x, -y))
        value = hsv[y:y+h, x:x+w, 2]
        valid = (component > 0) & (mask[y:y+h, x:x+w] > 0)
        counts = np.bincount(value[valid], minlength=256)
        peak = np.argmax(np.convolve(counts, np.ones(9), mode="same"))
        flat = valid & (np.abs(value.astype(int) - peak) <= 10)
        if flat.sum() < 0.4 * c.area:
            continue
        parts, _ = cv2.findContours(flat.astype(np.uint8), cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE, offset=(x, y))
        if not parts:
            continue
        # 两块相邻的牌也可能在低分辨率下相连，子区域分别复核。
        for part in parts:
            area = cv2.contourArea(part)
            if not 0.18 * c.area < area < 0.99 * c.area:
                continue
            u, v, pw, ph = cv2.boundingRect(part)
            split = Candidate(part, (u, v, u+pw, v+ph), area, pw / ph)
            split.reason = _check(split, hsv, mask)
            candidates.append(split)
    return SignAnalysis(mask, sorted(candidates, key=lambda c: c.box))
