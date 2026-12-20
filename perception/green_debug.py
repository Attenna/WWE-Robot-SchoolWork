"""绿牌调试面板。兼容无 HighGUI 的 opencv-python-headless。"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import copy

import mujoco
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image

from .green_signs import analyze_green_signs


GREEN = (45, 255, 126)
ORANGE = (255, 135, 64)
WHITE = (236, 245, 255)


def _label(img, x, y, text, color=WHITE, scale=0.49):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (w, h), _ = cv2.getTextSize(text, font, scale, 1)
    x = max(2, min(x, img.shape[1] - w - 5))
    y = max(h+4, min(y, img.shape[0] - 6))
    cv2.rectangle(img, (x-2, y-h-3), (x+w+3, y+4), (12, 23, 39), -1)
    cv2.putText(img, text, (x, y), font, scale, color, 1, cv2.LINE_AA)


def draw_boxes(rgb, boxes, color=GREEN):
    out = rgb.copy()
    for i, (x, y, x2, y2) in enumerate(boxes, 1):
        cv2.rectangle(out, (x, y), (x2-1, y2-1), color, 2)
        _label(out, x, y-5 if y > 24 else y2+18, f"#{i}", color)
    return out


def panels(rgb, result, title, *, owners=None, selected_fan_id=None, manifest=None, camera_name=None):
    """四个视图严格共用一个 RGB 帧和一次检测结果；可叠加牌主关联。"""
    h, w = rgb.shape[:2]
    rejected = rgb.copy()
    final = draw_boxes(rgb, result.boxes)
    if owners and manifest is not None and camera_name in manifest.cameras:
        camera = manifest.camera(camera_name)
        fans = {fan.id: fan for fan in manifest.fans}
        for owner in owners:
            fan = fans.get(owner.fan_id)
            if fan is None:
                continue
            x1, y1, x2, y2 = owner.bbox
            color = (40, 235, 255) if owner.fan_id == selected_fan_id else GREEN
            try:
                hu, hv, _ = camera.project((fan.sign[0], fan.sign[1] + 0.08, fan.sign[2] - 0.30),
                                           width=w, height=h)
                head = (int(round(hu)), int(round(hv)))
                cv2.line(final, ((x1+x2)//2, y2), head, color, 2, cv2.LINE_AA)
            except ValueError:
                pass
            cv2.rectangle(final, (x1, y1), (x2-1, y2-1), color, 3 if owner.fan_id == selected_fan_id else 2)
            _label(final, x1, max(18, y1-7), f"{owner.fan_id}" + ("  TARGET" if owner.fan_id == selected_fan_id else ""), color, 0.40)
    mask = cv2.cvtColor(result.mask, cv2.COLOR_GRAY2RGB)
    counts = Counter()
    for c in result.candidates:
        cv2.drawContours(rejected, [c.contour], -1, ORANGE if c.reason else GREEN, 1)
        if c.reason:
            counts[c.reason] += 1
            if c.area >= 10:
                _label(rejected, c.box[0], c.box[1]-5, c.reason, ORANGE, 0.42)
    details = []
    for i, c in enumerate(result.accepted, 1):
        x, y = c.center
        cv2.drawMarker(final, c.center, GREEN, cv2.MARKER_CROSS, 9, 1)
        details.append(f"#{i}  ({x},{y})   area {c.area:.0f} px   w/h {c.aspect:.2f}   score {c.score:.2f}")
    rejected_lines = [f"{name}   {n}" for name, n in counts.most_common()]
    footer = 14 + 22 * max(1, len(details), (len(rejected_lines)+2)//3)
    full = np.full((2*h + 76 + footer, 2*w, 3), (12, 23, 39), np.uint8)
    for i, (im, text) in enumerate(((rgb, "01   RGB    " + title),
                                    (mask, "02   HSV    H 42-89    S >= 80    V >= 55"),
                                    (rejected, f"03   CONTOURS   {len(result.candidates)}    /    rejected in orange"),
                                    (final, f"04   GREEN SIGNS    {len(details)}"))):
        x, y = i % 2 * w, i // 2 * (h+38)
        _label(full, x+12, y+25, text, WHITE, 0.58)
        full[y+38:y+38+h, x:x+w] = im
    for i, line in enumerate(rejected_lines):
        _label(full, 12 + i%3 * (w//3), 2*h+97+i//3*22, line, ORANGE)
    for i, line in enumerate(details):
        _label(full, w+12, 2*h+97+i*22, line, GREEN)
    return full, final, rejected


def save_debug(folder, rgb, result, title):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    full, final, contours = panels(rgb, result, title)
    for name, data in (("rgb", rgb), ("mask", result.mask), ("contours", contours),
                       ("final", final), ("debug", full)):
        Image.fromarray(data).save(folder / f"{name}.png")


class LiveSigns:
    """独立 Tk 窗口，不覆盖声音 HUD。关闭窗口后演示继续。"""
    def __init__(self):
        import tkinter as tk
        self.root = tk.Tk()
        self.root.title("HIGH FIVE 3.2.2  |  RGB green sign ownership")
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.label = tk.Label(self.root)
        self.label.pack()
        self.last = -1.0
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="green-camera")
        self.future = None
        self.renderer = None

    def _render(self, model, positions, camera, timestamp, manifest=None, selected_fan_id=None):
        # 同一工作线程创建、使用和释放 OpenGL 上下文。仿真线程只传递快照。
        if self.renderer is None:
            self.data = mujoco.MjData(model)
            self.renderer = mujoco.Renderer(model, height=540, width=960)
        self.data.qpos[:] = positions
        self.data.time = timestamp
        mujoco.mj_forward(model, self.data)
        self.renderer.update_scene(self.data, camera=camera)
        rgb = self.renderer.render()
        fixed = camera.type == mujoco.mjtCamera.mjCAMERA_FIXED
        name = model.camera(camera.fixedcamid).name if fixed else "viewer"
        result = analyze_green_signs(rgb)
        owners = None
        if manifest is not None and name in manifest.cameras:
            from .targeting import associate_green_signs
            owners = associate_green_signs(result.boxes, manifest, name, 960, 540)
        full, _, _ = panels(rgb, result, f"{name}    t={timestamp:.2f}s",
                            owners=owners, selected_fan_id=selected_fan_id,
                            manifest=manifest, camera_name=name)
        return Image.fromarray(full)

    def draw(self, sim, viewer, fixed_camera=None):
        from PIL import ImageTk
        if self.root is None:
            return
        self.root.update()
        if self.root is None:
            return
        if self.future is not None:
            if not self.future.done():
                return
            image = self.future.result()
            self.future = None
            image.thumbnail((self.root.winfo_screenwidth()-80, self.root.winfo_screenheight()-130))
            self.photo = ImageTk.PhotoImage(image, master=self.root)
            self.label.configure(image=self.photo)
        if time.monotonic() - self.last >= 0.1:
            self.last = time.monotonic()
            with viewer.lock():
                camera = copy.copy(viewer.cam)
                if fixed_camera is not None:
                    camera.type = mujoco.mjtCamera.mjCAMERA_FIXED
                    camera.fixedcamid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_CAMERA, fixed_camera)
            gate = sim.controller.route.gate if sim.controller.route else None
            selected_id = gate.fan.id if gate is not None else None
            self.future = self.executor.submit(self._render, sim.model, sim.data.qpos.copy(),
                                               camera, sim.data.time, getattr(sim, "manifest", None),
                                               selected_id)

    def _release(self):
        if self.renderer is not None:
            self.renderer.close()

    def close(self):
        if self.root is not None:
            self.root.destroy()
            self.root = None
            self.executor.submit(self._release)
            self.executor.shutdown()
