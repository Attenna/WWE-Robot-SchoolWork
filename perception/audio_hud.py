"""自动声音演示的只读面板，按状态变化更新图像。"""
import os
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .audio_logger import LABELS


MOTION = {"idle": "站立", "walk": "行走", "wave": "挥手", "celebrate": "庆祝",
          "bow": "鞠躬", "stop": "停止"}


class AudioHUD:
    def __init__(self, show):
        self.show = show
        self._signature = None
        font = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/msyh.ttc"
        self.font = ImageFont.truetype(str(font), 16)

    def lines(self, action, route_active):
        show = self.show
        bridge = show.bridge
        lines = [f"角色 {show.role.upper()}     声音互动 {show.used}/{show.limit}",
                 f"仿真时间 {show.elapsed:.1f} 秒     声音模块{'在线' if bridge.is_alive else '离线'}"]
        if show.next_index < len(show.plans):
            cue = show.plans[show.next_index]
            remaining = max(0, cue.seconds - show.elapsed)
            lines += [f"下一条：{cue.filename}    距触发 {remaining:.1f} 秒"]
        for index, cue in enumerate(show.plans, 1):
            lines.append(f"第 {index} 条   {cue.filename}    计划 {cue.seconds:g} 秒")
            if cue.actual is None:
                lines.append("等待上一条结束" if cue.due else "等待触发")
                continue
            lines.append(f"实际 {cue.actual:.2f} 秒    {cue.playback}    {cue.recognition}")
            result = cue.result
            if result:
                lines.append(f"声音：{LABELS[result['sound_label']]}    情绪：{LABELS[result['emotion_label']]}    "
                             f"{'双头一致' if result['accepted'] else '双头分歧'}")
                lines.append(f"{LABELS[result['event']]}    {result['window']} 秒窗口    {result['duration_ms']:.1f} 毫秒")
            if cue.response:
                lines.append(cue.response)
        high_five = "已完成" if show.high_five_seen else ("待完成" if show.high_five_pending else "无已确认记录")
        lines.append(f"HIGH FIVE：{high_five}    路线：{show.route_phase}")
        lines.append(f"上层关节：{'预留给 HIGH FIVE' if show.high_five_pending else '按路线阶段分配'}")
        upper = show.controller.upper_action if show.controller else None
        lines.append(f"上层动作：{upper.value.upper().replace('_', ' ') if upper else '无'}")
        lines.append(f"当前动作：{MOTION.get(action, action.upper().replace('_', ' '))}")
        queue = " → ".join(item["action"].upper().replace("_", " ") for item in show.queue)
        lines.append(f"等待 {len(show.queue)} 个动作：{queue or '空'}")
        if show.stopped or show.wait:
            lines.append("安全停止" if show.stopped else show.wait)
        logger = getattr(bridge, "logger", None)
        if logger:
            lines.append(f"日志：{'已启用' if logger.available else '不可用'}")
            for row in logger.history()[:4]:
                lines.append(f"{row['message_zh']}   {row.get('source_file', '')}")
        return lines

    def draw(self, viewer, mode, action, route_active):
        vp = viewer.viewport
        if vp.width < 1 or vp.height < 1:
            return
        lines = self.lines(action, route_active)
        signature = (vp.left, vp.bottom, vp.width, vp.height, lines)
        if signature == self._signature:
            return
        width, height = 420, 20 + 24 * len(lines)
        img = Image.new("RGB", (width, height), "#142331")
        draw = ImageDraw.Draw(img)
        for index, line in enumerate(lines):
            draw.text((10, 8 + index * 24), line, font=self.font,
                      fill="#a8dfcf" if index == 0 else "#f4f7fa")
        factor = min(1.25, vp.width * .38 / width, max(1, vp.height - 12) / height)
        w, h = max(1, int(width * factor)), max(1, int(height * factor))
        img = img.resize((w, h), Image.Resampling.LANCZOS)
        rect = mujoco.MjrRect(vp.left + vp.width - w - 4, vp.bottom + vp.height - h - 4, w, h)
        viewer.set_images((rect, np.asarray(img)))
        self._signature = signature

    def close(self, viewer):
        try:
            viewer.clear_images()
        except RuntimeError:
            # 原生窗口已经关闭时，底层已经释放 overlay。
            pass
