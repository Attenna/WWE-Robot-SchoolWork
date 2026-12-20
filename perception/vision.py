"""视觉事件适配器：把检测器的 3D 手部观测接到击掌状态机。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from g1_arena import ArenaSimulation
from g1_arena.events import SimulationEvent

from .high_five import HighFiveConfig, HighFiveStateMachine
from .manifest import SceneManifest, load_manifest
from .robot import hand_positions


@dataclass(frozen=True)
class HandDetection:
    """检测器输出的观众手部观测；world 为世界坐标（米）。

    检测器负责把 2D 框/关键点通过相机标定或深度转成 world。
    ``fan_id`` 来自跟踪/分类；未知 ID 会被 VisionPerception 跳过。
    """

    fan_id: str
    world: tuple[float, float, float]
    confidence: float
    hand: str = "raised"
    bbox: tuple[int, int, int, int] | None = None
    track_id: int | None = None
    camera: str = ""


@dataclass(frozen=True)
class SignDetection:
    """检测器输出的应援牌观测。

    这是原始检测，不包含“是否举起”的语义；语义由 CCC 的决策层判断。
    """

    fan_id: str
    world: tuple[float, float, float]
    bbox: tuple[int, int, int, int] | None
    confidence: float
    camera: str = ""


class HandDetector(Protocol):
    """视觉模型/传统检测器需要实现的接口。"""

    def detect(self, frame: np.ndarray, timestamp: float) -> list[HandDetection]:
        ...


class VisionPerception:
    """把检测器结果送入 HighFiveStateMachine；机器人掌心由仿真 FK 提供。

    真机部署时把 ``robot_palms`` 换成机器人本体/手部检测的结果即可；
    事件格式与 GroundTruthPerception 完全一致，决策层不需要区分来源。
    """

    def __init__(
        self,
        detector: HandDetector,
        manifest: SceneManifest | None = None,
        config: HighFiveConfig | None = None,
        camera: str = "interaction_neg",
        width: int = 1280,
        height: int = 720,
    ) -> None:
        if width <= 0 or height <= 0:
            raise ValueError("width/height 必须大于 0")
        self.detector = detector
        self.green_signs = []
        self.green_sign_owners = []
        self.selected_target = None
        self.manifest = manifest or load_manifest()
        self.manifest.camera(camera)
        self.config = config or HighFiveConfig(source="vision", mode="vision")
        self.state = HighFiveStateMachine(self.config)
        self.camera = camera
        self.width = width
        self.height = height
        self._last_time = 0.0

    def reset(self) -> None:
        self.green_signs = []
        self.green_sign_owners = []
        self.selected_target = None
        self.state.reset()
        self._last_time = 0.0

    def select_green_target(self, sim: ArenaSimulation):
        """从当前 RGB 帧选择绿牌持有者；无合格视觉目标时返回 None。"""
        if not hasattr(self.detector, "detect_green_signs"):
            return None
        from .targeting import associate_green_signs, choose_reachable_green_owner

        frame = sim.render(self.camera, self.width, self.height)
        self.green_signs = self.detector.detect_green_signs(frame)
        self.green_sign_owners = associate_green_signs(
            self.green_signs, self.manifest, self.camera, self.width, self.height
        )
        hands = self.detector.detect(frame, float(sim.data.time))
        selected = choose_reachable_green_owner(self.green_sign_owners, hands, self.manifest)
        if selected is None:
            self.selected_target = None
            print(
                f"[绿牌目标] 检测到 {len(self.green_signs)} 个绿牌，"
                f"成功关联 {len(self.green_sign_owners)} 名观众；没有同时满足举手条件的目标，放弃击掌。"
            )
            return None
        owner, fan = selected
        self.selected_target = {
            "fan_id": fan.id,
            "sign_bbox": list(owner.bbox),
            "confidence": owner.confidence,
        }
        print(
            f"[绿牌目标] 绿牌 {owner.bbox} -> {fan.id}；"
            f"关联误差={owner.center_error_px:.1f}px；选择该观众作为 HIGH FIVE 目标。"
        )
        return fan

    def poll(self, sim: ArenaSimulation) -> list[SimulationEvent]:
        timestamp = float(sim.data.time)
        if timestamp < self._last_time:
            self.reset()
        self._last_time = timestamp
        frame = sim.render(self.camera, self.width, self.height)
        if hasattr(self.detector, "detect_green_signs"):
            self.green_signs = self.detector.detect_green_signs(frame)
        palms = hand_positions(sim.model, sim.data)
        # 仿真中的颜色候选仍须通过实际几何接触，离线 process 保持原接口。
        route = sim.controller.route
        if route is not None and route.gate is None:
            return []
        if route and route.gate:
            import mujoco
            gate = route.gate
            gap = mujoco.mj_geomDistance(sim.model, sim.data, gate.palm, gate.hand, 1.0, None)
            if not gate.committed or not 0 <= gap <= 1e-5:
                return []
        events = self.process(frame, timestamp, palms)
        if route and route.gate:
            events = [event for event in events if event.metadata["fan_id"] == gate.fan.id
                      and event.metadata["robot_hand"] == "left"]
            for event in events:
                event.metadata["surface_gap_m"] = float(gap)
        return events

    def process(
        self,
        frame: np.ndarray,
        timestamp: float,
        robot_palms: dict[str, np.ndarray],
    ) -> list[SimulationEvent]:
        timestamp = float(timestamp)
        if timestamp < self._last_time:
            self.reset()
        self._last_time = timestamp
        if not robot_palms:
            raise ValueError("robot_palms 不能为空")

        detections = self.detector.detect(frame, timestamp)
        green_owner_by_id = {}
        if hasattr(self.detector, "detect_green_signs"):
            from .targeting import associate_green_signs
            self.green_signs = self.detector.detect_green_signs(frame)
            self.green_sign_owners = associate_green_signs(
                self.green_signs, self.manifest, self.camera, self.width, self.height
            )
            green_owner_by_id = {owner.fan_id: owner for owner in self.green_sign_owners}
        events: list[SimulationEvent] = []
        for detection in detections:
            # 颜色视觉模式必须先有绿牌框，再关联到同一观众；不允许只因有人举手就击掌。
            if hasattr(self.detector, "detect_green_signs") and detection.fan_id not in green_owner_by_id:
                continue
            if detection.hand != "raised":
                continue
            if detection.confidence < self.config.min_confidence:
                continue
            try:
                fan = self.manifest.fan(detection.fan_id)
            except KeyError:
                continue

            world = np.asarray(detection.world, dtype=float)
            robot_hand, palm = min(
                robot_palms.items(),
                key=lambda item: float(np.linalg.norm(np.asarray(item[1]) - world)),
            )
            distance = float(np.linalg.norm(np.asarray(palm) - world))
            event = self.state.update(
                timestamp=timestamp,
                fan_id=detection.fan_id,
                distance=distance,
                position=detection.world,
                hand=detection.hand,
                robot_hand=robot_hand,
                confidence=detection.confidence,
            )
            if event is None:
                continue

            owner = green_owner_by_id.get(detection.fan_id)
            event.metadata.update(
                {
                    "target_fan_id": detection.fan_id,
                    "target_sign_bbox": list(owner.bbox) if owner is not None else None,
                    "target_sign_owner": detection.fan_id if owner is not None else None,
                    "perception_source": "color" if owner is not None else "vision",
                    "bbox": list(detection.bbox) if detection.bbox is not None else None,
                    "track_id": detection.track_id,
                    "camera": detection.camera or self.camera,
                    "fan_hand": [float(value) for value in fan.hand],
                    "robot_palm": [float(value) for value in palm],
                }
            )
            events.append(event)
        return events
