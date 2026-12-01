"""运行 G1 入场互动演示。

示例：
  python run_demo.py
  python run_demo.py --action wave
  python run_demo.py --headless --seconds 3 --screenshot output/wave.png
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import mujoco
import mujoco.viewer
from PIL import Image

from g1_arena import Action, ArenaSimulation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="宇树 G1 WWE 风格入场互动仿真")
    parser.add_argument("--action", choices=["full", "entrance", "walk", "wave", "celebrate", "bow", "idle", "interaction"], default="full")
    parser.add_argument(
        "--perception",
        choices=["none", "ground_truth", "color"],
        default=None,
        help="感知适配器；ground_truth 用仿真 FK，color 用合成图像颜色/轮廓基线",
    )
    parser.add_argument("--headless", action="store_true", help="不打开窗口，仅运行仿真")
    parser.add_argument("--seconds", type=float, default=None, help="无界面模式的仿真时长")
    parser.add_argument("--screenshot", type=Path, help="结束时保存相机图像")
    parser.add_argument("--camera", choices=["overview", "entrance", "ringside", "interaction_neg"], default="overview")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    return parser.parse_args()


def interaction_target() -> list[float]:
    """从清单取中间一名观众，走到护栏前的互动带。"""
    from perception import load_manifest

    manifest = load_manifest()
    return list(manifest.zone.dock)


def make_perception(args: argparse.Namespace):
    source = args.perception or ("ground_truth" if args.action in ("full", "interaction") else "none")
    if source == "none":
        return None
    from perception import create_perception

    try:
        return create_perception(
            source,
            camera="interaction_neg",
            width=1280,
            height=720,
        )
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc


def poll_perception(sim: ArenaSimulation, perception) -> None:
    if perception is None:
        return
    route = sim.controller.route
    if route and not (route.wave - 0.15 <= sim.controller.route_time < route.depart):
        return
    if route and round(sim.controller.route_time / sim.timestep) % 4:
        return
    for event in perception.poll(sim):
        print(json.dumps(event.to_dict(), ensure_ascii=False))
        sim.submit_event(event)


def start_action(sim: ArenaSimulation, action: str) -> None:
    if action in ("interaction", "full"):
        from g1_arena.route import EntranceRoute
        if not sim.safety_latched:
            sim.controller.start_route(EntranceRoute(interaction_target(), action == "interaction"))
    elif action == "entrance":
        sim.execute(Action.WALK)
    elif action == "walk":
        sim.execute(Action.WALK)
    elif action != "idle":
        sim.execute(action)


def run_headless(sim: ArenaSimulation, args: argparse.Namespace) -> None:
    perception = make_perception(args)
    start_action(sim, args.action)
    seconds = args.seconds
    if seconds is None:
        seconds = sim.controller.route.end if sim.controller.route else 8.0
    for _ in range(math.ceil(seconds / sim.timestep)):
        sim.step()
        poll_perception(sim, perception)
    print(json.dumps(sim.get_state(), ensure_ascii=False, indent=2))
    if args.screenshot:
        args.screenshot.parent.mkdir(parents=True, exist_ok=True)
        image = sim.render(args.camera, args.width, args.height)
        Image.fromarray(image).save(args.screenshot)
        print(f"图像已保存：{args.screenshot.resolve()}")


def run_viewer(sim: ArenaSimulation, args: argparse.Namespace) -> None:
    perception = make_perception(args)
    start_action(sim, args.action)
    mode = args.action
    demo_stage = 0
    previous_action = sim.action

    def on_key(key: int) -> None:
        nonlocal demo_stage, mode
        if key in (ord(" "),):
            sim.execute(Action.STOP)
        elif key in (ord("W"), ord("w")):
            sim.execute(Action.WAVE)
        elif key in (ord("C"), ord("c")):
            sim.execute(Action.CELEBRATE)
        elif key in (ord("B"), ord("b")):
            sim.execute(Action.BOW)
        elif key in (ord("R"), ord("r")):
            sim.reset()
            if perception is not None:
                perception.reset()
            if mode in ("interaction", "full"):
                start_action(sim, mode)
        elif key == 257:  # Enter
            sim.reset()
            if perception is not None:
                perception.reset()
            mode = args.action if args.action in ("entrance", "interaction") else "full"
            start_action(sim, mode)
            demo_stage = 0

    print("按键：Enter=完整入场，W=挥手，C=庆祝，B=鞠躬，空格=停止，R=复位；关闭窗口退出。")
    with mujoco.viewer.launch_passive(sim.model, sim.data, key_callback=on_key) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        viewer.cam.fixedcamid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_CAMERA, args.camera)
        while viewer.is_running():
            frame_start = time.perf_counter()
            sim.step()
            poll_perception(sim, perception)
            if mode == "entrance":
                if previous_action != Action.IDLE and sim.action == Action.IDLE:
                    demo_stage += 1
                    if demo_stage == 1:
                        sim.execute(Action.WAVE, duration=4.0)
                    elif demo_stage == 2:
                        sim.execute(Action.CELEBRATE, duration=3.0)
                previous_action = sim.action
            viewer.sync()
            if args.seconds is not None and sim.data.time + 1e-9 >= args.seconds:
                break
            remaining = sim.timestep - (time.perf_counter() - frame_start)
            if remaining > 0:
                time.sleep(remaining)


def main() -> None:
    args = parse_args()
    with ArenaSimulation() as sim:
        if args.headless or args.screenshot:
            run_headless(sim, args)
        else:
            run_viewer(sim, args)


if __name__ == "__main__":
    main()
