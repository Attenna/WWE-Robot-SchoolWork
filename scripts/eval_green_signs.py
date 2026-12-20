"""真实 MuJoCo RGB 绿牌评估。检测结束后用同帧可见几何体做一对一核验。"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from g1_arena import ArenaSimulation
from perception import create_perception, load_manifest
from perception.green_debug import save_debug
from run_demo import start_action
from scripts.generate_scene import generate_run

OUT = ROOT / "output" / "hf321"


def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - w*h
    return w*h / union


def score(model, ids, boxes):
    # 从可见分割像素取框。完全离开视野的牌另外计数，边缘残缺的牌仍参与考核。
    green, red, clothes = [], [], []
    for i in range(model.ngeom):
        geom = model.geom(i)
        if not geom.name.startswith("fan_"):
            continue
        r, g, b = geom.rgba[:3]
        if geom.name.endswith("_sign"):
            if g > max(r, b):
                green.append(i)
            elif r > 2 * max(g, b):
                red.append(i)
        elif geom.name.endswith(("_body", "_arm", "_legs")) and g > max(r, b):
            clothes.append(i)

    def bounds(i):
        y, x = np.where(ids == i)
        if len(x):
            return list(map(int, (x.min(), y.min(), x.max()+1, y.max()+1)))

    truth = [b for i in green if (b := bounds(i))]
    matches = sorted(((iou(a, b), i, j) for i, a in enumerate(truth)
                      for j, b in enumerate(boxes)), reverse=True)
    used, found = set(), set()
    for overlap, i, j in matches:
        if overlap >= 0.5 and i not in found and j not in used:
            found.add(i)
            used.add(j)
    counts = Counter()
    for j, (x, y, x2, y2) in enumerate(boxes):
        if j in used:
            continue
        region = ids[y:y2, x:x2]
        for name, group in (("clothes_fp", clothes), ("red_fp", red)):
            if np.isin(region, group).mean() >= 0.2:
                counts[name] += 1
    visible = set(np.unique(ids))
    return dict(generated=len(green), invisible=len(green)-len(truth), visible=len(truth),
                detected=len(boxes), tp=len(used), fn=len(truth)-len(found), fp=len(boxes)-len(used),
                clothes_fp=counts["clothes_fp"], red_fp=counts["red_fp"],
                interference=bool(visible.intersection(red) and visible.intersection(clothes)),
                multi=len(truth) >= 2, truth=truth, boxes=boxes)


def evaluate(seed, width=960, height=540):
    path = generate_run(seed)
    scene = load_manifest(path.with_name("scene_manifest.json"))
    source = create_perception("color", manifest=scene, width=width, height=height)
    results = []
    with ArenaSimulation(path) as sim, mujoco.Renderer(sim.model, height=height, width=width) as ren:
        sim.manifest = scene
        sim.layout_seed = seed
        sim.interaction_source = source
        start_action(sim, "full")
        r = sim.controller.route
        # 固定相机不随 G1 移动；另设测试视角，改变光心到平台的实际距离。
        for phase, t, distance in (("far", r.entry-5, 8), ("mid", r.entry-1, 4.5),
                                   ("near", r.wave+0.65, 2.35)):
            sim.step(round((t-sim.data.time) / sim.timestep))
            cam = mujoco.MjvCamera()
            mujoco.mjv_defaultCamera(cam)
            cam.lookat[:] = [r.dock[0]-0.24, 0.85, 1.25]
            cam.distance, cam.azimuth, cam.elevation = distance, 78, -12
            for name, camera in (("range", cam), ("interaction_neg", "interaction_neg"),
                                 ("overview", "overview")):
                ren.update_scene(sim.data, camera=camera)
                rgb = ren.render().copy()
                analysis = source.detector.analyze_green_signs(rgb)
                boxes = analysis.boxes
                ren.enable_segmentation_rendering()
                seg = ren.render()
                ren.disable_segmentation_rendering()
                ids = np.where(seg[:, :, 1] == mujoco.mjtObj.mjOBJ_GEOM, seg[:, :, 0], -1)
                row = score(sim.model, ids, boxes)
                row.update(seed=seed, phase=phase, camera=name, timestamp=sim.data.time,
                           camera_distance=distance if name == "range" else None,
                           robot_x=float(sim.data.qpos[0]))
                results.append(row)
                folder = OUT / str(seed) / name / phase
                if seed == 7 or row["fn"] or row["fp"]:
                    save_debug(folder, rgb, analysis, f"{name} / {phase}    seed {seed}")
    return results


def summary(rows):
    total = {k: sum(r[k] for r in rows) for k in
             ("generated", "invisible", "visible", "detected", "tp", "fn", "fp",
              "clothes_fp", "red_fp", "interference", "multi")}
    total["multi_complete"] = sum(r["multi"] and not r["fn"] and not r["fp"] for r in rows)
    total["recall"] = total["tp"] / total["visible"] if total["visible"] else None
    total["precision"] = total["tp"] / total["detected"] if total["detected"] else None
    return total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 42, 1, 3, 5, 6, 8, 12, 15, 19])
    args = parser.parse_args()
    rows = []
    OUT.mkdir(exist_ok=True, parents=True)
    for seed in args.seeds:
        rows.extend(evaluate(seed))
        print(seed, summary(rows[-9:]), flush=True)
        report = {"total": summary(rows), "frames": rows}
        for key in ("camera", "seed", "phase"):
            report[key] = {value: summary([r for r in rows if r[key] == value])
                           for value in sorted({r[key] for r in rows})}
        (OUT / "green.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(summary(rows))


if __name__ == "__main__":
    main()
