"""由实际路线、场景几何和双臂限位内的 FK 样本绘制等比例俯视图。"""
import argparse
from pathlib import Path
import sys

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from g1_arena import ArenaSimulation
from g1_arena.config import ROBOT_START, RING_APPROACH
from perception import load_manifest
from perception.robot import hand_positions
from run_demo import start_action


def reach(sim, side, height):
    """固定基座与腰部，在击掌高度上下 8 厘米采样，剔除模型自碰。"""
    m = sim.model
    probe = mujoco.MjData(m)
    probe.qpos[:] = sim.data.qpos
    first = m.joint(side + "_shoulder_pitch_joint").id
    arm = m.jnt_qposadr[first:first + 7]
    rng = np.random.default_rng(31)
    for q in rng.uniform(*m.jnt_range[first:first + 7].T, (18000, 7)):
        probe.qpos[arm] = q
        mujoco.mj_kinematics(m, probe)
        p = hand_positions(m, probe)[side]
        if abs(p[2] - height) <= 0.08:
            mujoco.mj_forward(m, probe)
            if not any(all(m.geom_bodyid[c.geom]) for c in probe.contact):
                yield p


def main():
    from scripts.generate_scene import generate_run

    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int)
    path = generate_run(parser.parse_args().seed)
    scene = load_manifest(path.with_name("scene_manifest.json"))
    with ArenaSimulation(path) as sim:
        sim.manifest = scene
        sim.layout_seed = int(path.parent.name)
        start_action(sim, "full")
        route = sim.controller.route
        m, d = sim.model, sim.data
        platform = m.geom("interaction_platform")
        rail = m.geom("barricade_int_neg_top")
        aisle = m.geom("entrance_aisle")
        track = []
        for _ in range(round(route.end / sim.timestep)):
            sim.step()
            track.append(d.qpos[:2].copy())
        sim.reset()
        start_action(sim, "full")
        sim.step(round((route.wave + 0.65) / sim.timestep))
        palms = hand_positions(m, d)
        fan = min(scene.fans, key=lambda f: np.linalg.norm(palms["left"] - f.hand))
        im = Image.new("RGB", (1600, 1060), "#f5f7fa")
        pen = ImageDraw.Draw(im)
        ink, teal, amber, red = "#152c43", "#00857a", "#ea962c", "#ca4960"
        font = "msyh.ttc" if sys.platform == "win32" else "DejaVuSans.ttf"

        def label(x, y, msg, size=22, color=ink, anchor="lm"):
            pen.text((x, y), msg, fill=color, font=ImageFont.truetype(font, size), anchor=anchor)

        def xy(p):
            return (800 + scale * (p[0] - origin), middle - scale * p[1])

        def box(g, fill):
            a, b = g.pos[:2], g.size[:2]
            pen.rectangle([xy(a + [-b[0], b[1]]), xy(a + [b[0], -b[1]])], fill)

        label(60, 52, "HIGH FIVE   /   3.2     +     沿中心线直行击掌", 34)
        label(1540, 52, f"seed {sim.layout_seed}     /     俯视图     /     m", 20, teal, "rm")
        origin, middle, scale = aisle.pos[0], 178, 65
        box(aisle, "#dce5ed")
        box(platform, teal)
        box(rail, amber)
        obstacle = route.obstacle
        pen.rectangle([xy((obstacle.x0, obstacle.y1)), xy((obstacle.x1, obstacle.y0))], red)
        pen.line([xy(p) for p in track], ink, 4)
        for p, title in [(ROBOT_START, "起点"), (route.dock, "击掌"), (RING_APPROACH, "终点")]:
            x, y = xy(p)
            pen.ellipse((x-7, y-7, x+7, y+7), red)
            label(x, 274, f"{title}  {p[0]:.3f}", 18, ink, "mm")
        label(60, 325, "互动区放大图    /    左侧 +Y", 24)
        label(1540, 325, "等比例    /    沿 +X 前进    /    偏航 0°", 21, ink, "rm")
        origin, middle, scale = platform.pos[0], 664, 270
        pen.rectangle((60, middle-scale*aisle.size[1], 1540, middle+scale*aisle.size[1]), "white")
        box(platform, "#b2ded6")
        box(rail, amber)
        for person in scene.fans:
            x, y = xy(m.geom(person.id + "_body").pos)
            radius = m.geom(person.id + "_body").size[0] * scale
            pen.ellipse((x-radius, y-radius, x+radius, y+radius), teal)
            sign = m.geom(person.sign_geom)
            if sign.rgba[1] > 0.7 and sign.rgba[0] < 0.3:
                box(sign, "#a4ff58")
            label(x, y, person.id.split("_")[-1], 21, "white", "mm")
            if person.hand_reaching:
                pen.line([(x-36, y), xy(person.hand)], ink, 12)
                box(m.geom(person.hand_geom), red)
        for side, color in [("left", "#008c95"), ("right", "#7856cb")]:
            for p in reach(sim, side, fan.hand[2]):
                x, y = xy(p)
                pen.ellipse((x-2, y-2, x+2, y+2), color)
        pen.line((60, middle, 1540, middle), ink, 3)
        pen.polygon([(1540, middle), (1517, middle-10), (1517, middle+10)], ink)
        label(88, middle+24, "y = 0    /    原入场中心线", 20)
        x, y = xy(route.dock)
        pen.rounded_rectangle((x-24, y-35, x+24, y+35), 12, ink)
        for side in palms:
            points = [xy(d.body(side + "_" + joint + "_link").xpos)
                      for joint in ("shoulder_pitch", "elbow", "wrist_yaw")]
            pen.line(points + [xy(palms[side])], ink, 12)
        box(m.geom(fan.hand_geom), red)
        x, y = xy(fan.hand)
        pen.ellipse((x-18, y-18, x+18, y+18), outline=red, width=4)
        label(85, 390, "平台", 19)
        label(85, 485, "护栏", 19)
        top = middle - scale * (rail.pos[1] - rail.size[1])
        pen.line((1400, top, 1400, middle), ink, 2)
        for y in (top, middle):
            pen.line((1390, y, 1410, y), ink, 3)
        label(1380, (top+middle)/2, f"{rail.pos[1]-rail.size[1]:.2f} m 至护栏", 20, ink, "rm")
        label(90, 816, "左掌   /   FK 采样", 21, "#008c95")
        label(90, 856, "右掌   /   FK 采样", 21, "#7856cb")
        label(90, 896, "观众手掌   /   圆圈标记接触处", 21, red)
        pen.line((1200, 900, 1200+scale, 900), ink, 5)
        label(1335, 875, "1 m", 20, ink, "mm")
        label(60, 1006, f"掌心高度 z = {fan.hand[2]:.2f} +/- 0.08 m   |   点云表示关节限位内的采样结果，已剔除模型自碰。实际击掌轨迹另做逐帧碰撞检查。", 22)
        out = path.with_name("walk_route_topdown.png")
        out.parent.mkdir(exist_ok=True)
        im.save(out)


if __name__ == "__main__":
    main()
