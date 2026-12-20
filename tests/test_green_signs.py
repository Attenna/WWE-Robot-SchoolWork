"""直接使用 MuJoCo 相机的绿牌回归验证。"""
import mujoco
import numpy as np
import pytest

pytest.importorskip("cv2")

from g1_arena import ArenaSimulation
from perception import create_detector, load_manifest
from perception.green_debug import panels
from perception.green_signs import analyze_green_signs
from scripts.eval_green_signs import score
from scripts.generate_scene import generate_run


@pytest.mark.parametrize("seed,view", [(7, "near"), (7, "overview"), (15, "far"), (7, "interaction_neg"), (15, "entrance")])
def test_green_signs_from_pixels(seed, view):
    path = generate_run(seed)
    scene = load_manifest(path.with_name("scene_manifest.json"))
    raw = create_detector("color", manifest=scene, width=960, height=540)
    with ArenaSimulation(path) as sim, mujoco.Renderer(sim.model, height=540, width=960) as renderer:
        camera = view
        if view in ("near", "far"):
            camera = mujoco.MjvCamera()
            mujoco.mjv_defaultCamera(camera)
            camera.lookat[:] = [scene.zone.dock[0]-0.24, 0.85, 1.25]
            camera.azimuth, camera.elevation = 78, -12
            camera.distance = 2.35 if view == "near" else 8
        renderer.update_scene(sim.data, camera=camera)
        frame = renderer.render().copy()
        original = frame.copy()
        result = analyze_green_signs(frame)
        assert list(raw.process(frame, 0).green_signs) == result.boxes
        assert all(0 < c.score <= 1 for c in result.accepted)
        debug, final, rejected = panels(frame, result, view)
        assert debug.shape[0] > frame.shape[0] * 2
        assert final.shape == rejected.shape == frame.shape
        np.testing.assert_array_equal(frame, original)
        renderer.enable_segmentation_rendering()
        seg = renderer.render()
        ids = np.where(seg[:, :, 1] == mujoco.mjtObj.mjOBJ_GEOM, seg[:, :, 0], -1)
        metrics = score(sim.model, ids, result.boxes)
        assert metrics["tp"] >= 2
        assert metrics["fn"] == metrics["fp"] == 0
        if view == "near":
            assert metrics["interference"]
            assert any(c.area > 5000 and c.reason for c in result.candidates)


def test_green_shirts_and_red_signs_without_green_signs():
    # 只在测试的内存模型中将举牌改为红色，保留所有绿色衣服和背景。
    with ArenaSimulation(generate_run(7)) as sim:
        for i in range(sim.model.ngeom):
            if sim.model.geom(i).name.endswith("_sign"):
                sim.model.geom_rgba[i] = [0.90, 0.15, 0.20, 1]
        frame = sim.render("interaction_neg", 960, 540)
        result = analyze_green_signs(frame)
        assert np.count_nonzero(result.mask) > 1000
        assert not result.boxes
