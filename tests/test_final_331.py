"""3.3.1 acceptance regression; place in tests/. No production edits.
Audio integration injects classified actions, not real PANNs inference.
"""
import math
import sys
from types import SimpleNamespace
from dataclasses import replace

import numpy as np
import pytest

from g1_arena import Action, ArenaSimulation
from g1_arena.config import ROBOT_START, RING_APPROACH, WALK_SPEED, WALK_STEP_FREQUENCY
from g1_arena.director import Director, shot
from perception import create_perception, load_manifest
from perception.audio_bridge import AudioBridge
from run_demo import DemoAudio, RESPONSES, parse_args, start_action, poll_perception
from scripts import generate_scene as scene

SEEDS = [1, 3, 7, 12, 19, 42, 201, 2249694722009164393, 7013899686489837367]

@pytest.mark.parametrize('batch', range(10))
def test_layout_guarantee(batch):
    for seed in range(batch * 1000, (batch + 1) * 1000):
        layout = scene.random_layout(seed)
        assert layout == scene.random_layout(seed)
        assert any(c == 3 and all(v) for c, v in zip(layout.colors, layout.variants)), seed
        assert 1 <= layout.colors.count(3) <= 3
        span = RING_APPROACH[0] - ROBOT_START[0]
        assert layout.center - 2.25 >= ROBOT_START[0] + .2 * span - .0005
        assert layout.center + 2.25 <= ROBOT_START[0] + .8 * span + .0005

@pytest.mark.parametrize('role,positive,negative', [
    ('face', Action.HEARTFELT_SALUTE, Action.DISAPPOINTED),
    ('heel', Action.DISMISSIVE, Action.BOO_TAUNT)])
def test_audio_mapping(role, positive, negative):
    assert RESPONSES[role]['crowd_positive'] == positive
    assert RESPONSES[role]['crowd_negative'] == negative

@pytest.mark.parametrize('view', ['source','free','rear','front','director','fixed'])
def test_view_cli(monkeypatch, view):
    monkeypatch.setattr(sys, 'argv', ['run_demo.py','--view',view,'--perception','color'])
    args = parse_args()
    assert args.view == view and args.perception == 'color'

@pytest.mark.parametrize('time,active,arrived,expected', [
    (0,False,False,'rear'), (2,False,False,'front'),
    (2,True,False,'highfive'), (40,False,True,'wide')])
def test_director_selection(time, active, arrived, expected):
    p, q = (0,0,.87), (1,0,0,0)
    assert shot('director',p,q,time=time,high_five=active,arrived=arrived) == shot(expected,p,q)

@pytest.fixture
def make_sim(tmp_path):
    # Isolate generated XML/manifest; use absolute asset paths via a temporary project root.
    from pathlib import Path
    import json
    assets = Path(scene.ROOT) / 'assets' / 'unitree_g1'
    def factory(seed, variant='normal'):
        layout = scene.random_layout(seed)
        if variant == 'no_green':
            layout = replace(layout, colors=tuple(0 for _ in layout.colors))
        elif variant == 'hands_down':
            layout = replace(layout, variants=tuple((s,False) for s,h in layout.variants))
        xml = scene.build(layout).replace('file="g1.xml"', f'file="{(assets / "g1.xml").as_posix()}"')
        xml = xml.replace('g1.xml"/>', f'g1.xml"/>\n  <compiler meshdir="{(assets / "assets").as_posix()}"/>')
        path = tmp_path / 'arena.xml'
        path.write_text(xml, encoding='utf-8')
        manifest = tmp_path / 'scene_manifest.json'
        manifest.write_text(json.dumps(scene.build_manifest(xml, layout=layout)), encoding='utf-8')
        sim = ArenaSimulation(path)
        sim.manifest = load_manifest(manifest)
        sim.layout_seed = seed
        return sim
    return factory

@pytest.mark.parametrize('seed', SEEDS)
def test_real_rgb_target(seed, make_sim):
    with make_sim(seed) as sim:
        source = create_perception('color', manifest=sim.manifest, camera='interaction_neg', width=1280,height=720)
        fan = source.select_green_target(sim)
        assert fan is not None, f'RGB failed to find guaranteed candidate: seed={seed}'
        import json
        raw = json.loads(sim.scene_path.with_name("scene_manifest.json").read_text(encoding="utf-8"))
        truth = next(row for row in raw["fans"] if row["id"] == fan.id)
        assert truth["green"] and fan.hand_reaching and fan.sign_raised

@pytest.mark.parametrize('variant', ['no_green','hands_down'])
def test_real_rgb_rejects_negative(variant, make_sim):
    with make_sim(7,variant) as sim:
        source = create_perception('color',manifest=sim.manifest,camera='interaction_neg',width=1280,height=720)
        sim.interaction_source = source
        start_action(sim,'full')
        assert source.selected_target is None
        assert sim.controller.route.gate is None

@pytest.mark.parametrize('role', ['face','heel'])
@pytest.mark.parametrize('view', ['source','free','rear','front','director'])
def test_full_combination(role, view, make_sim):
    with make_sim(7013899686489837367) as sim:
        source = create_perception('color',manifest=sim.manifest,camera='interaction_neg',width=1280,height=720)
        sim.interaction_source = source
        start_action(sim,'full')
        route = sim.controller.route
        assert route.gate is not None
        bridge = AudioBridge()
        bridge.online = True
        show = DemoAudio(bridge,role)
        director = Director(view) if view in ('rear','front','director') else None
        camera = SimpleNamespace(lookat=np.zeros(3),distance=0.,azimuth=0.,elevation=0.)
        actions = [RESPONSES[role]['crowd_positive'],RESPONSES[role]['crowd_negative']]
        completed = []
        original_log = show.log
        def capture(kind, **fields):
            if kind == 'audio_action_completed':
                completed.append(fields['action'])
            original_log(kind, **fields)
        show.log = capture
        edges = []
        # 由路线位移独立积分步态相位，不读取控制器的步态时钟。
        prev_x = ROBOT_START[0]
        gait_time = peak = residual = stationary = lateral = 0.0
        edge_times = []
        for tick in range(math.ceil((route.end+1)/sim.timestep)):
            if tick in (round(1/sim.timestep),round(11/sim.timestep)):
                show.queue.append(dict(action=actions[0 if tick == round(1/sim.timestep) else 1]))
            before = sim.controller.high_five_reserved
            sim.step()
            after = sim.controller.high_five_reserved
            if before != after:
                edges.append(after)
                edge_times.append(round((tick + 1) * sim.timestep, 6))
            if sim.controller.route is not None:
                poll_perception(sim,source)
            show.schedule(sim)
            if director and tick % 12 == 0:
                qpos = sim.data.qpos.copy()
                director.update(sim,camera)
                np.testing.assert_array_equal(sim.data.qpos,qpos)
                assert source.camera == 'interaction_neg'
            lateral = max(lateral, abs(sim.data.qpos[1]))
            assert abs(sim.data.qpos[1]) < 1e-8
            t = (tick + 1) * sim.timestep
            pos, _, phase = route.sample(min(t, route.end))
            dz = sim.data.qpos[2] - ROBOT_START[2]
            peak = max(peak, abs(dz))
            if phase == 'walk':
                cadence = math.sqrt(min(1., abs(pos[0] - prev_x) / (sim.timestep * WALK_SPEED)))
                gait_time += sim.timestep * cadence
                # 双频起伏的理论范围为 0～24 mm，1 mm 仅限制相对轨迹误差。
                expected = .024 * cadence * math.sin(math.tau * WALK_STEP_FREQUENCY * gait_time)**2
                residual = max(residual, abs(dz - expected))
                assert -1e-8 <= dz <= .024 + 1e-8, (t, dz)
                assert abs(dz - expected) < .001, (t, dz, expected)
            else:
                stationary = max(stationary, abs(dz))
                assert abs(dz) < 1e-8, (t, phase, dz)
            prev_x = pos[0]
        assert completed == actions
        assert edges == [True,False]
        event = sim.last_event
        assert event is not None and event.event == 'high_five' and event.source == 'vision'
        meta = event.metadata
        assert meta['fan_id'] == meta['target_sign_owner'] == meta['target_fan_id']
        assert meta['robot_hand'] == 'left' and meta['hand'] == 'raised'
        assert 0 <= meta['surface_gap_m'] <= 1e-5
        assert not show.queue and not show.running
        assert sim.controller.route is None
        np.testing.assert_allclose(sim.data.qpos[:3], RING_APPROACH, atol=1e-6, rtol=0)
        print(f"{view}-{role} frames={tick+1} t={t:g} peak_mm={peak*1000:.9f} "
              f"residual_mm={residual*1000:.9g} stationary_m={stationary:g} y_m={lateral:g} "
              f"edges={edge_times} fan={meta['fan_id']} gap_m={meta['surface_gap_m']:.12g} "
              f"end={sim.data.qpos[:3].tolist()} actions={len(completed)}")
