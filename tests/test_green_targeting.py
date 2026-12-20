"""HIGH FIVE 3.2.2：RGB 绿牌框到观众身份关联测试。"""

from dataclasses import dataclass

from perception import load_manifest
from perception.targeting import (
    _projected_sign_box,
    associate_green_signs,
    choose_reachable_green_owner,
)


@dataclass
class FakeHand:
    fan_id: str
    world: tuple[float, float, float]
    confidence: float = 0.95
    hand: str = "raised"


def test_green_boxes_associate_to_projected_fan_not_color_truth():
    manifest = load_manifest()
    camera = manifest.camera("interaction_neg")
    # 构造来自 RGB 检测器的框：只用几何投影框，不读取 fan.green。
    expected = {}
    for fan in manifest.fans:
        if fan.sign[2] < 1.50:
            continue
        box = _projected_sign_box(fan, camera, 1280, 720)
        if box is not None:
            expected[fan.id] = tuple(round(v) for v in box)
    assert expected
    owners = associate_green_signs(list(expected.values()), manifest, "interaction_neg", 1280, 720)
    assert {owner.fan_id for owner in owners} == set(expected)


def test_only_green_owner_with_visually_raised_hand_is_eligible():
    manifest = load_manifest()
    camera = manifest.camera("interaction_neg")
    fans = list(manifest.fans)
    boxes = [_projected_sign_box(fan, camera, 1280, 720) for fan in fans]
    boxes = [tuple(round(v) for v in box) for box in boxes if box is not None]
    owners = associate_green_signs(boxes, manifest, "interaction_neg", 1280, 720)
    hands = [FakeHand(fan.id, fan.hand, hand="raised" if fan.hand[2] >= 1.15 else "down")
             for fan in fans]
    selected = choose_reachable_green_owner(owners, hands, manifest)
    assert selected is not None
    owner, fan = selected
    assert owner.fan_id == fan.id
    assert next(hand for hand in hands if hand.fan_id == fan.id).hand == "raised"


def test_no_visual_green_owner_means_no_target():
    manifest = load_manifest()
    hands = [FakeHand(fan.id, fan.hand) for fan in manifest.fans]
    assert choose_reachable_green_owner([], hands, manifest) is None


def test_down_hand_is_never_selected_even_with_green_sign_owner():
    manifest = load_manifest()
    camera = manifest.camera("interaction_neg")
    fan = manifest.fans[0]
    box = _projected_sign_box(fan, camera, 1280, 720)
    owners = associate_green_signs([tuple(round(v) for v in box)], manifest,
                                   "interaction_neg", 1280, 720)
    if not owners:
        return
    hands = [FakeHand(fan.id, fan.hand, hand="down")]
    assert choose_reachable_green_owner(owners, hands, manifest) is None


@pytest.mark.parametrize("seed", [1, 3, 5, 6, 7, 8, 12, 15, 19, 42, 201, 204, 207, 210])
def test_random_layout_green_owner_selection(seed, tmp_path):
    """用随机布局的投影牌框验证身份关联；真值仅用于构造测试输入/核对答案。"""
    import json
    from scripts.generate_scene import build, build_manifest, random_layout

    layout = random_layout(seed)
    raw = build_manifest(build(layout), layout=layout)
    path = tmp_path / f"scene-{seed}.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    manifest = load_manifest(path)
    camera = manifest.camera("interaction_neg")

    boxes = []
    expected_eligible = []
    for row in raw["fans"]:
        if not row["green"] or not row["sign_raised"]:
            continue
        fan = manifest.fan(row["id"])
        projected = _projected_sign_box(fan, camera, 1280, 720)
        if projected is not None:
            boxes.append(tuple(round(v) for v in projected))
            if row["hand_reaching"]:
                expected_eligible.append(fan)

    owners = associate_green_signs(boxes, manifest, "interaction_neg", 1280, 720)
    hands = [FakeHand(fan.id, fan.hand,
                      hand="raised" if fan.hand[2] >= 1.15 else "down")
             for fan in manifest.fans]
    selected = choose_reachable_green_owner(owners, hands, manifest)
    expected = min(expected_eligible, key=lambda fan: fan.hand[0]).id if expected_eligible else None
    actual = selected[1].id if selected else None
    assert actual == expected
    assert {owner.fan_id for owner in owners} == {
        row["id"] for row in raw["fans"] if row["green"] and row["sign_raised"]
    }
