"""The unified taxonomy must contain damage only: intact parts and tyres are never 'damage'."""

import copy
import itertools
import os

import pytest
import yaml

import datasetProcessorTool as dpt

TARGETS = [
    "damaged door", "damaged window", "damaged headlight", "damaged mirror",
    "dent", "damaged hood", "damaged bumper", "damaged wind shield",
]
RF46 = [
    'Bodypanel-Dent', 'Front-Windscreen-Damage', 'Headlight-Damage', 'Rear-windscreen-Damage', 'RunningBoard-Dent',
    'Sidemirror-Damage', 'Signlight-Damage', 'Taillight-Damage', 'back-bumper', 'back-glass', 'bonnet-dent',
    'boot-dent', 'broken_lamp', 'crack', 'damaged-door', 'damaged-front-bumper', 'damaged-head-light',
    'damaged-hood', 'damaged-rear-bumper', 'damaged-rear-window', 'damaged-tail-light', 'damaged-trunk',
    'damaged-window', 'damaged-windscreen', 'dent', 'dent-or-scratch', 'door', 'doorouter-dent', 'fender-dent',
    'flat_tire', 'front-bumper', 'front-bumper-dent', 'front-glass', 'headlight', 'hood', 'mirror', 'pillar-dent',
    'quaterpanel-dent', 'rear-bumper-dent', 'roof-dent', 'scratch', 'shattered_glass', 'taillight', 'trunk',
    'wheel', 'window',
]
CARDD = ["dent", "scratch", "crack", "glass shatter", "lamp broken", "tire flat"]
GLASS_SOURCES = [
    "glass shatter", "glass_shatter", "glass-shatter", "shattered_glass", "damaged-window",
    "damaged-rear-window", "window_damage", "Front-Windscreen-Damage", "Rear-windscreen-Damage",
    "damaged-windscreen", "windshield_damage",
]
INTACT = [
    "back-bumper", "back-glass", "door", "front-bumper", "front-glass", "headlight", "hood", "mirror",
    "taillight", "trunk", "wheel", "window", "flat_tire", "tire flat", "tire_flat", "tire-flat",
]


@pytest.fixture(scope="module")
def raw_cfg():
    with open(dpt.DEFAULT_CONFIG_PATH) as fh:
        return yaml.safe_load(fh)


def all_decision_combinations(cfg):
    names = sorted(cfg["decisions"])
    for combo in itertools.product(*(cfg["decisions"][n]["choices"] for n in names)):
        yield dict(zip(names, combo))


def test_target_classes_are_the_runtime_contract():
    _, targets = dpt.load_mapping_config(dpt.DEFAULT_CONFIG_PATH)
    assert targets == TARGETS


def test_intact_parts_and_tyres_never_map_to_damage_under_any_decision(raw_cfg):
    combos = list(all_decision_combinations(raw_cfg))
    assert len(combos) > 10
    for decisions in combos:
        resolved, _ = dpt.load_mapping_config(dpt.DEFAULT_CONFIG_PATH, decisions)
        for name in INTACT:
            assert resolved.get(name, "MISSING") is None, (name, decisions)


def test_tyres_wheels_and_body_crack_defaults():
    resolved, _ = dpt.load_mapping_config(dpt.DEFAULT_CONFIG_PATH)
    assert resolved["tire flat"] is None and resolved["wheel"] is None
    assert resolved["crack"] != "damaged window"
    assert resolved["crack"] is None  # default: body cracks are not glass damage
    # legacy-preserving defaults for the other taxonomy decisions
    assert resolved["scratch"] == "dent" and resolved["dent-or-scratch"] == "dent"
    assert resolved["damaged-trunk"] == "damaged hood"
    assert resolved["glass shatter"] == "damaged window"
    assert resolved["Front-Windscreen-Damage"] == "damaged wind shield"


def test_glass_decision_merges_all_eleven_sources():
    resolved, _ = dpt.load_mapping_config(dpt.DEFAULT_CONFIG_PATH, {"glass": "damaged wind shield"})
    assert {resolved[s] for s in GLASS_SOURCES} == {"damaged wind shield"}
    resolved, _ = dpt.load_mapping_config(dpt.DEFAULT_CONFIG_PATH, {"glass": "drop"})
    assert {resolved[s] for s in GLASS_SOURCES} == {None}


def test_scratch_decision_can_drop_scratches():
    resolved, _ = dpt.load_mapping_config(dpt.DEFAULT_CONFIG_PATH, {"scratch": "drop"})
    assert resolved["scratch"] is None and resolved["dent-or-scratch"] is None
    assert resolved["dent"] == "dent"


def test_unknown_decision_or_choice_is_rejected():
    with pytest.raises(ValueError, match="unknown decision"):
        dpt.load_mapping_config(dpt.DEFAULT_CONFIG_PATH, {"nope": "dent"})
    with pytest.raises(ValueError, match="not a valid choice"):
        dpt.load_mapping_config(dpt.DEFAULT_CONFIG_PATH, {"scratch": "damaged door"})


def test_parse_decisions_cli_syntax():
    assert dpt.parse_decisions(["glass=damaged wind shield", "scratch=drop"]) == {
        "glass": "damaged wind shield", "scratch": "drop"}
    assert dpt.parse_decisions(None) == {}
    with pytest.raises(ValueError):
        dpt.parse_decisions(["glass"])


@pytest.mark.parametrize("source_names", [RF46, CARDD, TARGETS], ids=["roboflow46", "cardd", "surya"])
def test_every_known_source_class_is_mapped(source_names):
    resolved, targets = dpt.load_mapping_config(dpt.DEFAULT_CONFIG_PATH)
    assert dpt.unknown_source_classes(source_names, resolved, targets) == []


def test_unknown_source_classes_are_listed_and_identity_targets_are_allowed():
    resolved, targets = dpt.load_mapping_config(dpt.DEFAULT_CONFIG_PATH)
    assert dpt.unknown_source_classes(["dent", "spoiler", "damaged hood", "alien"], resolved, targets) == ["spoiler", "alien"]


def test_check_source_classes_lists_every_unknown_name_across_sources():
    resolved, targets = dpt.load_mapping_config(dpt.DEFAULT_CONFIG_PATH)
    sources = {"a": ["dent", "spoiler"], "b": ["alien", "dent"]}
    with pytest.raises(ValueError) as exc:
        dpt.check_source_classes(sources, resolved, targets)
    assert "spoiler" in str(exc.value) and "alien" in str(exc.value)
    dpt.check_source_classes(sources, resolved, targets, allow_unmapped=True)


# ------------------------------------------------------------------ config validation


def minimal_cfg():
    return {
        "target_classes": ["dent", "damaged door"],
        "class_mapping": {"dent": "dent"},
        "drop_classes": ["door"],
        "decisions": {"scratch": {"sources": {"scratch": "dent"}, "choices": ["dent", "drop"]}},
    }


def test_validate_accepts_a_consistent_config(raw_cfg):
    dpt.validate_mapping_config(minimal_cfg())
    dpt.validate_mapping_config(copy.deepcopy(raw_cfg))


def test_validate_rejects_a_source_listed_twice():
    cfg = minimal_cfg()
    cfg["drop_classes"].append("dent")
    with pytest.raises(ValueError, match="more than one"):
        dpt.validate_mapping_config(cfg)
    cfg = minimal_cfg()
    cfg["decisions"]["scratch"]["sources"]["dent"] = "dent"
    with pytest.raises(ValueError, match="more than one"):
        dpt.validate_mapping_config(cfg)


def test_validate_rejects_bad_targets_and_choices():
    cfg = minimal_cfg()
    cfg["class_mapping"]["dent"] = "damaged tyre"
    with pytest.raises(ValueError, match="target"):
        dpt.validate_mapping_config(cfg)
    cfg = minimal_cfg()
    cfg["decisions"]["scratch"]["choices"] = ["dent", "wheel"]
    with pytest.raises(ValueError, match="choice"):
        dpt.validate_mapping_config(cfg)
    cfg = minimal_cfg()
    cfg["decisions"]["scratch"]["sources"]["scratch"] = "damaged door"  # default outside the choices
    with pytest.raises(ValueError, match="choice"):
        dpt.validate_mapping_config(cfg)


def test_missing_or_broken_config_raises_instead_of_falling_back(tmp_path):
    with pytest.raises(FileNotFoundError):
        dpt.load_mapping_config(str(tmp_path / "missing.yaml"))
    broken = tmp_path / "broken.yaml"
    broken.write_text("target_classes: [a\n")
    with pytest.raises(Exception):
        dpt.load_mapping_config(str(broken))
    assert not hasattr(dpt, "DEFAULT_CLASS_MAPPING")


def test_default_config_path_does_not_depend_on_the_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert os.path.isabs(dpt.DEFAULT_CONFIG_PATH) and os.path.exists(dpt.DEFAULT_CONFIG_PATH)
    resolved, targets = dpt.load_mapping_config(dpt.DEFAULT_CONFIG_PATH)
    assert resolved["wheel"] is None and targets == TARGETS


def test_get_class_id_skips_classes_mapped_to_none():
    resolved, targets = dpt.load_mapping_config(dpt.DEFAULT_CONFIG_PATH)
    cats = [{"id": 1, "name": "wheel"}, {"id": 2, "name": "dent"}]
    assert dpt.get_class_id(1, cats, resolved, list(targets), allow_new_classes=True) is None
    assert dpt.get_class_id(2, cats, resolved, list(targets)) == TARGETS.index("dent")


# ------------------------------------------------------------------ damage classes dropped by a decision


def test_damage_dropped_sources_follow_the_decisions():
    f = dpt.damage_dropped_sources
    assert f(dpt.DEFAULT_CONFIG_PATH) == ["crack"]                       # body_crack defaults to drop
    assert f(dpt.DEFAULT_CONFIG_PATH, {"body_crack": "dent"}) == []
    assert f(dpt.DEFAULT_CONFIG_PATH, {"scratch": "drop"}) == ["crack", "dent-or-scratch", "scratch"]
    assert f(dpt.DEFAULT_CONFIG_PATH, {"glass": "drop"}) == sorted(["crack"] + GLASS_SOURCES)
    assert f(dpt.DEFAULT_CONFIG_PATH, {"trunk": "drop"}) == ["crack", "damaged-trunk"]


def test_intact_parts_are_never_reported_as_dropped_damage():
    reported = set(dpt.damage_dropped_sources(dpt.DEFAULT_CONFIG_PATH, {"scratch": "drop", "glass": "drop", "trunk": "drop"}))
    assert not reported & set(INTACT)


def test_damage_dropped_sources_validates_decisions():
    with pytest.raises(ValueError, match="unknown decision"):
        dpt.damage_dropped_sources(dpt.DEFAULT_CONFIG_PATH, {"nope": "drop"})
