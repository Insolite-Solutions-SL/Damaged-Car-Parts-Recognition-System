"""Tests for the vendored ``dataset_integrity`` module.

This file is identical in the three repositories that vendor the module. Fingerprint tests use
tiny synthetic images; grouping tests use hand-made fingerprints so each link type is isolated.
"""

import os
import random

import numpy as np
import pytest
from PIL import Image, ImageEnhance, ImageOps

import dataset_integrity as di

# --------------------------------------------------------------------------- helpers


def make_photo(seed, size=(400, 300)):
    """A smooth random texture: every seed gives a visually different 'photo'."""
    rng = np.random.default_rng(seed)
    grid = (rng.random((6, 8, 3)) * 255).astype("uint8")
    return Image.fromarray(grid).resize(size, Image.BICUBIC)


def save(img, path, fmt="JPEG", **kw):
    path.parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").save(path, fmt, **kw)
    return str(path)


def _bits(seed):
    return random.Random(seed).getrandbits(64)


def _vec(seed):
    v = np.random.default_rng(seed).standard_normal(di._N * di._N)
    v -= v.mean()
    return (v / np.linalg.norm(v)).astype(np.float32)


def _flip(thumb):
    return thumb.reshape(di._N, di._N)[:, ::-1].reshape(-1).copy()


def fake(source, split, name, photo, md5=None, flip_bits=0, mirror_of=None):
    """Item with a fabricated fingerprint. Same ``photo`` => near-identical copies.

    ``flip_bits`` perturbs the hash (still within the threshold); ``mirror_of`` builds the
    horizontally mirrored counterpart of another fake item.
    """
    it = di.Item(source, split, f"/virtual/{source}/{split}/{name}")
    it.md5 = md5 or f"md5-{source}-{split}-{name}"
    it.width = it.height = 640
    ph, phm, th = _bits(photo), _bits(photo + 1_000_000), _vec(photo)
    if mirror_of is not None:
        ph, phm, th = mirror_of.phash_mirror, mirror_of.phash, _flip(mirror_of.thumb)
    for k in range(flip_bits):
        ph ^= 1 << k
    it.phash, it.phash_mirror, it.thumb = ph, phm, th
    return it


# --------------------------------------------------------------------------- fingerprints


def test_resized_stretched_jpeg_copy_is_near_identical(tmp_path):
    photo = make_photo(1)
    a = save(photo, tmp_path / "a.png", "PNG")
    b = save(photo.resize((640, 640)), tmp_path / "b.jpg", quality=85)
    fa, fb = di.fingerprint_image(a), di.fingerprint_image(b)
    assert di.hamming(fa["phash"], fb["phash"]) <= 4
    assert float(fa["thumb"] @ fb["thumb"]) >= 0.95
    assert (fa["width"], fa["height"]) == (400, 300)
    assert fa["md5"] != fb["md5"]


def test_mirrored_copy_matches_only_through_the_mirror_hash(tmp_path):
    photo = make_photo(2)
    a = di.fingerprint_image(save(photo, tmp_path / "a.png", "PNG"))
    b = di.fingerprint_image(save(ImageOps.mirror(photo), tmp_path / "b.png", "PNG"))
    assert di.hamming(a["phash"], b["phash"]) > 4
    assert di.hamming(a["phash"], b["phash_mirror"]) <= 4
    assert di.hamming(a["phash_mirror"], b["phash"]) <= 4
    assert float(a["thumb"] @ _flip(b["thumb"])) >= 0.95


def test_brightness_shift_is_still_near_identical(tmp_path):
    photo = make_photo(3)
    a = di.fingerprint_image(save(photo, tmp_path / "a.png", "PNG"))
    b = di.fingerprint_image(save(ImageEnhance.Brightness(photo).enhance(1.2), tmp_path / "b.png", "PNG"))
    assert di.hamming(a["phash"], b["phash"]) <= 4


def test_unrelated_images_are_far_apart(tmp_path):
    fps = [di.fingerprint_image(save(make_photo(s), tmp_path / f"{s}.png", "PNG")) for s in range(10, 16)]
    for i in range(len(fps)):
        for j in range(i + 1, len(fps)):
            assert di.hamming(fps[i]["phash"], fps[j]["phash"]) > 10


def test_unreadable_image_reports_an_error(tmp_path):
    bad = tmp_path / "broken.jpg"
    bad.write_bytes(b"not an image")
    assert "error" in di.fingerprint_image(str(bad))


def test_popcount_matches_bin_count():
    rng = random.Random(0)
    values = [0, 1, 2**64 - 1, 2**63] + [rng.getrandbits(64) for _ in range(500)]
    got = di.popcount64(np.array(values, dtype=np.uint64)).tolist()
    assert got == [bin(v).count("1") for v in values]


def test_near_pairs_same_and_cross():
    a = np.array([0b0, 0b1, 0b11111111, 2**64 - 1], dtype=np.uint64)
    assert di.near_pairs(a, a, 1, same=True) == [(0, 1, 1)]
    cross = di.near_pairs(a[:2], a[2:], 8)
    assert (0, 0, 8) in cross and all(d <= 8 for _, _, d in cross)  # indices are relative to b


def test_fingerprint_items_workers_match_serial_and_split_unreadable(tmp_path):
    paths = [save(make_photo(s), tmp_path / f"{s}.jpg") for s in range(4)]
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"zzz")
    serial = [di.Item("s", "train", p) for p in paths + [str(bad)]]
    parallel = [di.Item("s", "train", p) for p in paths + [str(bad)]]
    ok_s, bad_s = di.fingerprint_items(serial, workers=0)
    ok_p, bad_p = di.fingerprint_items(parallel, workers=2)
    assert [i.path for i in bad_s] == [i.path for i in bad_p] == [str(bad)]
    assert [(i.md5, i.phash, i.phash_mirror) for i in ok_s] == [(i.md5, i.phash, i.phash_mirror) for i in ok_p]


# --------------------------------------------------------------------------- stems


def test_roboflow_stem_parsing():
    assert di.roboflow_stem("000001_jpg.rf.0a1b2c.jpg") == ("000001", True)
    assert di.roboflow_stem("My-Photo_PNG.RF.ABCDEF012.jpg") == ("My-Photo", True)
    assert di.roboflow_stem("img_1_jpeg.rf.ff00.jpg") == ("img_1", True)
    assert di.roboflow_stem("000036.jpg") == ("000036", False)
    assert di.roboflow_stem("dir/photo.name.png") == ("photo.name", False)
    # "<source>__" prefixes are only stripped for tags the caller names
    name = "cardd__000001_jpg.rf.abc.jpg"
    assert di.roboflow_stem(name) == ("cardd__000001", True)
    assert di.roboflow_stem(name, source_tags=["cardd"]) == ("000001", True)
    raw = "carshow-kjs__17964331_jpg.rf.1eab.jpg"
    assert di.roboflow_stem(raw, source_tags=["cardd"]) == ("carshow-kjs__17964331", True)


@pytest.mark.parametrize("stem", ["images", "images-4-", "1", "img", "abc", "image (2)", "download-12", "Pic_7"])
def test_generic_stems(stem):
    assert di.is_generic_stem(stem)


@pytest.mark.parametrize("stem", ["00009e5b390986a0", "000036", "1234", "car-door-dent", "05376a5d-77df"])
def test_specific_stems(stem):
    assert not di.is_generic_stem(stem)


# --------------------------------------------------------------------------- grouping


def test_exact_duplicates_across_sources_keep_the_priority_source():
    a = fake("A", "train", "x.jpg", 1, md5="same")
    b = fake("B", "valid", "y.jpg", 2, md5="same")
    g = di.build_groups([b, a], di.IntegrityConfig(source_priority=["A", "B"]))
    assert g.keep == [False, True]
    assert g.drop_reason == {0: "exact_md5"}
    assert g.group_of[0] == g.group_of[1]


def test_same_source_md5_extras_are_dropped_to_a_single_copy():
    a1 = fake("A", "train", "x1.jpg", 1, md5="same")
    a2 = fake("A", "train", "x2.jpg", 2, md5="same")
    g = di.build_groups([a1, a2])
    assert sorted(g.keep) == [False, True]


def test_cross_source_copy_dropped_and_every_winner_augmentation_kept():
    a1 = fake("A", "train", "p_jpg.rf.aaaa.jpg", 7)
    a2 = fake("A", "train", "p_jpg.rf.bbbb.jpg", 7, flip_bits=2)
    b = fake("B", "test", "other-name.jpg", 7, flip_bits=1)
    unique = fake("B", "train", "unique.jpg", 99)
    g = di.build_groups([b, a1, unique, a2], di.IntegrityConfig(source_priority=["A", "B"]))
    assert g.keep == [False, True, True, True]
    assert g.drop_reason == {0: "near_identical"}
    assert g.stats["dropped_by_source"] == {"B": 1}


def test_mirrored_cross_source_copy_is_a_duplicate_only_when_mirror_aware():
    a = fake("A", "train", "a.jpg", 5)
    b = fake("B", "train", "b.jpg", 5, mirror_of=a)
    aware = di.build_groups([a, b], di.IntegrityConfig(source_priority=["A", "B"]))
    assert aware.keep == [True, False] and aware.drop_reason == {1: "mirror_near_identical"}
    blind = di.build_groups([a, b], di.IntegrityConfig(mirror_aware=False))
    assert blind.keep == [True, True] and blind.group_of[0] != blind.group_of[1]


def test_close_hash_with_low_correlation_groups_but_never_dedups():
    a = fake("A", "train", "a.jpg", 5)
    b = fake("B", "test", "b.jpg", 6)
    b.phash = a.phash ^ 0b101  # hash within the threshold, thumbnails unrelated
    g = di.build_groups([a, b])
    assert g.keep == [True, True]
    assert g.group_of[0] == g.group_of[1]
    assert g.photo_of[0] != g.photo_of[1]


def test_roboflow_stem_links_groups_and_non_generic_stems_dedup_across_sources():
    a = fake("A", "train", "000123_jpg.rf.aa.jpg", 1)
    b = fake("B", "test", "000123.jpg", 2)  # unrelated pixels, same stem
    g = di.build_groups([a, b], di.IntegrityConfig(source_priority=["A", "B"]))
    assert g.keep == [True, False] and g.drop_reason == {1: "stem"}
    assert g.stats["cross_source_stem_groups"] == 1
    off = di.build_groups([a, b], di.IntegrityConfig(stem_dedup=False))
    assert off.keep == [True, True] and off.group_of[0] == off.group_of[1]
    none = di.build_groups([a, b], di.IntegrityConfig(link_stems=False))
    assert none.group_of[0] != none.group_of[1]


def test_generic_stems_group_but_never_dedup():
    a = fake("A", "train", "images_jpg.rf.aa.jpg", 1)
    b = fake("B", "test", "images.jpg", 2)
    c = fake("B", "test", "images_jpg.rf.bb.jpg", 3)
    g = di.build_groups([a, b, c])
    assert all(g.keep)
    assert len({g.group_of[0], g.group_of[1], g.group_of[2]}) == 1
    assert len({g.photo_of[0], g.photo_of[1], g.photo_of[2]}) == 3


def test_non_roboflow_name_collisions_do_not_link():
    a = fake("A", "train", "000001.jpg", 1)
    b = fake("B", "train", "000001.jpg", 2)
    g = di.build_groups([a, b])
    assert all(g.keep) and g.group_of[0] != g.group_of[1]


def test_group_ids_do_not_depend_on_input_order():
    items = [fake("A", "train", f"p{k}_jpg.rf.{n}.jpg", k) for k in range(6) for n in ("aa", "bb")]
    items += [fake("B", "test", f"q{k}.jpg", k) for k in range(3)]
    cfg = di.IntegrityConfig(source_priority=["A", "B"])
    base = di.build_groups(items, cfg)
    shuffled = list(items)
    random.Random(3).shuffle(shuffled)
    other = di.build_groups(shuffled, cfg)
    by_key = {it.sort_key: (base.group_of[i], base.keep[i]) for i, it in enumerate(items)}
    assert {it.sort_key: (other.group_of[i], other.keep[i]) for i, it in enumerate(shuffled)} == by_key


# --------------------------------------------------------------------------- splits & leakage


def _many_groups():
    items = []
    for k in range(40):
        for variant in range(1 + k % 4):
            items.append(fake("A", "train", f"p{k}_jpg.rf.{variant:02x}.jpg", k, flip_bits=variant % 3))
    for k in range(40, 60):
        items.append(fake("B", "train", f"solo{k}.jpg", k))
    return items


def test_resplit_is_deterministic_for_any_input_order_and_groups_never_span_splits():
    items = _many_groups()
    cfg = di.IntegrityConfig(source_priority=["A", "B"])
    g1 = di.build_groups(items, cfg)
    s1 = di.assign_splits(items, g1, "resplit", (0.7, 0.2, 0.1), seed=11)
    shuffled = list(items)
    random.Random(5).shuffle(shuffled)
    g2 = di.build_groups(shuffled, cfg)
    s2 = di.assign_splits(shuffled, g2, "resplit", (0.7, 0.2, 0.1), seed=11)
    assert {items[i].sort_key: v for i, v in s1.items()} == {shuffled[i].sort_key: v for i, v in s2.items()}
    for gid in set(g1.group_of):
        assert len({s1[i] for i in range(len(items)) if g1.group_of[i] == gid}) == 1
    other_seed = di.assign_splits(items, g1, "resplit", (0.7, 0.2, 0.1), seed=12)
    assert other_seed != s1
    counts = {n: sum(1 for v in s1.values() if v == n) for n in ("train", "valid", "test")}
    assert abs(counts["train"] / len(s1) - 0.7) < 0.1 and counts["test"] > 0


def test_resplit_accepts_dict_ratios_and_custom_names():
    items = _many_groups()
    g = di.build_groups(items)
    names = ("train", "val", "test")
    out = di.assign_splits(items, g, "resplit", {"train": 0.8, "val": 0.15, "test": 0.05}, 0, names)
    assert set(out.values()) <= set(names) and len(out) == sum(g.keep)


def test_preserve_mode_train_wins_and_keeps_source_splits_otherwise():
    t = fake("A", "train", "p_jpg.rf.0a.jpg", 1)
    v = fake("A", "valid", "p_jpg.rf.0b.jpg", 1)  # same photo, valid in the source
    lone_v = fake("A", "valid", "lone.jpg", 2)
    lone_test = fake("A", "test", "lone2.jpg", 3)
    items = [v, lone_v, t, lone_test]
    g = di.build_groups(items)
    out = di.assign_splits(items, g, "preserve")
    assert out[0] == out[2] == "train"
    assert out[1] == "valid" and out[3] == "test"
    odd = [fake("A", "weird", "z.jpg", 4)]
    with pytest.raises(ValueError):
        di.assign_splits(odd, di.build_groups(odd), "preserve")


def test_leakage_is_zero_after_group_split_and_positive_for_a_naive_split():
    items = _many_groups()
    cfg = di.IntegrityConfig()
    g = di.build_groups(items, cfg)
    grouped = di.assign_splits(items, g, "resplit", cfg.ratios, seed=0)
    rep = di.leakage_report(items, grouped, cfg)
    assert set(rep) == {"valid", "test"}
    assert all(r["any"] == 0 and r["pct"] == 0.0 for r in rep.values())
    kept = [i for i in range(len(items)) if g.keep[i]]
    rng = random.Random(0)
    naive = {i: rng.choice(["train", "train", "valid", "test"]) for i in kept}
    leaked = di.leakage_report(items, naive, cfg)
    assert sum(r["any"] for r in leaked.values()) > 0
    assert all("phash_le_t_plus_2" in r for r in leaked.values())


def test_leakage_report_detects_stem_and_mirror_leaks():
    a = fake("A", "train", "p_jpg.rf.0a.jpg", 1)
    stem_twin = fake("A", "valid", "p_jpg.rf.0b.jpg", 50)  # unrelated pixels, same Roboflow stem
    mirror_twin = fake("A", "test", "m.jpg", 1, mirror_of=a)
    items = [a, stem_twin, mirror_twin]
    split_of = {0: "train", 1: "valid", 2: "test"}
    rep = di.leakage_report(items, split_of, di.IntegrityConfig())
    assert rep["valid"]["stem"] == 1 and rep["valid"]["any"] == 1
    assert rep["test"]["mirror_confirmed"] == 1 and rep["test"]["any"] == 1


# --------------------------------------------------------------------------- label conflicts


def test_find_label_conflicts_reports_same_photo_with_different_labels():
    a = fake("S", "train", "OpenHood-1_jpg.rf.aa.jpg", 1)
    b = fake("S", "val", "NotOpen-1_jpg.rf.bb.jpg", 1, flip_bits=1)  # near-identical, other class
    c = fake("S", "train", "fine-open_jpg.rf.cc.jpg", 2)
    d = fake("S", "train", "fine-open_jpg.rf.dd.jpg", 2, flip_bits=1)  # same photo, same class
    items = [a, b, c, d]
    g = di.build_groups(items)
    labels = {0: 0, 1: 1, 2: 0, 3: 0}
    found = di.find_label_conflicts(items, g, lambda i: labels[i])
    assert [c_["members"] for c_ in found] == [[0, 1]] or [c_["members"] for c_ in found] == [[1, 0]]
    assert found[0]["labels"] == [0, 1]


# --------------------------------------------------------------------------- label lines


def test_yolo_line_to_box_cases():
    assert di.yolo_line_to_box("7 0.634 0.46 0.723 0.92".split()) == (7, 0.634, 0.46, 0.723, 0.92)
    cls, cx, cy, w, h = di.yolo_line_to_box("3 0.1 0.1 0.3 0.1 0.3 0.4 0.1 0.4".split())
    assert (cls, round(cx, 6), round(cy, 6), round(w, 6), round(h, 6)) == (3, 0.2, 0.25, 0.2, 0.3)
    clipped = di.yolo_line_to_box("1 -0.2 0.5 1.4 0.5 0.7 0.9".split())  # polygon outside the image
    assert clipped[0] == 1 and clipped[1:] == pytest.approx((0.5, 0.7, 1.0, 0.4))
    assert di.yolo_line_to_box("0 0.1 0.2 0.3 0.4 0.5".split()) is None  # 6 tokens
    assert di.yolo_line_to_box("0 0.1 0.2 0.3 0.4 0.5 0.6 0.7".split()) is None  # 8 tokens
    assert di.yolo_line_to_box("0 a b c d".split()) is None
    assert di.yolo_line_to_box("-1 0.1 0.2 0.3 0.4".split()) is None
    assert di.yolo_line_to_box("0.5 0.1 0.2 0.3 0.4".split()) is None
    assert di.yolo_line_to_box("1.0 0.1 0.2 0.3 0.4".split())[0] == 1


def test_normalize_label_lines_mixed_file_and_stats():
    lines = [
        "7 0.634 0.46 0.723 0.92",
        "3 0.1 0.1 0.3 0.1 0.3 0.4 0.1 0.4",
        "",
        "0 0.1 0.2 0.3 0.4 0.5",  # malformed (6 tokens)
        "0 0.1 0.2 0.3 0.4 0.5 0.6 0.7",  # malformed (8 tokens: odd number of coordinates)
        "2 0.5 0.5 0 0.2",  # zero area
        "5 0.1 0.2 0.3 0.4 0.5",  # 6 tokens malformed
    ]
    boxes, stats = di.normalize_label_lines(lines)
    assert [b[0] for b in boxes] == [7, 3]
    assert boxes[0] == (7, 0.634, 0.46, 0.723, 0.92)
    assert stats == {"box": 1, "polygon_converted": 1, "malformed": 3, "zero_area": 1, "mixed_file": 1}
    only_boxes, s2 = di.normalize_label_lines(["0 0.5 0.5 0.2 0.2"])
    assert s2["mixed_file"] == 0 and len(only_boxes) == 1


def test_format_yolo_box_is_compact_and_round_trips():
    assert di.format_yolo_box((4, 0.634, 0.46, 0.723, 0.92)) == "4 0.634 0.46 0.723 0.92"
    assert di.format_yolo_box((0, 0.0, 1.0, 0.5, 0.123456789)) == "0 0 1 0.5 0.123457"


# --------------------------------------------------------------------------- output guard & csv


def test_check_output_dir_guards(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "f.txt").write_text("x")
    # nested inside, equal to, or around an input
    for bad in (src / "out", src, tmp_path):
        with pytest.raises(ValueError, match="overlaps"):
            di.check_output_dir(str(bad), [str(src)])
    out = tmp_path / "out"
    di.check_output_dir(str(out), [str(src)])  # missing dir is fine
    out.mkdir()
    di.check_output_dir(str(out), [str(src)])  # empty dir is fine
    (out / "stray.txt").write_text("mine")
    with pytest.raises(ValueError, match="not empty"):
        di.check_output_dir(str(out), [str(src)])
    with pytest.raises(ValueError, match="not generated"):
        di.check_output_dir(str(out), [str(src)], overwrite=True)
    (out / "integrity_report.json").write_text("{}")
    (out / "train" / "images").mkdir(parents=True)
    (out / "train" / "images" / "a.jpg").write_bytes(b"1")
    (out / "manifest.csv").write_text("x")
    di.check_output_dir(str(out), [str(src)], overwrite=True)
    assert sorted(os.listdir(out)) == ["stray.txt"]


def test_write_csv_is_byte_stable(tmp_path):
    p = tmp_path / "m.csv"
    di.write_csv(str(p), ["a", "b"], [(1, "x,y"), (2, "z")])
    assert p.read_bytes() == b'a,b\n1,"x,y"\n2,z\n'


def test_integrity_config_round_trips_to_dict():
    cfg = di.IntegrityConfig(seed=3, ratios=(0.8, 0.15, 0.05), source_priority=["a", "b"])
    d = cfg.to_dict()
    assert d["seed"] == 3 and d["ratios"] == [0.8, 0.15, 0.05] and d["phash_threshold"] == 4
    assert di.__version__ == "1.0.0"
