"""Tests for the vendored ``dataset_integrity`` module.

This file is identical in the three repositories that vendor the module. Fingerprint tests use
tiny synthetic images; grouping tests use hand-made fingerprints so each link type is isolated.
"""

import os
import random
import sys
from collections import Counter

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageEnhance, ImageOps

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
    assert di.__version__ == "1.2.0" and d["orb_link"] is True and d["orb_min_inliers"] == 12 and d["orb_rel_strength"] == 0.6
    assert d["max_group_size"] == 500 and d["family_rules"] == [] and "orb_max_group" not in d


# --------------------------------------------------------------------------- ORB link stage


def rich_photo(seed, size=(320, 240)):
    """A 'photo' with plenty of corners (ORB needs them): random shapes on a flat background."""
    rng = random.Random(seed)
    img = Image.new("RGB", size, tuple(rng.randrange(40, 200) for _ in range(3)))
    draw = ImageDraw.Draw(img)
    for _ in range(140):
        x0, y0 = rng.randrange(size[0]), rng.randrange(size[1])
        w, h = rng.randrange(10, 70), rng.randrange(10, 60)
        color = tuple(rng.randrange(256) for _ in range(3))
        kind = rng.randrange(3)
        if kind == 0:
            draw.rectangle([x0, y0, x0 + w, y0 + h], fill=color)
        elif kind == 1:
            draw.ellipse([x0, y0, x0 + w, y0 + h], fill=color)
        else:
            draw.polygon([(x0, y0), (x0 + w, y0 + rng.randrange(-20, 20)), (x0 + rng.randrange(w), y0 + h)], fill=color)
    return img


def crop_zoom(img, box=(50, 35, 270, 205)):
    return img.crop(box).resize(img.size)


def watermark(img):
    out = img.copy()
    draw = ImageDraw.Draw(out)
    draw.rectangle([0, 200, 320, 240], fill=(250, 250, 250))
    draw.text((20, 212), "stockphoto.example 123456", fill=(30, 30, 30))
    return out


def recolour(img):
    """A colour cast plus a brightness change (what stock-photo sites do), not a channel swap."""
    tinted = Image.blend(img, Image.new("RGB", img.size, (210, 120, 40)), 0.3)
    return ImageEnhance.Brightness(tinted).enhance(0.85)


def real_items(tmp_path, specs):
    items = []
    for source, split, name, img in specs:
        items.append(di.Item(source, split, save(img, tmp_path / source / split / name, "PNG")))
    ok, bad = di.fingerprint_items(items)
    assert not bad
    return ok


def test_orb_link_groups_crops_watermarks_recolours_and_mirrored_crops_but_never_drops(tmp_path):
    base = rich_photo(1)
    specs = [("A", "train", "orig.png", base),
             ("B", "test", "crop.png", crop_zoom(base)),
             ("B", "valid", "mark.png", watermark(base)),
             ("B", "test", "recolour.png", recolour(base)),
             ("B", "valid", "mirror_crop.png", ImageOps.mirror(crop_zoom(base)))]
    specs += [(src, "train", f"other{k}.png", rich_photo(10 + k)) for k, src in enumerate("AABB")]
    items = real_items(tmp_path, specs)
    cfg = di.IntegrityConfig(source_priority=["A", "B"])
    off = di.build_groups(items, di.IntegrityConfig(orb_link=False, source_priority=["A", "B"]))
    on = di.build_groups(items, cfg)
    related = [i for i, it in enumerate(items) if not it.filename.startswith("other")]
    assert len({off.group_of[i] for i in related}) > 1  # the hash links alone miss some of them
    assert len({on.group_of[i] for i in related}) == 1  # ORB catches crop, watermark, recolour, mirrored crop
    others = {on.group_of[i] for i, it in enumerate(items) if it.filename.startswith("other")}
    assert len(others) == 4 and on.group_of[related[0]] not in others
    # the ORB links only group: the dedup outcome is exactly the one without them
    assert on.keep == off.keep and on.drop_reason == off.drop_reason
    assert sum(on.keep) >= 8
    assert on.stats["orb"]["enabled"] and on.stats["orb"]["linked"] >= 3
    assert off.stats["orb"] == {"enabled": False}


def test_orb_links_are_never_cut_by_a_size_cap(tmp_path):
    """A linked family stays one group however large (oversize groups are handled by assign_splits)."""
    base = rich_photo(4)
    boxes = [(0, 0, 320, 240), (10, 8, 310, 232), (20, 16, 300, 224), (30, 24, 290, 216),
             (40, 30, 280, 210), (50, 38, 270, 202), (14, 40, 300, 230), (30, 10, 292, 190)]
    specs = [("A", "train", f"v{k}.png", crop_zoom(base, box)) for k, box in enumerate(boxes)]
    specs += [("A", "train", f"other{k}.png", rich_photo(70 + k)) for k in range(3)]
    items = real_items(tmp_path, specs)
    g = di.build_groups(items, di.IntegrityConfig(max_group_size=3))  # the threshold does not touch grouping
    family = [i for i, it in enumerate(items) if it.filename.startswith("v")]
    assert len({g.group_of[i] for i in family}) == 1 and all(g.keep)
    assert g.stats["orb"]["applied"] >= 1 and "skipped_group_cap" not in g.stats["orb"]


def test_relative_strength_filter_drops_weak_scene_links_but_keeps_a_crop_of_its_best_match():
    links = [(0, 1, 140), (2, 3, 130), (1, 2, 40),  # two augmentation pairs joined by a weak background link
             (4, 5, 25), (5, 6, 150)]               # 4 is a weak crop of 5: its best (and only) link is 25
    kept = di._relative_strength_filter(links, 0.6)
    assert (1, 2, 40) not in kept
    assert (4, 5, 25) in kept and {(0, 1, 140), (2, 3, 130), (5, 6, 150)} <= set(kept)
    assert di._relative_strength_filter(links, 0) == links


def test_orb_rel_strength_is_reported_and_configurable(tmp_path):
    base = rich_photo(8)
    items = real_items(tmp_path, [("A", "train", "o.png", base), ("B", "test", "c.png", crop_zoom(base)),
                                  ("A", "train", "x.png", rich_photo(90))])
    strict = di.build_groups(items, di.IntegrityConfig(orb_rel_strength=0.6))
    loose = di.build_groups(items, di.IntegrityConfig(orb_rel_strength=0.0))
    assert strict.stats["orb"]["verified"] >= strict.stats["orb"]["linked"] >= 1
    assert loose.stats["orb"]["linked"] >= strict.stats["orb"]["linked"]


def test_orb_groups_are_deterministic_and_independent_of_input_order(tmp_path):
    base = rich_photo(2)
    specs = [("A", "train", "o.png", base), ("B", "test", "c.png", crop_zoom(base)),
             ("B", "valid", "w.png", watermark(base))]
    specs += [("A", "train", f"x{k}.png", rich_photo(30 + k)) for k in range(4)]
    items = real_items(tmp_path, specs)
    first = di.build_groups(items)
    shuffled = list(items)
    random.Random(1).shuffle(shuffled)
    second = di.build_groups(shuffled)
    def partition(its, g):
        out = {}
        for i, it in enumerate(its):
            out.setdefault(g.group_of[i], set()).add(it.filename)
        return sorted(map(sorted, out.values()))
    assert partition(items, first) == partition(shuffled, second)


def test_orb_stage_tolerates_unreadable_files_and_can_be_disabled():
    a, b = fake("A", "train", "a.jpg", 1), fake("B", "train", "b.jpg", 2)  # virtual paths
    g = di.build_groups([a, b])
    assert g.stats["orb"]["unreadable"] == 2 and g.stats["orb"]["linked"] == 0 and g.group_of[0] != g.group_of[1]
    assert di.build_groups([a, b], di.IntegrityConfig(orb_link=False)).stats["orb"] == {"enabled": False}


def test_orb_stage_without_opencv_fails_with_an_actionable_message(monkeypatch):
    monkeypatch.setitem(sys.modules, "cv2", None)
    a, b = fake("A", "train", "a.jpg", 1), fake("B", "train", "b.jpg", 2)
    with pytest.raises(ImportError, match="orb_link=False"):
        di.build_groups([a, b])
    di.build_groups([a, b], di.IntegrityConfig(orb_link=False))


def test_unconfirmed_mirror_pairs_group_but_do_not_dedup():
    a = fake("A", "train", "a.jpg", 5)
    b = fake("B", "test", "b.jpg", 5, mirror_of=a)
    b.thumb = _vec(999)  # close mirrored hash, thumbnail correlation far below ncc_min
    g = di.build_groups([a, b], di.IntegrityConfig(orb_link=False))
    assert g.keep == [True, True]
    assert g.group_of[0] == g.group_of[1] and g.photo_of[0] != g.photo_of[1]
    assert g.stats["phash_mirror_unconfirmed"] == 1
    blind = di.build_groups([a, b], di.IntegrityConfig(orb_link=False, mirror_aware=False))
    assert blind.group_of[0] != blind.group_of[1]


# --------------------------------------------------------------------------- stratified split


def test_resplit_with_strata_keeps_every_class_at_the_ratios():
    items = [fake("S", "x", f"a{k}.jpg", k) for k in range(80)] + [fake("S", "x", f"b{k}.jpg", 1000 + k) for k in range(20)]
    cls = {i: (0 if i < 80 else 1) for i in range(100)}
    cfg = di.IntegrityConfig(orb_link=False)
    g = di.build_groups(items, cfg)
    plain = di.assign_splits(items, g, "resplit", (0.7, 0.2, 0.1), 3)
    strat = di.assign_splits(items, g, "resplit", (0.7, 0.2, 0.1), 3, strata=lambda i: cls[i])
    for label, size in ((0, 80), (1, 20)):
        counts = Counter(strat[i] for i in range(100) if cls[i] == label)
        assert counts == {"train": round(0.7 * size), "valid": round(0.2 * size), "test": round(0.1 * size)}
    assert strat != plain
    again = di.assign_splits(list(reversed(items)), di.build_groups(list(reversed(items)), cfg), "resplit", (0.7, 0.2, 0.1), 3,
                             strata=lambda i: cls[99 - i])
    assert {items[i].sort_key: v for i, v in strat.items()} == {list(reversed(items))[i].sort_key: v for i, v in again.items()}


def test_strata_label_of_a_mixed_group_is_its_majority():
    items = [fake("S", "x", f"m{k}.jpg", 1, flip_bits=k % 2) for k in range(3)] + [fake("S", "x", f"o{k}.jpg", 50 + k) for k in range(9)]
    cfg = di.IntegrityConfig(orb_link=False)
    g = di.build_groups(items, cfg)
    labels = {0: "a", 1: "a", 2: "b"}
    out = di.assign_splits(items, g, "resplit", (0.5, 0.5), 0, ("train", "valid"), strata=lambda i: labels.get(i, "c"))
    assert len({out[0], out[1], out[2]}) == 1  # the group of three never splits


# --------------------------------------------------------------------------- layouts


def tiny(path, color=0):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8), (color, 0, 0)).save(path)
    return str(path)


def label(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("0 0.5 0.5 0.2 0.2\n")


def test_layout_standard_with_val_alias_and_missing_labels(tmp_path):
    tiny(tmp_path / "train" / "images" / "a.jpg")
    label(tmp_path / "train" / "labels" / "a.txt")
    tiny(tmp_path / "val" / "images" / "b.jpg")  # "val" counts as "valid"; no label file
    found = di.discover_yolo_layout(str(tmp_path))
    assert found.layout == "standard"
    assert [(s, os.path.basename(i), l is not None) for s, i, l in found.entries] == [("train", "a.jpg", True), ("valid", "b.jpg", False)]
    assert di.discover_yolo_layout(str(tmp_path), ("train", "val", "test")).entries[1][0] == "val"


def test_layout_inverted_and_flat(tmp_path):
    inv = tmp_path / "inv"
    tiny(inv / "images" / "train" / "a.jpg")
    label(inv / "labels" / "train" / "a.txt")
    tiny(inv / "images" / "val" / "b.jpg")
    found = di.discover_yolo_layout(str(inv))
    assert found.layout == "inverted" and [e[0] for e in found.entries] == ["train", "valid"]
    assert found.entries[0][2] is not None and found.entries[1][2] is None
    flat = tmp_path / "flat"
    tiny(flat / "images" / "a.jpg")
    tiny(flat / "images" / "b.png")
    label(flat / "labels" / "a.txt")
    found = di.discover_yolo_layout(str(flat))
    assert found.layout == "flat" and [e[0] for e in found.entries] == ["train", "train"]
    assert [e[2] is not None for e in found.entries] == [True, False]


def test_layout_none_lists_what_it_could_not_use(tmp_path):
    tiny(tmp_path / "extra" / "images" / "a.jpg")
    (tmp_path / "notes.txt").write_text("x")
    found = di.discover_yolo_layout(str(tmp_path))
    assert found.layout == "none" and found.entries == []
    assert found.unrecognized == [os.path.join("extra", "images")]


def test_layout_ambiguous_split_folders_are_rejected(tmp_path):
    tiny(tmp_path / "valid" / "images" / "a.jpg")
    tiny(tmp_path / "val" / "images" / "b.jpg")
    with pytest.raises(ValueError, match="ambiguous"):
        di.discover_yolo_layout(str(tmp_path))


# --------------------------------------------------------------------------- round 3: families, oversize groups, mixed groups


def named(source, name, k, photo=None):
    return fake(source, "train", name, k if photo is None else photo)


FAMILY = (("*", r"^xemay", "xemay"),)


def test_a_family_rule_makes_the_whole_family_one_group_without_dropping_anything():
    items = [named("A", f"xemay{k}_jpg.rf.aa{k:02x}.jpg", k) for k in range(6)]          # unrelated pixels, one camera
    items += [named("A", f"other{k}.jpg", 100 + k) for k in range(4)]
    items += [named("B", f"xemayb{k}.jpg", 200 + k) for k in range(3)]                   # another source: its own family
    g = di.build_groups(items, di.IntegrityConfig(orb_link=False, family_rules=FAMILY))
    a_fam = {g.group_of[i] for i in range(6)}
    b_fam = {g.group_of[i] for i in range(10, 13)}
    assert len(a_fam) == 1 and len(b_fam) == 1 and a_fam != b_fam
    assert len({g.group_of[i] for i in range(6, 10)}) == 4                                # the rest is untouched
    assert all(g.keep) and g.stats["families"] == {"A:xemay": 6, "B:xemay": 3}
    off = di.build_groups(items, di.IntegrityConfig(orb_link=False))
    assert len({off.group_of[i] for i in range(6)}) > 1 and off.stats["families"] == {}


def test_family_rule_scoped_to_a_source_and_first_match_wins():
    items = [named("A", f"cam{k}.jpg", k) for k in range(3)] + [named("B", f"cam{k}.jpg", 50 + k) for k in range(3)]
    rules = (("A", r"^cam", "first"), ("*", r"^cam", "second"))
    g = di.build_groups(items, di.IntegrityConfig(orb_link=False, family_rules=rules))
    assert g.stats["families"] == {"A:first": 3, "B:second": 3}
    assert g.group_of[0] == g.group_of[2] != g.group_of[3]


def test_a_named_family_group_splits_one_rule_into_many_families():
    rule = (("*", r"^(?P<family>IMG_\d+_MOV)-\d+", "video"),)
    items = [named("T", f"IMG_1295_MOV-{k:04d}_jpg.rf.aa11.jpg", k) for k in range(4)]
    items += [named("T", f"IMG_8181_MOV-{k:04d}_jpg.rf.bb22.jpg", 50 + k) for k in range(3)]
    items += [named("T", "IMG_5000.jpg", 99)]
    g = di.build_groups(items, di.IntegrityConfig(orb_link=False, family_rules=rule))
    assert g.stats["families"] == {"T:video:IMG_1295_MOV": 4, "T:video:IMG_8181_MOV": 3}
    assert len({g.group_of[i] for i in range(4)}) == 1 and len({g.group_of[i] for i in range(4, 7)}) == 1
    assert g.group_of[0] != g.group_of[4] != g.group_of[7]


def test_family_rules_are_case_insensitive_and_invalid_patterns_are_rejected():
    items = [named("A", f"XeMay{k}.jpg", k) for k in range(3)]
    g = di.build_groups(items, di.IntegrityConfig(orb_link=False, family_rules=FAMILY))
    assert len({g.group_of[i] for i in range(3)}) == 1
    with pytest.raises(ValueError, match="family rule"):
        di.build_groups(items, di.IntegrityConfig(orb_link=False, family_rules=(("*", "([", "bad"),)))


def test_family_members_are_left_out_of_the_orb_stage():
    items = [named("A", f"xemay{k}.jpg", k) for k in range(5)] + [named("A", f"o{k}.jpg", 40 + k) for k in range(3)]
    on = di.build_groups(items, di.IntegrityConfig(family_rules=FAMILY))
    assert on.stats["orb"]["images"] == 3  # only the non-family images are described


def test_parse_family_rule():
    assert di.parse_family_rule("xemay=^xemay") == ("*", "^xemay", "xemay")
    assert di.parse_family_rule("lpr4:cam=^cam\\d+") == ("lpr4", "^cam\\d+", "cam")
    assert di.parse_family_rule("all=.*", whole_source="cam1") == ("cam1", ".*", "all")
    for bad in ("nopattern", "=x", "a="):
        with pytest.raises(ValueError):
            di.parse_family_rule(bad)


def test_oversize_groups_go_whole_to_train_and_are_reported():
    items = [named("S", f"big{k}.jpg", 7, ) for k in range(12)]                          # one 12-image group (identical hashes)
    items += [named("S", f"s{k}.jpg", 100 + k) for k in range(60)]
    cfg = di.IntegrityConfig(orb_link=False)
    g = di.build_groups(items, cfg)
    for seed in range(8):
        out = di.assign_splits(items, g, "resplit", (0.5, 0.3, 0.2), seed, max_group_size=10)
        assert {out[i] for i in range(12)} == {"train"}
    free = {di.assign_splits(items, g, "resplit", (0.5, 0.3, 0.2), seed)[0] for seed in range(8)}
    assert free != {"train"}  # without the threshold the group lands wherever the deficits say
    rep = di.oversize_report(items, g, 10)
    assert rep["groups"] == 1 and rep["images"] == 12 and rep["threshold"] == 10 and rep["largest"] == [12]
    assert di.oversize_report(items, g, 0)["groups"] == 0 and di.oversize_report(items, g, None)["groups"] == 0


def test_oversize_groups_never_break_and_count_towards_train():
    items = [named("S", f"big{k}.jpg", 7) for k in range(30)] + [named("S", f"s{k}.jpg", 100 + k) for k in range(70)]
    g = di.build_groups(items, di.IntegrityConfig(orb_link=False))
    out = di.assign_splits(items, g, "resplit", (0.6, 0.2, 0.2), 1, max_group_size=20)
    assert {out[i] for i in range(30)} == {"train"}
    counts = Counter(out.values())
    assert counts["train"] >= 30 and counts["valid"] > 0 and counts["test"] > 0  # the rest is still split
    leak = di.leakage_report(items, out, di.IntegrityConfig(orb_link=False))
    assert all(r["any"] == 0 for r in leak.values())


def test_find_label_conflicts_at_group_level_finds_mixed_groups():
    a, b, c = fake("S", "x", "a.jpg", 1), fake("S", "x", "b.jpg", 2), fake("S", "x", "c.jpg", 3)
    b.phash = a.phash ^ 0b11  # close hash, unrelated pixels: grouped, but not the "same photo"
    g = di.build_groups([a, b, c], di.IntegrityConfig(orb_link=False))
    labels = {0: "open", 1: "closed", 2: "open"}
    assert di.find_label_conflicts([a, b, c], g, lambda i: labels[i]) == []                 # photo level: no conflict
    mixed = di.find_label_conflicts([a, b, c], g, lambda i: labels[i], level="group")
    assert [m["members"] for m in mixed] == [[0, 1]] and mixed[0]["labels"] == ["closed", "open"]
    with pytest.raises(ValueError):
        di.find_label_conflicts([a], g, lambda i: 0, level="nope")


# --------------------------------------------------------------------------- ORB vote counting (memory-lean implementation)


def test_code_dtype_and_sorted_counts_and_lookup():
    assert di._code_dtype(65535) == np.uint32 and di._code_dtype(65536) == np.int64
    uniq, counts = di._sorted_counts([np.array([5, 3, 3], np.uint32), np.array([5, 9], np.uint32)], np.uint32)
    assert uniq.tolist() == [3, 5, 9] and counts.tolist() == [2, 2, 1]
    assert di._lookup(uniq, counts, np.array([3, 4, 9, 100], np.uint32)).tolist() == [2, 0, 1, 0]
    empty_u, empty_c = di._sorted_counts([], np.uint32)
    assert len(empty_u) == 0 and di._lookup(empty_u, empty_c, np.array([1], np.uint32)).tolist() == [0]


def test_orb_candidates_agree_with_a_brute_force_vote_count():
    rng = np.random.default_rng(5)
    base = rng.integers(0, 256, (40, 32), dtype=np.uint8)
    noisy = base.copy()
    noisy[:, 0] ^= rng.integers(0, 2, 40, dtype=np.uint8)          # some bytes differ, most keys survive
    flipped_src = rng.integers(0, 256, (40, 32), dtype=np.uint8)   # descriptors of image 0's mirror (made-up)
    mats = [  # (orig descriptors, mirror descriptors) per image
        (base, flipped_src),
        (noisy, rng.integers(0, 256, (40, 32), dtype=np.uint8)),          # image 1: near copy of 0 (direct)
        (flipped_src.copy(), rng.integers(0, 256, (40, 32), dtype=np.uint8)),  # image 2: its original is image 0's mirror
        (rng.integers(0, 256, (40, 32), dtype=np.uint8), rng.integers(0, 256, (40, 32), dtype=np.uint8)),
    ]
    descs = [(8, 8, o, np.zeros((len(o), 2), np.float32), f, np.zeros((len(f), 2), np.float32)) for o, f in mats]
    n = len(descs)
    got = {(i, j): (mirrored, votes) for i, j, mirrored, votes in di._orb_candidates(descs, n, 1, 10, lambda a, b: False)}

    rng_tables = np.random.default_rng(di._ORB_SEED)
    expected = {}
    for _ in range(di._ORB_TABLES):
        cols = np.sort(rng_tables.choice(32, 3, replace=False))
        buckets = {}
        for img, (o, f) in enumerate(mats):
            for flag, m in ((0, o), (1, f)):
                for row in m:
                    key = (int(row[cols[0]]) << 16) | (int(row[cols[1]]) << 8) | int(row[cols[2]])
                    buckets.setdefault(key, []).append((img, flag))
        for members in buckets.values():
            if not 2 <= len(members) <= di._ORB_RUN_CAP:
                continue
            for x in range(len(members)):
                for y in range(x + 1, len(members)):
                    (ia, fa), (ib, fb) = members[x], members[y]
                    if ia != ib:
                        pair = (min(ia, ib), max(ia, ib))
                        d, m_ = expected.get(pair, (0, 0))
                        expected[pair] = (d + (fa == fb), m_ + (fa != fb))
    assert {k: (v[1] > v[0], v[0] + v[1]) for k, v in expected.items()} == got
    assert got[(0, 1)] == (False, got[(0, 1)][1]) and got[(0, 1)][1] > 20  # near copy: direct votes
    assert got[(0, 2)][0] is True  # image 2 is the mirror of image 0
