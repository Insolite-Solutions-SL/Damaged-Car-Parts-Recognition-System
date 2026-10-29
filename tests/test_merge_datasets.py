"""merge_datasets: no leakage, deterministic, damage-only classes, safe output directory."""

import csv
import hashlib
import json
import os

import numpy as np
import pytest
import yaml
from PIL import ImageEnhance

import dataset_integrity as di
import datasetProcessorTool as dpt
from synth import label_files, photo, read_rows, variant, write_data_yaml, write_item

CARDD = ["dent", "scratch", "crack", "glass shatter", "lamp broken", "tire flat"]
RF = ["mirror", "door", "dent", "scratch", "crack"]
SPLITS = ("train", "valid", "test")
COPIES = [(1, "stretch", "test"), (2, "mirror", "valid"), (3, "stretch+mirror", "test"),
          (17, "stretch", "train"), (18, "mirror", "train"), (21, "stretch", "train")]


def hexname(k, tag):
    return f"{k:06d}_jpg.rf.{tag}.jpg"


@pytest.fixture
def sources(tmp_path):
    a, b = tmp_path / "srcA", tmp_path / "srcB"
    write_data_yaml(a, CARDD)
    write_data_yaml(b, RF)
    for k in range(1, 25):
        split = "train" if k <= 16 else "valid" if k <= 20 else "test"
        cls = (0, 1, 4)[k % 3]  # dent, scratch, lamp broken
        write_item(a, split, f"{k:06d}.jpg", photo(100 + k), [f"{cls} 0.5 0.5 0.4 0.4"])
    # srcB: copies of srcA photos (stretched / mirrored), deliberately in another split
    for k, kind, split in COPIES:
        write_item(b, split, hexname(k, "ab12"), variant(photo(100 + k), kind), ["2 0.5 0.5 0.4 0.4"])
    # srcB: own photos; some have an augmentation in another split
    for n in range(8):
        base = photo(300 + n)
        split = SPLITS[n % 3]
        lines = {0: ["2 0.5 0.5 0.4 0.4"], 1: ["3 0.4 0.4 0.3 0.3"], 2: ["0 0.5 0.5 0.4 0.4"],
                 3: ["1 0.5 0.5 0.4 0.4", "4 0.5 0.5 0.1 0.1"]}[n % 4]
        if n == 4:  # a mixed box + polygon file
            lines = ["2 0.5 0.5 0.4 0.4", "3 0.1 0.1 0.3 0.1 0.3 0.4 0.1 0.4"]
        write_item(b, split, f"uniq{n:02d}_jpg.rf.aa11.jpg", base, lines)
        if n < 3:
            aug = ImageEnhance.Brightness(base).enhance(1.15)
            write_item(b, "test", f"uniq{n:02d}_jpg.rf.bb22.jpg", aug, lines)
    return str(a), str(b)


def run(sources, out, **kw):
    mapping, targets = dpt.load_mapping_config(dpt.DEFAULT_CONFIG_PATH)
    kw.setdefault("source_names", ["cardd", "rf46"])
    kw.setdefault("integrity", di.IntegrityConfig(seed=7))
    return dpt.merge_datasets(list(sources), str(out), mapping, targets, None, True, **kw)


def tree_hashes(root):
    out = {}
    for dirpath, _, files in os.walk(root):
        for f in files:
            p = os.path.join(dirpath, f)
            out[os.path.relpath(p, root)] = hashlib.md5(open(p, "rb").read()).hexdigest()
    return out


def output_images(out):
    return {s: sorted(os.listdir(os.path.join(out, s, "images"))) for s in SPLITS}


def report_of(out):
    with open(os.path.join(out, "integrity_report.json")) as fh:
        return json.load(fh)


def independent_leakage(out):
    """Pairwise near-duplicate check across splits, written without the module's grouping."""
    fps = {}
    for s in SPLITS:
        for name in output_images(out)[s]:
            fps[(s, name)] = di.fingerprint_image(os.path.join(out, s, "images", name))
    keys = sorted(fps)
    bad = 0
    for i, ka in enumerate(keys):
        for kb in keys[i + 1:]:
            if ka[0] == kb[0]:
                continue
            fa, fb = fps[ka], fps[kb]
            direct = di.hamming(fa["phash"], fb["phash"]) <= 4 and float(fa["thumb"] @ fb["thumb"]) >= 0.9
            mirror = di.hamming(fa["phash"], fb["phash_mirror"]) <= 4 and float(
                fa["thumb"] @ fb["thumb"].reshape(32, 32)[:, ::-1].reshape(-1)) >= 0.9
            bad += direct or mirror
    return bad


def test_no_leakage_and_cross_source_copies_dropped(sources, tmp_path):
    out = tmp_path / "out"
    stats = run(sources, out)
    rep = report_of(out)
    assert independent_leakage(str(out)) == 0
    assert all(r["any"] == 0 for r in rep["leakage"].values())
    assert rep["dedup"]["dropped_by_source"] == {"rf46": len(COPIES)}
    assert stats["total_images"] == sum(rep["split_counts"].values())
    names = [n for lst in output_images(str(out)).values() for n in lst]
    assert not any(n.startswith("rf46__") and n.split("__", 1)[1].startswith(tuple(f"{k:06d}" for k, _, _ in COPIES)) for n in names)
    # all 24 CarDD images survive
    assert sum(n.startswith("cardd__") for n in names) == 24


def test_augmentations_of_one_photo_share_a_split(sources, tmp_path):
    out = tmp_path / "out"
    run(sources, out)
    where = {}
    for s, lst in output_images(str(out)).items():
        for n in lst:
            where.setdefault(n.split("__", 1)[1].split("_jpg.rf.")[0], set()).add(s)
    for n in range(3):
        assert len(where[f"uniq{n:02d}"]) == 1


def test_two_runs_with_the_same_seed_are_byte_identical(sources, tmp_path):
    run(sources, tmp_path / "one")
    run(sources, tmp_path / "two")
    for rel in ("splits/train.txt", "splits/valid.txt", "splits/test.txt", "manifest.csv"):
        assert (tmp_path / "one" / rel).read_bytes() == (tmp_path / "two" / rel).read_bytes(), rel
    run(sources, tmp_path / "other", integrity=di.IntegrityConfig(seed=8))
    assert (tmp_path / "one" / "splits/train.txt").read_bytes() != (tmp_path / "other" / "splits/train.txt").read_bytes()


def test_intact_parts_never_become_damage_and_class_flow_is_reported(sources, tmp_path):
    out = tmp_path / "out"
    run(sources, out)
    rep = report_of(out)
    flow = {(r["source"], r["source_class"]): r["target"] for r in rep["class_flow"]}
    assert flow[("rf46", "mirror")] is None and flow[("rf46", "door")] is None and flow[("rf46", "crack")] is None
    assert flow[("cardd", "dent")] == "dent" and flow[("rf46", "scratch")] == "dent"
    assert flow[("cardd", "lamp broken")] == "damaged headlight"
    hist = {}
    for split_hist in rep["class_hist"].values():
        for cls, n in split_hist.items():
            hist[cls] = hist.get(cls, 0) + n
    assert "damaged mirror" not in hist and "damaged door" not in hist
    n_boxes = sum(len(read_rows(p)) for p in label_files(str(out)))
    assert n_boxes == sum(hist.values())


def test_labels_are_clean_boxes_including_the_mixed_file(sources, tmp_path):
    out = tmp_path / "out"
    run(sources, out)
    rep = report_of(out)
    assert rep["labels"]["mixed_files"] >= 1 and rep["labels"]["polygon_converted"] >= 1
    for p in label_files(str(out)):
        assert all(len(r) == 5 for r in read_rows(p)), p
    mixed = [p for p in label_files(str(out)) if os.path.basename(p).startswith("rf46__uniq04")]
    rows = read_rows(mixed[0])
    assert len(rows) == 2 and {r[0] for r in rows} == {"4"}  # both are 'dent' boxes


def test_emptied_images_are_kept_as_background_by_default(sources, tmp_path):
    out_keep, out_drop = tmp_path / "keep", tmp_path / "drop"
    run(sources, out_keep)
    run(sources, out_drop, keep_emptied=False)
    keep, drop = report_of(out_keep), report_of(out_drop)
    assert keep["emptied_by_mapping"] > 0 and sum(keep["images_without_boxes"].values()) >= keep["emptied_by_mapping"] - 1
    assert sum(drop["split_counts"].values()) < sum(keep["split_counts"].values())
    assert sum(drop["images_without_boxes"].values()) == 0
    statuses = {row["status"] for row in csv.DictReader(open(out_drop / "manifest.csv"))}
    assert "dropped_emptied" in statuses


def test_inputs_are_never_modified(sources, tmp_path):
    before = [tree_hashes(s) for s in sources]
    run(sources, tmp_path / "out")
    assert [tree_hashes(s) for s in sources] == before


def test_data_yaml_and_split_files(sources, tmp_path):
    out = tmp_path / "out"
    run(sources, out)
    data = yaml.safe_load((out / "data.yaml").read_text())
    assert data["path"] == str(out.resolve()) or data["path"] == os.path.abspath(out)
    assert data["names"] == dpt.load_mapping_config(dpt.DEFAULT_CONFIG_PATH)[1] and data["nc"] == 8
    assert (data["train"], data["val"], data["test"]) == ("train/images", "valid/images", "test/images")
    listed = {s: (out / "splits" / f"{s}.txt").read_text().split() for s in SPLITS}
    assert listed["train"] == sorted(f"train/images/{n}" for n in output_images(str(out))["train"])
    manifest = list(csv.DictReader(open(out / "manifest.csv")))
    assert {r["status"] for r in manifest} == {"kept", "dropped_dup"}
    assert len([r for r in manifest if r["status"] == "kept"]) == sum(len(v) for v in listed.values())


def test_output_dir_guards(sources, tmp_path):
    a, b = sources
    with pytest.raises(ValueError, match="overlaps"):
        run(sources, os.path.join(a, "merged"))
    with pytest.raises(ValueError, match="overlaps"):
        run(sources, os.path.dirname(a))
    out = tmp_path / "out"
    out.mkdir()
    (out / "keep.txt").write_text("precious")
    with pytest.raises(ValueError, match="not empty"):
        run(sources, out)
    with pytest.raises(ValueError, match="not generated"):
        run(sources, out, overwrite=True)
    assert (out / "keep.txt").read_text() == "precious" and not (out / "train").exists()
    fresh = tmp_path / "fresh"
    run(sources, fresh)
    (fresh / "stray.txt").write_text("mine")
    stale = fresh / "train" / "images" / "stale.jpg"
    stale.write_bytes(b"old")
    run(sources, fresh, overwrite=True)
    assert (fresh / "stray.txt").exists() and not stale.exists()
    assert tree_hashes(str(fresh))["manifest.csv"] == tree_hashes(str(tmp_path / "fresh"))["manifest.csv"]


def test_unknown_class_is_an_error_listing_every_name_and_writes_nothing(sources, tmp_path):
    a, b = sources
    c = tmp_path / "srcC"
    write_data_yaml(c, ["dent", "spoiler", "alien"])
    write_item(str(c), "train", "z.jpg", photo(999), ["0 0.5 0.5 0.2 0.2"])
    out = tmp_path / "out"
    with pytest.raises(ValueError) as exc:
        run([a, b, str(c)], out, source_names=["cardd", "rf46", "extra"])
    assert "spoiler" in str(exc.value) and "alien" in str(exc.value)
    assert not out.exists()
    run([a, b, str(c)], out, source_names=["cardd", "rf46", "extra"], allow_unmapped=True)
    assert report_of(out)["split_counts"]


def test_cli_unknown_class_exits_non_zero_and_writes_nothing(sources, tmp_path, capsys):
    a, b = sources
    c = tmp_path / "srcC"
    write_data_yaml(c, ["spoiler"])
    write_item(str(c), "train", "z.jpg", photo(999), ["0 0.5 0.5 0.2 0.2"])
    out = tmp_path / "out"
    argv = ["--merge-datasets", "--input-dirs", a, b, str(c), "--output-dir", str(out), "--use-remapping", "--workers", "0"]
    with pytest.raises(SystemExit) as exc:
        dpt.main(argv)
    assert exc.value.code != 0 and not out.exists()
    assert "spoiler" in capsys.readouterr().err
    dpt.main(argv + ["--allow-unmapped", "--source-names", "cardd", "rf46", "extra", "--seed", "3", "--drop-emptied"])
    assert report_of(out)["params"]["seed"] == 3


def test_cli_decision_flag_changes_the_taxonomy(sources, tmp_path):
    a, b = sources
    out = tmp_path / "out"
    dpt.main(["--merge-datasets", "--input-dirs", a, b, "--output-dir", str(out), "--use-remapping",
              "--decision", "scratch=drop", "--damage-drop", "background", "--source-names", "cardd", "rf46", "--workers", "0"])
    flow = {(r["source"], r["source_class"]): r["target"] for r in report_of(out)["class_flow"]}
    assert flow[("rf46", "scratch")] is None and flow[("cardd", "dent")] == "dent"
    assert report_of(out)["params"]["decisions"] == {"scratch": "drop"}


def test_preserve_mode_keeps_source_splits_and_train_wins(sources, tmp_path):
    out = tmp_path / "out"
    run(sources, out, integrity=di.IntegrityConfig(split_mode="preserve"))
    where = {}
    for s, lst in output_images(str(out)).items():
        for n in lst:
            where[n] = s
    assert where["cardd__000001.jpg"] == "train" and where["cardd__000018.jpg"] == "valid"
    # uniq00 is in train (original) and test (augmentation): train wins for both
    assert where["rf46__uniq00_jpg.rf.aa11.jpg"] == where["rf46__uniq00_jpg.rf.bb22.jpg"] == "train"
    assert all(r["any"] == 0 for r in report_of(out)["leakage"].values())


def test_remapping_is_required_when_class_names_differ(sources, tmp_path):
    with pytest.raises(ValueError, match="use-remapping"):
        dpt.merge_datasets(list(sources), str(tmp_path / "out"), None, None, None, False, source_names=["a", "b"])
    assert not (tmp_path / "out").exists()


def test_source_names_must_be_unique(sources, tmp_path):
    with pytest.raises(ValueError, match="unique"):
        run(sources, tmp_path / "out", source_names=["same", "same"])
    with pytest.raises(ValueError, match="one name per"):
        run(sources, tmp_path / "out", source_names=["only-one"])


# ------------------------------------------------------------------ round 2: ORB links, layouts, empty sources

from synth import crop_zoom, rich_photo  # noqa: E402


def two_sources(tmp_path, a_split_dir="valid"):
    a, b = tmp_path / "A", tmp_path / "B"
    write_data_yaml(a, CARDD)
    write_data_yaml(b, CARDD)
    for k in range(6):
        write_item(a, "train", f"a{k}.jpg", photo(40 + k), ["0 0.5 0.5 0.4 0.4"])
    for k in range(4):
        write_item(b, "train", f"b{k}.jpg", photo(70 + k), ["1 0.5 0.5 0.4 0.4"])
    return str(a), str(b)


def test_orb_links_keep_a_crop_with_its_original_split(tmp_path):
    a, b = two_sources(tmp_path)
    base = rich_photo(1)
    write_item(a, "train", "scene.jpg", base, ["0 0.5 0.5 0.4 0.4"])
    write_item(b, "test", "scene_crop.jpg", crop_zoom(base), ["0 0.5 0.5 0.4 0.4"])  # other source, other split
    for k in range(3):
        write_item(b, "test", f"t{k}.jpg", rich_photo(50 + k), ["0 0.5 0.5 0.4 0.4"])

    def where(out):
        found = {}
        for s in SPLITS:
            for name in os.listdir(os.path.join(out, s, "images")):
                found[name] = s
        return found

    on = tmp_path / "on"
    run((a, b), on, integrity=di.IntegrityConfig(split_mode="preserve"))
    off = tmp_path / "off"
    run((a, b), off, integrity=di.IntegrityConfig(split_mode="preserve", orb_link=False))
    assert where(str(on))["cardd__scene.jpg"] == where(str(on))["rf46__scene_crop.jpg"] == "train"
    assert where(str(off))["rf46__scene_crop.jpg"] == "test"  # the hash links alone keep it in test: a leak
    rep = report_of(str(on))
    assert rep["params"]["orb_link"] is True and "orb" in rep["groups"]
    assert rep["groups"]["orb"]["linked"] >= 1
    assert report_of(str(off))["groups"]["orb"] == {"enabled": False}
    # ORB links never drop anything
    assert rep["dedup"]["dropped_total"] == report_of(str(off))["dedup"]["dropped_total"]


def test_cli_no_orb_link_flag(tmp_path):
    a, b = two_sources(tmp_path)
    out = tmp_path / "out"
    dpt.main(["--merge-datasets", "--input-dirs", a, b, "--output-dir", str(out), "--use-remapping", "--no-orb-link",
              "--source-names", "x", "y", "--workers", "0"])
    assert report_of(str(out))["params"]["orb_link"] is False


def test_val_inverted_and_flat_layouts_are_read(tmp_path):
    a, b = tmp_path / "A", tmp_path / "B"
    write_data_yaml(a, CARDD)
    write_item(a, "train", "a0.jpg", photo(1), ["0 0.5 0.5 0.4 0.4"])
    write_item(a, "val", "a1.jpg", photo(2), ["0 0.5 0.5 0.4 0.4"])          # "val" instead of "valid"
    write_data_yaml(b, CARDD)
    for k in range(3):                                                         # inverted: images/<split>
        img_dir, lbl_dir = b / "images" / ("train" if k else "val"), b / "labels" / ("train" if k else "val")
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        photo(10 + k).convert("RGB").save(img_dir / f"b{k}.jpg")
        (lbl_dir / f"b{k}.txt").write_text("1 0.5 0.5 0.4 0.4\n")
    c = tmp_path / "C"
    write_data_yaml(c, CARDD)                                                  # flat: images/ + labels/
    (c / "images").mkdir()
    (c / "labels").mkdir()
    for k in range(4):
        photo(20 + k).convert("RGB").save(c / "images" / f"c{k}.jpg")
        (c / "labels" / f"c{k}.txt").write_text("0 0.5 0.5 0.4 0.4\n")
    out = tmp_path / "out"
    rep_stats = run((str(a), str(b), str(c)), out, source_names=["a", "b", "c"], integrity=di.IntegrityConfig(seed=1, orb_link=False))
    rep = report_of(str(out))
    assert {k: v["layout"] for k, v in rep["inputs"].items()} == {"a": "standard", "b": "inverted", "c": "flat"}
    assert {k: v["images"] for k, v in rep["inputs"].items()} == {"a": 2, "b": 3, "c": 4}
    assert rep_stats["total_images"] == 9


def test_a_source_that_contributes_no_images_is_an_error(tmp_path, capsys):
    a, b = two_sources(tmp_path)
    empty = tmp_path / "empty"
    write_data_yaml(empty, CARDD)
    write_item(str(empty), "extra", "z.jpg", photo(5), ["0 0.5 0.5 0.4 0.4"])  # a folder that is not a split
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="contributes 0 images") as exc:
        run((a, b, str(empty)), out, source_names=["a", "b", "empty"])
    assert "empty" in str(exc.value) and "extra" in str(exc.value)
    assert not out.exists()
    argv = ["--merge-datasets", "--input-dirs", a, b, str(empty), "--output-dir", str(out), "--use-remapping", "--workers", "0"]
    with pytest.raises(SystemExit) as sysexit:
        dpt.main(argv)
    assert sysexit.value.code != 0 and "contributes 0 images" in capsys.readouterr().err and not out.exists()


def test_a_source_whose_images_have_no_labels_names_the_reason(tmp_path):
    a, b = two_sources(tmp_path)
    nolabel = tmp_path / "nolabel"
    write_data_yaml(nolabel, CARDD)
    write_item(str(nolabel), "train", "z.jpg", photo(5), [], with_label=False)
    with pytest.raises(ValueError, match="include-unlabeled"):
        run((a, b, str(nolabel)), tmp_path / "out", source_names=["a", "b", "n"])
    run((a, b, str(nolabel)), tmp_path / "ok", source_names=["a", "b", "n"], include_unlabeled=True)


# ------------------------------------------------------------------ round 2: dropped damage class drops the image


@pytest.fixture
def crack_sources(tmp_path):
    """CarDD-style source with crack images, and an RF-style source holding a copy of one of them."""
    a, b = tmp_path / "cardd", tmp_path / "rf"
    write_data_yaml(a, CARDD)
    write_data_yaml(b, RF)
    write_item(a, "train", "d0.jpg", photo(1), ["0 0.5 0.5 0.4 0.4"])                       # dent only
    write_item(a, "train", "c0.jpg", photo(2), ["2 0.5 0.5 0.4 0.4"])                       # crack only
    write_item(a, "train", "c1.jpg", photo(3), ["0 0.3 0.3 0.2 0.2", "2 0.7 0.7 0.2 0.2"])  # dent + crack
    write_item(a, "train", "d1.jpg", photo(4), ["1 0.5 0.5 0.4 0.4"])                       # scratch only
    write_item(b, "train", "m0.jpg", photo(5), ["0 0.5 0.5 0.4 0.4"])                       # intact mirror only
    write_item(b, "train", "m1.jpg", photo(6), ["1 0.5 0.5 0.4 0.4"])                       # intact door only
    write_item(b, "valid", "c0_jpg.rf.ab12.jpg", photo(2), ["4 0.5 0.5 0.4 0.4"])           # copy of c0, labelled "crack" in RF
    write_item(b, "valid", "c1_jpg.rf.ab12.jpg", photo(3), ["2 0.5 0.5 0.4 0.4"])           # copy of c1; RF only labelled the dent
    write_item(b, "valid", "x0_jpg.rf.cd34.jpg", photo(7), ["4 0.5 0.5 0.4 0.4"])           # crack, no copy elsewhere
    return str(a), str(b)


def names_in(out):
    return sorted(n for s in SPLITS for n in os.listdir(os.path.join(out, s, "images")))


def test_images_that_contained_a_dropped_damage_class_are_dropped_by_default(crack_sources, tmp_path):
    out = tmp_path / "out"
    run(crack_sources, out, source_names=["cardd", "rf"], drop_image_classes={"crack"})
    kept = names_in(str(out))
    assert kept == ["cardd__d0.jpg", "cardd__d1.jpg", "rf__m0.jpg", "rf__m1.jpg"]  # intact-only stay as background
    rep = report_of(out)
    dd = rep["damage_drop"]
    assert dd["policy"] == "drop_image" and dd["classes"] == ["crack"]
    assert dd["images_dropped"] == 3
    assert dd["by_class"] == {"crack": 3}  # c0, c1 and x0 are the kept-candidate images that contained it
    assert dd["background_only"] == 2 and dd["with_other_boxes"] == 1  # c0 and x0 would be backgrounds; c1 has a dent
    status = {r["source_path"].split("/")[-1]: r["status"] for r in csv.DictReader(open(out / "manifest.csv"))}
    assert status["c0.jpg"] == "dropped_damage_class" and status["c0_jpg.rf.ab12.jpg"] == "dropped_dup"
    assert rep["emptied_by_mapping"] == 2  # the intact-only images remain, counted as before


def test_a_copy_of_a_flagged_photo_is_dropped_too(crack_sources, tmp_path):
    """c1 has a crack in CarDD; RF only labelled the dent of its copy. Neither copy may survive."""
    out = tmp_path / "out"
    run(crack_sources, out, source_names=["cardd", "rf"], drop_image_classes={"crack"}, integrity=di.IntegrityConfig(seed=7, source_priority=["rf", "cardd"]))
    assert all("c1" not in n and "c0" not in n for n in names_in(str(out)))


def test_without_the_option_dropped_damage_images_stay_as_background(crack_sources, tmp_path):
    out = tmp_path / "out"
    run(crack_sources, out, source_names=["cardd", "rf"])
    assert "cardd__c0.jpg" in names_in(str(out)) and report_of(out)["damage_drop"]["policy"] == "background"


def test_cli_default_drops_the_images_and_the_flag_restores_the_old_behaviour(crack_sources, tmp_path):
    a, b = crack_sources
    base = ["--merge-datasets", "--input-dirs", a, b, "--use-remapping", "--source-names", "cardd", "rf", "--workers", "0", "--no-orb-link"]
    new, old = tmp_path / "new", tmp_path / "old"
    dpt.main(base + ["--output-dir", str(new)])
    dpt.main(base + ["--output-dir", str(old), "--damage-drop", "background"])
    assert "cardd__c0.jpg" not in names_in(str(new)) and report_of(new)["damage_drop"]["classes"] == ["crack"]
    assert "cardd__c0.jpg" in names_in(str(old)) and report_of(old)["damage_drop"]["policy"] == "background"
    # a taxonomy decision that drops another damage class extends the rule
    sc = tmp_path / "sc"
    dpt.main(base + ["--output-dir", str(sc), "--decision", "scratch=drop"])
    assert "cardd__d1.jpg" not in names_in(str(sc)) and set(report_of(sc)["damage_drop"]["classes"]) == {"crack", "scratch", "dent-or-scratch"}
    # keeping a class (crack -> dent) means nothing to drop
    kept = tmp_path / "kept"
    dpt.main(base + ["--output-dir", str(kept), "--decision", "body_crack=dent"])
    assert "cardd__c0.jpg" in names_in(str(kept)) and report_of(kept)["damage_drop"]["classes"] == []


# ------------------------------------------------------------------ round 3: camera families, oversize groups


@pytest.fixture
def camera_sources(tmp_path):
    """A fixed-camera family ('cam*', unrelated pixels, spread over the source splits) plus other photos."""
    a, b = tmp_path / "A", tmp_path / "B"
    write_data_yaml(a, CARDD)
    write_data_yaml(b, CARDD)
    for k in range(24):
        write_item(a, ("train", "valid", "test")[k % 3], f"cam{k:02d}.jpg", photo(300 + k), ["0 0.5 0.5 0.4 0.4"])
    for k in range(40):
        write_item(b, ("train", "valid", "test")[k % 3], f"other{k:02d}.jpg", photo(600 + k), ["1 0.5 0.5 0.4 0.4"])
    return str(a), str(b)


def where_split(out):
    return {n.split("__", 1)[1]: s for s in SPLITS for n in os.listdir(os.path.join(out, s, "images"))}


def test_a_family_rule_keeps_a_whole_camera_in_one_split_and_reports_it(camera_sources, tmp_path):
    cfg = di.IntegrityConfig(seed=3, orb_link=False, family_rules=(("*", r"^cam", "cam"),))
    out = tmp_path / "fam"
    run(camera_sources, out, source_names=["a", "b"], integrity=cfg)
    found = where_split(str(out))
    assert len({found[f"cam{k:02d}.jpg"] for k in range(24)}) == 1
    rep = report_of(out)
    assert rep["groups"]["families"] == {"a:cam": 24} and rep["params"]["family_rules"] == [["*", "^cam", "cam"]]
    free = tmp_path / "free"
    run(camera_sources, free, source_names=["a", "b"], integrity=di.IntegrityConfig(seed=3, orb_link=False))
    assert len({where_split(str(free))[f"cam{k:02d}.jpg"] for k in range(24)}) > 1  # spread without the rule


def test_oversize_groups_go_whole_to_train_and_are_reported(camera_sources, tmp_path):
    cfg = di.IntegrityConfig(seed=1, orb_link=False, family_rules=(("*", r"^cam", "cam"),), max_group_size=10)
    for seed in range(4):
        out = tmp_path / f"o{seed}"
        run(camera_sources, out, source_names=["a", "b"], integrity=dataclasses_replace(cfg, seed=seed))
        assert {where_split(str(out))[f"cam{k:02d}.jpg"] for k in range(24)} == {"train"}
    rep = report_of(tmp_path / "o0")
    assert rep["groups"]["oversize"]["groups"] == 1 and rep["groups"]["oversize"]["images"] == 24
    assert all(r["any"] == 0 for r in rep["leakage"].values())


def dataclasses_replace(cfg, **kw):
    import dataclasses
    return dataclasses.replace(cfg, **kw)


def test_cli_family_and_single_group_source_flags(camera_sources, tmp_path):
    a, b = camera_sources
    base = ["--merge-datasets", "--input-dirs", a, b, "--use-remapping", "--source-names", "a", "b", "--workers", "0",
            "--no-orb-link", "--seed", "2"]
    out = tmp_path / "fam"
    dpt.main(base + ["--output-dir", str(out), "--family", "cam=^cam"])
    assert report_of(out)["groups"]["families"] == {"a:cam": 24}
    whole = tmp_path / "whole"
    dpt.main(base + ["--output-dir", str(whole), "--single-group-source", "a"])
    assert len(set(v for k, v in where_split(str(whole)).items() if k.startswith("cam"))) == 1
    assert report_of(whole)["groups"]["families"] == {"a:source": 24}


def test_a_family_rule_for_an_unknown_source_is_an_error(camera_sources, tmp_path):
    cfg = di.IntegrityConfig(orb_link=False, family_rules=(("typo", ".*", "all"),))
    with pytest.raises(ValueError, match="unknown source"):
        run(camera_sources, tmp_path / "out", source_names=["a", "b"], integrity=cfg)
    assert not (tmp_path / "out").exists()
    with pytest.raises(SystemExit):
        dpt.main(["--merge-datasets", "--input-dirs", *camera_sources, "--output-dir", str(tmp_path / "o2"), "--use-remapping",
                  "--family", "broken"])


def test_unrecognised_image_folders_are_warned_about(tmp_path, capsys):
    a, b = two_sources(tmp_path)
    write_item(a, "holdout", "z.jpg", photo(5), ["0 0.5 0.5 0.4 0.4"])  # looks like a split, is not one
    run((a, b), tmp_path / "out", source_names=["a", "b"])
    assert "holdout" in capsys.readouterr().out
    assert report_of(tmp_path / "out")["inputs"]["a"]["unrecognized_dirs"] == [os.path.join("holdout", "images")]
