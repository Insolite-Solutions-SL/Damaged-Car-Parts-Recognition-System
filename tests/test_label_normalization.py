"""Polygon / mixed YOLO label lines must never reach a training set unconverted."""

import os

import numpy as np
import pytest
import yaml

import datasetProcessorTool as dpt
from synth import MIXED_LINES, label_files, photo, read_rows, write_data_yaml, write_item

TARGETS = [
    "damaged door", "damaged window", "damaged headlight", "damaged mirror",
    "dent", "damaged hood", "damaged bumper", "damaged wind shield",
]
SRC_NAMES = ["dent", "scratch", "crack", "glass shatter", "lamp broken", "tire flat"]
MAPPING = {"dent": "dent", "scratch": "dent", "lamp broken": "damaged headlight"}
# intended boxes of MIXED_LINES after mapping (dent -> 4, lamp broken -> 2)
EXPECTED_MAPPED = np.array([[4, 0.634, 0.46, 0.723, 0.92], [2, 0.2, 0.25, 0.2, 0.3]])
EXPECTED_IDENTITY = np.array([[0, 0.634, 0.46, 0.723, 0.92], [4, 0.2, 0.25, 0.2, 0.3]])


def parsed_by_ultralytics(img_path, lbl_path, nc=8):
    """What the YOLO trainer really reads from this label file."""
    verify = pytest.importorskip("ultralytics.data.utils").verify_image_label
    res = verify((img_path, lbl_path, "", False, nc, 0, 0, False))
    return res[1]


def assert_boxes(actual, expected):
    assert actual is not None, "ultralytics rejected the label file"
    actual = np.asarray(actual, dtype=float).reshape(-1, 5)
    assert len(actual) == len(expected)
    for row in expected:
        assert np.abs(actual - row).max(axis=1).min() < 1e-3, (actual, row)


def only_boxes(path):
    rows = read_rows(path)
    assert rows and all(len(r) == 5 for r in rows), rows
    return rows


# ------------------------------------------------------------------ the helper


def test_remap_label_lines_converts_polygons_and_counts():
    stats = dpt.new_label_stats()
    lines = MIXED_LINES + ["1 0.5 0.5 0.2 0.2", "2 0.1 0.2 0.3 0.4 0.5", "3 0.5 0.5 0 0.2", "9 0.5 0.5 0.1 0.1"]
    out = dpt.remap_label_lines(lines, SRC_NAMES, MAPPING, TARGETS, stats)
    # scratch(1)->dent; crack(2) malformed (6 tokens); glass shatter(3) zero-area; class 9 out of range
    assert [l.split()[0] for l in out] == ["4", "2", "4"]
    assert all(len(l.split()) == 5 for l in out)
    assert stats["polygon_converted"] == 1 and stats["mixed_files"] == 1
    assert stats["malformed_dropped"] == 1 and stats["zero_area_dropped"] == 1
    assert stats["class_out_of_range_dropped"] == 1
    assert stats["box_lines"] == 3
    assert stats["class_flow"][("dent", "dent")] == 1
    assert stats["class_flow"][("scratch", "dent")] == 1
    assert stats["class_flow"][("lamp broken", "damaged headlight")] == 1


def test_remap_label_lines_drops_classes_mapped_to_none_and_unknown_names():
    stats = dpt.new_label_stats()
    resolved = {"dent": "dent", "scratch": None}
    out = dpt.remap_label_lines(["0 0.5 0.5 0.2 0.2", "1 0.5 0.5 0.2 0.2", "4 0.5 0.5 0.2 0.2"], SRC_NAMES, resolved, TARGETS, stats)
    assert len(out) == 1
    assert stats["class_flow"][("scratch", None)] == 1
    assert stats["class_flow"][("lamp broken", None)] == 1  # not in the mapping and not a target


def test_remap_label_lines_without_remapping_keeps_ids_but_normalises():
    stats = dpt.new_label_stats()
    out = dpt.remap_label_lines(MIXED_LINES, SRC_NAMES, None, TARGETS, stats)
    assert [l.split()[0] for l in out] == ["0", "4"] and all(len(l.split()) == 5 for l in out)


# ------------------------------------------------------------------ every processor path


def _yolo_source(root):
    write_data_yaml(root, SRC_NAMES)
    write_item(root, "train", "a.jpg", photo(1), MIXED_LINES)
    write_item(root, "train", "b.jpg", photo(2), ["0 0.5 0.5 0.2 0.2"])
    return root


def test_process_yolo_dataset_writes_only_boxes_that_ultralytics_reads_correctly(tmp_path):
    src, out = _yolo_source(str(tmp_path / "src")), str(tmp_path / "out")
    dpt.process_yolo_dataset(src, out, "train", SRC_NAMES, MAPPING, TARGETS)
    label = os.path.join(out, "train", "labels", "a.txt")
    only_boxes(label)
    assert_boxes(parsed_by_ultralytics(os.path.join(out, "train", "images", "a.jpg"), label), EXPECTED_MAPPED)


@pytest.mark.parametrize("class_mapping", [MAPPING, None], ids=["remap", "no-remap"])
def test_prepare_raw_flat_dataset_normalises_labels(tmp_path, class_mapping):
    src, out = str(tmp_path / "raw"), str(tmp_path / "out")
    os.makedirs(src)
    photo(3).convert("RGB").save(os.path.join(src, "a.jpg"))
    with open(os.path.join(src, "a.txt"), "w") as fh:
        fh.write("\n".join(MIXED_LINES) + "\n")
    dpt.prepare_standard_structure(src, out, class_mapping, TARGETS)
    (label,) = label_files(out)
    only_boxes(label)
    img = label.replace(os.sep + "labels" + os.sep, os.sep + "images" + os.sep).replace(".txt", ".jpg")
    assert_boxes(parsed_by_ultralytics(img, label), EXPECTED_IDENTITY)


@pytest.mark.parametrize("class_mapping", [MAPPING, None], ids=["remap", "no-remap"])
def test_prepare_inverted_yolo_dataset_normalises_labels(tmp_path, class_mapping):
    src, out = str(tmp_path / "inv"), str(tmp_path / "out")
    os.makedirs(os.path.join(src, "images", "train"))
    os.makedirs(os.path.join(src, "labels", "train"))
    photo(4).convert("RGB").save(os.path.join(src, "images", "train", "a.jpg"))
    with open(os.path.join(src, "labels", "train", "a.txt"), "w") as fh:
        fh.write("\n".join(MIXED_LINES) + "\n")
    dpt.prepare_standard_structure(src, out, class_mapping, TARGETS)
    (label,) = label_files(out)
    only_boxes(label)
    img = label.replace(os.sep + "labels" + os.sep, os.sep + "images" + os.sep).replace(".txt", ".jpg")
    assert_boxes(parsed_by_ultralytics(img, label), EXPECTED_IDENTITY)


@pytest.mark.parametrize("use_remapping", [True, False])
def test_merge_datasets_normalises_labels(tmp_path, use_remapping):
    a, b = str(tmp_path / "a"), str(tmp_path / "b")
    for k, root in enumerate((a, b)):
        write_data_yaml(root, SRC_NAMES)
        write_item(root, "train", f"img{k}.jpg", photo(10 + k), MIXED_LINES)
    out = str(tmp_path / "merged")
    mapping, targets = dpt.load_mapping_config(dpt.DEFAULT_CONFIG_PATH)
    dpt.merge_datasets([a, b], out, mapping, targets, None, use_remapping)
    labels = label_files(out)
    assert labels
    for label in labels:
        only_boxes(label)
