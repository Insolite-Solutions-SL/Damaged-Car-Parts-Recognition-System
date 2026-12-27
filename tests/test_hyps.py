"""The Malcon hyperparameters must use the ultralytics v8/v11 loss scales."""

import os

import pytest
import yaml

HYPS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hyps", "Malcon_config.yaml")


def load():
    with open(HYPS) as fh:
        return yaml.safe_load(fh)


def test_box_gain_is_not_the_yolov5_scale():
    # 0.05 is the YOLOv5 box loss gain; with ultralytics v8/v11 it cut recall 0.734 -> 0.574
    assert load()["box"] >= 1.0


def test_box_gain_equals_the_ultralytics_default():
    cfg = pytest.importorskip("ultralytics.cfg")
    assert load()["box"] == cfg.DEFAULT_CFG_DICT["box"]


def test_only_the_box_gain_changed_from_the_original_values():
    cfg = load()
    assert cfg["lr0"] == 0.00001 and cfg["cls"] == 0.5 and cfg["dfl"] == 1.5
    assert cfg["close_mosaic"] == 0 and cfg["dropout"] == 0.3 and cfg["mosaic"] == 1
