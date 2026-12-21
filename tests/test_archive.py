"""archive：EVT_ID 推导 / run.json 六项字段 / 三件套落盘结构。"""
import json
from pathlib import Path

import numpy as np

from synthm import ALGORITHM_VERSION, CALIBER_VER
from synthm.archive import (archive, build_descriptor, build_run_json,
                            dist_alignment, evt_id_of)
from synthm.task import TaskConfig
from synthm.writeback import write_bin


def _task(root: str) -> TaskConfig:
    return TaskConfig.model_validate({
        "task_id": "SYN-VIB-20260916-001",
        "config_ver": "Switch10-CFG-2026-09-16",
        "modality": "vibration",
        "bearing": {"n_balls": 9, "ball_diameter_mm": 7.94,
                    "pitch_diameter_mm": 39.04, "contact_angle_deg": 0.0},
        "fault": {"location": "outer_race", "severity_mm": 0.18},
        "operating": {"shaft_rpm": 1797, "sample_rate_hz": 12000,
                      "duration_s": 5},
        "calibration": {"source": "sample_real_out/cwru_bearing_mat.parquet",
                        "fdl": "fdl_formats/cwru_bearing_mat.yaml"},
        "synthesis": {"seed": 42, "jitter_pct": 0.0, "snr_db": 30,
                      "harmonics": 3},
        "posterior": {"interpreter": "noisecheck/.venv/Scripts/python.exe",
                      "cli": "noisecheck/app/cli/noise_check.py"},
        "output": {"root": root},
    })


def test_evt_id_of():
    assert evt_id_of(_task("synthetic")) == "EVT_SYN_20260916_001"


def test_build_run_json_has_six_fields():
    d = build_run_json(_task("synthetic"), "pass", {"psd_wass": 1.0,
                                                    "hist_kl": 2.0},
                       "success", None, ["a"])
    for key in ("task_id", "config_ver", "algorithm", "input_samples",
                "params", "quality", "status", "generated_refs", "occurred_at"):
        assert key in d
    assert d["input_samples"]["seed_set"] == [42]
    assert d["input_samples"]["sample_ref"] == \
        "sample_real_out/cwru_bearing_mat.parquet"
    assert d["algorithm"] == {"name": "bearing_impact_response",
                            "version": ALGORITHM_VERSION}
    assert d["caliber_ver"] == CALIBER_VER
    assert d["quality"]["m6_pass_rate"] == 1.0
    assert d["quality"]["dist_alignment"] == {"psd_wass": 1.0, "hist_kl": 2.0}
    assert d["quality"]["training_usability"] is None
    assert d["reject_reason"] is None


def test_build_descriptor_indicator_one():
    d = build_descriptor(_task("synthetic"))
    assert d["generated_data_indicator"] == 1
    assert d["task_id"] == "SYN-VIB-20260916-001"
    assert d["config_ver"] == "Switch10-CFG-2026-09-16"
    assert d["algorithm"] == {"name": "bearing_impact_response",
                            "version": ALGORITHM_VERSION}


def test_dist_alignment_identical_is_zero():
    rng = np.random.RandomState(1)
    x = rng.normal(0, 0.1, 60000)
    d = dist_alignment(x, x, 12000.0)
    assert d["psd_wass"] == 0.0
    assert d["hist_kl"] < 1e-6


def test_archive_writes_three_piece_suite(tmp_path):
    """三件套：vibration_ad_raw.parquet + descriptors/<EVT_ID>.json +
    audit/<task_id>.run.json（规格 §五 目录结构，converter 产物名）。"""
    task = _task(str(tmp_path))
    fs, n = 12000, 1000
    t = np.arange(n) / fs
    wave = 0.1 * np.sin(2 * np.pi * 50.0 * t)
    bin_path = write_bin(wave, fs, tmp_path / "v.bin",
                         start_time_ms=1700000000000)
    report_path = tmp_path / "report.json"
    report_path.write_text("{}", encoding="utf-8")
    arts = archive(task, bin_path, "pass",
                   {"psd_wass": 0.1, "hist_kl": 0.2},
                   "success", None, report_path)
    evt_dir = tmp_path / "SYN-VIB-20260916-001" / "EVT_SYN_20260916_001"
    assert (evt_dir / "vibration_ad_raw.parquet").exists()
    assert (evt_dir / "vibration_ad_raw.schema.json").exists()
    desc = evt_dir / "descriptors" / "EVT_SYN_20260916_001.json"
    assert desc.exists()
    assert json.loads(desc.read_text(encoding="utf-8"))[
        "generated_data_indicator"] == 1
    run = tmp_path / "SYN-VIB-20260916-001" / "audit" / \
        "SYN-VIB-20260916-001.run.json"
    assert run.exists()
    doc = json.loads(run.read_text(encoding="utf-8"))
    assert doc["status"] == "success"
    assert doc["quality"]["dist_alignment"]["psd_wass"] == 0.1
    assert arts["parquet"].endswith("vibration_ad_raw.parquet")


def test_archive_with_relative_output_root(tmp_path, monkeypatch):
    """输出 root 为相对路径时基于 FDL 根解析（demo task.yaml 用
    root: synthetic，归档 refs 相对化需绝对/相对一致）。"""
    import shutil

    import synthm.archive as arch

    real_root = Path(__file__).resolve().parents[1]
    monkeypatch.setattr(arch, "_ROOT", tmp_path)
    (tmp_path / "fdl_formats").mkdir(parents=True, exist_ok=True)
    shutil.copy(real_root / "fdl_formats" / "vibration_ad_raw.yaml",
                tmp_path / "fdl_formats" / "vibration_ad_raw.yaml")
    task = _task("synthetic")
    fs, n = 12000, 1000
    t = np.arange(n) / fs
    wave = 0.1 * np.sin(2 * np.pi * 50.0 * t)
    vdir = tmp_path / "synthetic" / task.task_id / "audit" / "validation"
    vdir.mkdir(parents=True, exist_ok=True)
    bin_path = write_bin(wave, fs, vdir / "v.bin",
                         start_time_ms=1700000000000)
    report_path = vdir / "noisecheck_report.json"
    report_path.write_text("{}", encoding="utf-8")
    arch.archive(task, bin_path, "pass",
                 {"psd_wass": 0.1, "hist_kl": 0.2},
                 "success", None, report_path)
    evt_dir = tmp_path / "synthetic" / task.task_id / "EVT_SYN_20260916_001"
    assert (evt_dir / "vibration_ad_raw.parquet").exists()
    assert (evt_dir / "descriptors" / "EVT_SYN_20260916_001.json").exists()
    run = tmp_path / "synthetic" / task.task_id / "audit" / \
        "SYN-VIB-20260916-001.run.json"
    assert run.exists()
