"""blade_crack archive：EVT ID / run.json（collection=near_field）/ 三件套落盘。"""
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from blade_crack.archive import archive, build_run_json, evt_id_of
from blade_crack.task import TaskConfig
from blade_crack.writeback import write_wav


def _task(tmp_path) -> TaskConfig:
    return TaskConfig.model_validate({
        "task_id": "SYN-AUD-20260916-001",
        "config_ver": "Switch10-CFG-2026-09-16",
        "modality": "audio",
        "turbine": {"blades": 3, "rotor_rpm": 26},
        "fault": {"type": "crack", "severity": "mild"},
        "operating": {"sample_rate_hz": 44100, "duration_s": 1},
        "calibration": {"source": "x.wav", "fdl": "x.yaml"},
        "synthesis": {"seed": 42, "snr_db": 11, "harmonics": 3},
        "posterior": {"interpreter": "noisecheck/.venv/Scripts/python.exe"},
        "output": {"root": str(tmp_path / "synthetic")},
    })


def test_evt_id_of(tmp_path):
    assert evt_id_of(_task(tmp_path)) == "EVT_SYN_20260916_001"


def test_build_run_json_near_field(tmp_path):
    """run.json 声明近场采集条件（规格决策 5：SNR 目标口径的采集条件）。"""
    doc = build_run_json(_task(tmp_path), "pass", {"psd_wass": 0.1},
                         "success", None, ["a.wav"])
    assert doc["input_samples"]["conditions"]["collection"] == "near_field"
    assert doc["quality"]["m6_pass_rate"] == 1.0


def test_archive_triad(tmp_path):
    """三件套落盘：WAV → Parquet（含 samples 列）→ descriptor → run.json。

    走真实 FDL 转换链路（blade_crack/__init__ 已注入 FDL-engine 根）。
    """
    task = _task(tmp_path)
    wav_p = write_wav(np.sin(2 * np.pi * 440 * np.arange(44100) / 44100)
                      * 0.5, 44100, tmp_path / "t.wav")
    report = tmp_path / "noisecheck_report.json"
    report.write_text(json.dumps({"files": []}), encoding="utf-8")
    artifacts = archive(task, wav_p, "pass", {"psd_wass": 0.1, "hist_kl": 0.2},
                        "success", None, report)
    parquet_p = Path(artifacts["parquet"])
    assert parquet_p.name == "wind_turbine_acoustic_wav.parquet"
    assert Path(artifacts["schema"]).exists()
    assert Path(artifacts["descriptor"]).exists()
    # 判据 5：parquet 含 samples 波形数组列（长度 = 采样点数）
    # delegate 逐字段对角行约定（FDL schema 对齐规格 T8）：samples 值独占一行，其余行该列为 null
    table = pq.read_table(str(parquet_p))
    assert "samples" in table.column_names
    arr = next(v for v in table.column("samples").to_pylist()
               if v is not None)
    assert len(arr) == 44100
    # descriptor 标记合成数据
    desc = json.loads(Path(artifacts["descriptor"]).read_text(encoding="utf-8"))
    assert desc["generated_data_indicator"] == 1
