"""blade_crack 端到端验收五条：

判据 1：pipeline 单命令跑通（run() status=success）
判据 2：三层特征频率锚点（合成侧 BPF 1.3Hz + 冲击设计锚点 11.4Hz/共振标定值 ±0.5%；真实侧锚点共振 75.4Hz）
判据 3：统计对齐（PSD Wasserstein ≤ 真实自对比×10 + crest/RMS 标定区间 ±10%）
判据 4：noisecheck 闸门（verdict=pass，indicator=1）
判据 5：归档三件套完整 + 同 seed 字节级复现 + parquet 含 samples 列
"""
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import yaml

from blade_crack import validate
from blade_crack.archive import dist_alignment
from blade_crack.calibrate import calibrate
from blade_crack.features import (envelope_spectrum_peak, spectrum_peak,
                                  verify_freq, welch_spectrum_peak)
from blade_crack.pipeline import run
from blade_crack.task import load_task

ROOT = Path(__file__).resolve().parents[2]   # synthmdata 仓库根
TASK_ID = "SYN-AUD-20260916-001"
EVT_ID = "EVT_SYN_20260916_001"
REAL_WAV = ROOT / "sample_real_out" / "叶片开裂1.wav"
FS = 44100
DUR_S = 30

# 真实标定值（规格事实依据，30s 标定提取耗时，模块级缓存）
_REAL_CALIB = None


def _real_calib():
    global _REAL_CALIB
    if _REAL_CALIB is None:
        _REAL_CALIB = calibrate(REAL_WAV, FS)
    return _REAL_CALIB


def _make_task(tmp_path, **over):
    data = {
        "task_id": TASK_ID,
        "config_ver": "Switch10-CFG-2026-09-16",
        "modality": "audio",
        "turbine": {"blades": 3, "rotor_rpm": 26},
        "fault": {"type": "crack", "severity": "mild"},
        "operating": {"sample_rate_hz": FS, "duration_s": DUR_S},
        "calibration": {"source": str(REAL_WAV),
                        "fdl": str(ROOT / "fdl_formats"
                                   / "wind_turbine_acoustic_wav.yaml")},
        "synthesis": {"seed": 42, "snr_db": 15, "harmonics": 3},
        "posterior": {"interpreter": "noisecheck/.venv/Scripts/python.exe"},
        "output": {"root": str(tmp_path / "synthetic")},
    }
    data.update(over)
    p = tmp_path / "task.yaml"
    p.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return p


def test_acceptance_full_pipeline_pass(tmp_path):
    """判据 1/4/5：五步跑通 verdict=pass，三件套齐全，同 seed 字节复现。"""
    task_p = _make_task(tmp_path)
    result = run(task_p)
    assert result["status"] == "success", result
    assert result["steps"]["posterior"] == "pass"
    root = tmp_path / "synthetic" / TASK_ID
    evt = root / EVT_ID
    wav_p = root / "audit" / "validation" / f"{TASK_ID}.wav"
    assert wav_p.exists()
    parquet_p = evt / "wind_turbine_acoustic_wav.parquet"
    assert parquet_p.exists()
    assert (evt / "wind_turbine_acoustic_wav.schema.json").exists()
    assert (evt / "descriptors" / f"{EVT_ID}.json").exists()
    run_json = root / "audit" / f"{TASK_ID}.run.json"
    assert run_json.exists()
    doc = json.loads(run_json.read_text(encoding="utf-8"))
    assert doc["status"] == "success"
    assert doc["quality"]["m6_pass_rate"] == 1.0
    assert doc["input_samples"]["conditions"]["collection"] == "near_field"
    # 判据 5：parquet 含 samples 列，长度 = 30s × 44100
    # delegate 逐字段对角行约定：samples 值独占一行，其余行该列为 null
    table = pq.read_table(str(parquet_p))
    arr = next(v for v in table.column("samples").to_pylist()
               if v is not None)
    assert len(arr) == FS * DUR_S
    # 判据 5：同 seed 再跑，WAV 与 parquet 逐字节一致
    wav1 = wav_p.read_bytes()
    par1 = parquet_p.read_bytes()
    assert run(task_p)["status"] == "success"
    assert wav_p.read_bytes() == wav1
    assert parquet_p.read_bytes() == par1


def test_acceptance2_feature_anchors(tmp_path):
    """判据 2：合成侧 BPF 1.3Hz + 冲击设计锚点 11.4Hz/共振标定值 ±0.5%；真实侧锚点共振 75.4Hz。"""
    calib = _real_calib()
    # 真实侧锚点：共振 75.4Hz（Welch 口径复现事实依据）；冲击标定输出仅参考
    # （真实包络谱主峰 3.54Hz 系风噪低频主导，6 口径复核无 11.4Hz——保留设计锚点）
    assert verify_freq(calib.resonance_hz, 75.4), calib.resonance_hz
    # 合成侧锚点：30s FFT bin=0.033Hz，BPF 1.3Hz 整数命中（容差 0.05Hz 兜底）
    task = load_task(_make_task(tmp_path))
    from blade_crack.synthesize import synth_fn
    x = synth_fn(task, calib)
    bpf_peak = spectrum_peak(x, FS, (0.5, 5.0))
    assert verify_freq(bpf_peak, 1.3), f"BPF 谱峰 {bpf_peak:.3f}Hz"
    impact_peak = envelope_spectrum_peak(x, FS)
    assert verify_freq(impact_peak, 11.4), impact_peak   # 设计锚点（synth 固定注入）
    res_peak = welch_spectrum_peak(x, FS, (50.0, 200.0))
    assert verify_freq(res_peak, calib.resonance_hz), res_peak


def test_acceptance3_statistical_alignment(tmp_path):
    """判据 3：PSD Wasserstein ≤ 真实自对比×10；crest/RMS 在标定 ±10% 区间。"""
    calib = _real_calib()
    real = calib.reference
    half = len(real) // 2
    self_dist = dist_alignment(real[:half], real[half:], FS)["psd_wass"]
    assert self_dist > 0.0
    task = load_task(_make_task(tmp_path))
    from blade_crack.synthesize import synth_fn
    synth = synth_fn(task, calib)
    cross_dist = dist_alignment(real, synth, FS)["psd_wass"]
    assert cross_dist <= 10.0 * self_dist, \
        f"PSD 距离 {cross_dist:.4g} 劣于自对比×10 {10.0 * self_dist:.4g}"
    rms = float(np.sqrt(np.mean(synth ** 2)))
    assert abs(rms - calib.overall_rms) / calib.overall_rms <= 0.10
    crest = float(np.max(np.abs(synth))) / rms
    assert 10.08 <= crest <= 12.32, f"crest {crest:.2f} 越出标定区间"


def test_verdict_fail_rejects_and_archives(tmp_path, monkeypatch):
    """失败即停 + 拒样留痕：verdict≠pass → status=rejected，m6_pass_rate=0。"""
    def _fake_run_noisecheck(task, target_dir, report_path):
        report_path = Path(report_path)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps({
            "directory": ".", "generated_at": "t", "checked": 1,
            "files": [{"file": "a.wav", "modality": "AUD",
                       "verdict": "fail", "sampled": False,
                       "checker_version": "1.1", "checked_at": "t",
                       "items": []}],
            "unsupported": [], "errors": []}), encoding="utf-8")
        return report_path

    monkeypatch.setattr(validate, "run_noisecheck", _fake_run_noisecheck)
    result = run(_make_task(tmp_path))
    assert result["status"] == "rejected"
    assert "verdict=fail" in result["reject_reason"]
    run_json = tmp_path / "synthetic" / TASK_ID / "audit" / \
        f"{TASK_ID}.run.json"
    doc = json.loads(run_json.read_text(encoding="utf-8"))
    assert doc["status"] == "rejected"
    assert doc["quality"]["m6_pass_rate"] == 0.0
