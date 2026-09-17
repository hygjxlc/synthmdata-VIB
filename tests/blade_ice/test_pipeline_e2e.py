"""blade_ice 端到端验收五条（判据 1-5，口径同规格 §8）：

判据 2 锚点差异：结冰无周期冲击，真实侧锚点 = Welch 口径 172.3Hz
（150-250Hz 隆起带中心，welch_spectrum_peak 复现规格锚点；全时长 FFT
被时变 184.6Hz 谱线主导，非规格锚点口径）；合成侧 = BPF 1.3Hz +
标定谐波族自洽（频谱前 N 峰对照）；判据 3 统计区间 crest [1.35, 1.65]、
RMS ±10%。
"""
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import yaml

from blade_ice import validate
from blade_ice.archive import dist_alignment
from blade_ice.calibrate import calibrate
from blade_ice.features import (spectrum_peak, spectrum_peaks, verify_freq,
                                welch_spectrum_peak)
from blade_ice.pipeline import run
from blade_ice.task import load_task

ROOT = Path(__file__).resolve().parents[2]   # synthmdata 仓库根
TASK_ID = "SYN-AUD-20260916-002"
EVT_ID = "EVT_SYN_20260916_002"
REAL_WAV = ROOT / "sample_real_out" / "叶片结冰1.wav"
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
        "fault": {"type": "ice", "severity": "mild"},
        "operating": {"sample_rate_hz": FS, "duration_s": DUR_S},
        "calibration": {"source": str(REAL_WAV),
                        "fdl": str(ROOT / "fdl_formats"
                                   / "wind_turbine_acoustic_wav.yaml")},
        "synthesis": {"seed": 42, "snr_db": 13, "harmonics": 3,
                      "modulation_depth": 0.98},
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
    doc = json.loads(run_json.read_text(encoding="utf-8"))
    assert doc["status"] == "success"
    assert doc["quality"]["m6_pass_rate"] == 1.0
    # delegate 逐字段对角行约定：samples 值独占一行，其余行该列为 null
    table = pq.read_table(str(parquet_p))
    arr = next(v for v in table.column("samples").to_pylist()
               if v is not None)
    assert len(arr) == FS * DUR_S
    wav1 = wav_p.read_bytes()
    par1 = parquet_p.read_bytes()
    assert run(task_p)["status"] == "success"
    assert wav_p.read_bytes() == wav1
    assert parquet_p.read_bytes() == par1


def test_acceptance2_feature_anchors(tmp_path):
    """判据 2：真实侧 Welch 口径锚点 172.3Hz；合成侧 BPF 1.3Hz + 谐波族自洽。

    真实数据 150-250Hz 为宽带隆起带：Welch 8192/4096 口径峰 = 172.3Hz
    （规格锚点复现）；全时长 FFT 被时变 184.6Hz 谱线主导（非规格锚点口径），
    501/2008Hz 对比度≈涨落不成立（诊断 11 实测），不作真实侧断言。
    """
    calib = _real_calib()
    real_welch = welch_spectrum_peak(calib.reference, FS, (150.0, 250.0))
    assert verify_freq(real_welch, 172.3), f"真实 Welch 谱峰 {real_welch:.2f}Hz"
    task = load_task(_make_task(tmp_path))
    from blade_ice.synthesize import synth_fn
    x = synth_fn(task, calib)
    bpf_peak = spectrum_peak(x, FS, (0.5, 5.0))
    assert verify_freq(bpf_peak, 1.3), f"BPF 谱峰 {bpf_peak:.3f}Hz"
    main_peak = spectrum_peak(x, FS, (100.0, 250.0))
    assert verify_freq(main_peak, calib.feature_harmonics[0]), \
        f"主谐波谱峰 {main_peak:.1f}Hz vs 标定 {calib.feature_harmonics[0]:.1f}Hz"
    peaks = spectrum_peaks(x, FS, (20.0, 3000.0), top_n=3, min_gap=50.0)
    hits = sum(any(verify_freq(p, f) for p in peaks)
               for f in calib.feature_harmonics)
    assert hits >= 2, f"合成谱峰 {peaks} 命中标定谐波族 {hits}/3"


def test_acceptance3_statistical_alignment(tmp_path):
    """判据 3：PSD Wasserstein ≤ 真实自对比×10；crest/RMS 标定 ±10%。"""
    calib = _real_calib()
    real = calib.reference
    half = len(real) // 2
    self_dist = dist_alignment(real[:half], real[half:], FS)["psd_wass"]
    assert self_dist > 0.0
    task = load_task(_make_task(tmp_path))
    from blade_ice.synthesize import synth_fn
    synth = synth_fn(task, calib)
    cross_dist = dist_alignment(real, synth, FS)["psd_wass"]
    assert cross_dist <= 10.0 * self_dist, \
        f"PSD 距离 {cross_dist:.4g} 劣于自对比×10 {10.0 * self_dist:.4g}"
    rms = float(np.sqrt(np.mean(synth ** 2)))
    assert abs(rms - calib.overall_rms) / calib.overall_rms <= 0.10
    crest = float(np.max(np.abs(synth))) / rms
    assert 1.35 <= crest <= 1.65, f"crest {crest:.2f} 越出标定区间"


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
