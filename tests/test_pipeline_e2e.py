"""端到端：最小 task.yaml 全流程真调 noisecheck（验收 4）+ CWRU 对照（验收 2）
+ 同 seed 复现（验收 3）+ 三件套（验收 5）+ 拒样留痕。"""
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import yaml

from synthm import validate
from synthm.calibrate import calibrate
from synthm.pipeline import run
from synthm.synthesize import (envelope_spectrum_peak,
                               envelope_spectrum_peaks, synth_fn)
from synthm.task import load_task

FDL_ROOT = Path(__file__).resolve().parents[1]
TASK_DIR = "SYN-VIB-20260916-001"


def _make_task(tmp_path, **over):
    """output.root 用绝对路径（pathlib 右操作数绝对时覆盖拼接），
    把产物重定向到 tmp_path，避免污染仓库。"""
    data = {
        "task_id": TASK_DIR,
        "config_ver": "Switch10-CFG-2026-09-16",
        "modality": "vibration",
        "bearing": {"n_balls": 9, "ball_diameter_mm": 7.94,
                    "pitch_diameter_mm": 39.04, "contact_angle_deg": 0.0},
        "fault": {"location": "outer_race", "severity_mm": 0.18},
        "operating": {"shaft_rpm": 1797, "sample_rate_hz": 12000,
                      "duration_s": 5},
        "calibration": {"source": "sample_real_out/cwru_bearing_mat.parquet",
                        "fdl": "fdl_formats/cwru_bearing_mat.yaml"},
        "synthesis": {"seed": 42, "jitter_pct": 0.0, "snr_db": 10,
                      "harmonics": 3},
        "posterior": {"interpreter": "noisecheck/.venv/Scripts/python.exe",
                      "cli": "noisecheck/app/cli/noise_check.py"},
        "output": {"root": str(tmp_path / "synthetic")},
    }
    data.update(over)
    p = tmp_path / "task.yaml"
    p.write_text(yaml.safe_dump(data), encoding="utf-8")
    return p


def test_full_pipeline_pass(tmp_path):
    """验收 3/4/5：五步跑通，verdict=pass，三件套齐全，同 seed 字节复现。"""
    task_p = _make_task(tmp_path)
    result = run(task_p)
    assert result["status"] == "success", result
    assert result["steps"]["posterior"] == "pass"
    root = tmp_path / "synthetic" / TASK_DIR
    evt = root / "EVT_SYN_20260916_001"
    bin_p = root / "audit" / "validation" / f"{TASK_DIR}.bin"
    assert (evt / "vibration_ad_raw.parquet").exists()
    assert (evt / "descriptors" / "EVT_SYN_20260916_001.json").exists()
    run_json = root / "audit" / f"{TASK_DIR}.run.json"
    assert run_json.exists()
    doc = json.loads(run_json.read_text(encoding="utf-8"))
    assert doc["status"] == "success"
    assert doc["quality"]["m6_pass_rate"] == 1.0
    assert doc["quality"]["dist_alignment"]["psd_wass"] > 0.0
    # 验收 3：同 seed 再跑，数据产物（.bin/.parquet）逐字节一致
    bin1 = bin_p.read_bytes()
    par1 = (evt / "vibration_ad_raw.parquet").read_bytes()
    assert run(task_p)["status"] == "success"
    assert bin_p.read_bytes() == bin1
    assert (evt / "vibration_ad_raw.parquet").read_bytes() == par1


def test_acceptance2_real_vs_synth_peak(tmp_path):
    """验收 2（特征频率族对照）：真实 CWRU 数据包络谱在 BPFO 及 2×BPFO
    处存在显著峰（top10 内）；合成信号峰值严格命中 BPFO ±0.5%。

    注：X118 标定源包络谱能量由转频主导（最强峰 29.96Hz），特征频率
    族对照替代“峰值=BPFO”硬断言（经用户决策）。
    """
    task = load_task(_make_task(tmp_path))
    table = pq.read_table(str(FDL_ROOT / task.calibration.source))
    real = np.asarray(table.column("drive_end")[0].as_py(),
                      dtype=np.float64)
    real_peaks = envelope_spectrum_peaks(real, 12000.0, top_n=10)
    for f_expect in (107.36, 2 * 107.36):
        hit = any(abs(p - f_expect) / f_expect <= 0.005 for p in real_peaks)
        assert hit, f"真实包络谱 top10 {real_peaks} 缺少特征频率 {f_expect}Hz"
    synth = synth_fn(task, calibrate(FDL_ROOT / task.calibration.source,
                                     12000.0))
    synth_peak = envelope_spectrum_peak(synth, 12000.0)
    assert abs(synth_peak - 107.36) / 107.36 <= 0.005, \
        f"合成 {synth_peak:.2f}Hz 偏离理论 BPFO 超容差"


def test_verdict_fail_rejects_and_archives(tmp_path, monkeypatch):
    """失败即停 + 拒样留痕：verdict≠pass → status=rejected，
    run.json 写拒样原因、m6_pass_rate=0（坏数据不静默流入）。"""
    def _fake_run_noisecheck(task, target_dir, report_path):
        report_path = Path(report_path)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps({
            "directory": ".", "generated_at": "t", "checked": 1,
            "files": [{"file": "a.bin", "modality": "VIB",
                       "verdict": "fail", "sampled": False,
                       "checker_version": "1.1", "checked_at": "t",
                       "items": []}],
            "unsupported": [], "errors": []}), encoding="utf-8")
        return report_path

    monkeypatch.setattr(validate, "run_noisecheck", _fake_run_noisecheck)
    result = run(_make_task(tmp_path))
    assert result["status"] == "rejected"
    assert "verdict=fail" in result["reject_reason"]
    run_json = tmp_path / "synthetic" / TASK_DIR / "audit" / \
        f"{TASK_DIR}.run.json"
    doc = json.loads(run_json.read_text(encoding="utf-8"))
    assert doc["status"] == "rejected"
    assert doc["quality"]["m6_pass_rate"] == 0.0


def test_g1_g2_layers_take_effect(tmp_path):
    """P1/P2 接线验收：acquisition 真的量化、interference 真的注入、
    闸门结果真的落进 run.json。

    用两个 output.root 分别跑「旧行为」与「开 G1+G2」，逐项对比：
    1) .bin 反读后的电平数——10 bit 必须 ≪ 未量化的 int16
    2) 99–101 Hz 带内 RMS——注入干扰后必须显著抬升
    """
    from synthm.interference import band_rms

    d0 = tmp_path / "plain"
    d1 = tmp_path / "g1g2"
    d0.mkdir()
    d1.mkdir()
    plain = run(_make_task(d0))
    assert plain["status"] == "success", plain

    mod = run(_make_task(
        d1,
        acquisition={"enabled": True, "bits": 10, "full_scale_v": 4.0},
        interference={"enabled": True, "components": [
            {"center_hz": 100.0, "bandwidth_hz": 0.4,
             "amplitude_rms": 0.06, "phase_walk_hz": 0.1}]},
    ))
    assert mod["status"] == "success", mod
    assert mod["gates"]["passed"] is True, mod["gates"]

    def raw_of(d: Path) -> np.ndarray:
        p = (d / "synthetic" / TASK_DIR / "audit" / "validation"
             / f"{TASK_DIR}.bin")
        # 20 B 头 + int16 采样；工程值 = raw × 0.000305
        return np.fromfile(p, dtype="<i2", offset=20).astype(np.float64) * 0.000305

    x0, x1 = raw_of(d0), raw_of(d1)
    assert len(x1) == len(x0) == 60000
    # 量化生效：10 bit 最多 1024 个电平，未量化时远超此值
    n0, n1 = np.unique(x0).size, np.unique(x1).size
    assert n0 > 2000, f"对照组本就量化过？只有 {n0} 个电平"
    assert n1 <= 1024, f"{n1} 个电平，量化未生效"
    # 干扰生效：100 Hz 带内能量抬升
    r0 = band_rms(x0, 12000.0, 99.0, 101.0)
    r1 = band_rms(x1, 12000.0, 99.0, 101.0)
    assert r1 > 1.5 * r0, (r0, r1)

    run_json = (d1 / "synthetic" / TASK_DIR / "audit"
                / f"{TASK_DIR}.run.json")
    doc = json.loads(run_json.read_text(encoding="utf-8"))
    assert doc["quality"]["gates"]["passed"] is True
    assert doc["params"]["acquisition"]["enabled"] is True
    assert "g1_acquisition" in doc["quality"]["gates"]["gates"]


def test_success_criterion_psd_not_worse_than_self(tmp_path):
    """成功判据（规格 §六，相对阈值 K=10）：合成 vs 真实的 PSD
    Wasserstein 距离 ≤ 真实数据段间自对比 × 10。

    注：最小闭环阶段 B 族机理模型不含转频谐波族/调制边带，绝对对齐
    不可达；相对阈值保留判据意义（经用户决策）。
    """
    from synthm.archive import dist_alignment

    task = load_task(_make_task(tmp_path))
    table = pq.read_table(str(FDL_ROOT / task.calibration.source))
    real = np.asarray(table.column("drive_end")[0].as_py(),
                      dtype=np.float64)
    half = len(real) // 2
    self_dist = dist_alignment(real[:half], real[half:],
                               12000.0)["psd_wass"]
    synth = synth_fn(task, calibrate(FDL_ROOT / task.calibration.source,
                                     12000.0))
    cross_dist = dist_alignment(real, synth, 12000.0)["psd_wass"]
    assert cross_dist <= 10.0 * self_dist, \
        f"合成 PSD 距离 {cross_dist:.4g} 劣于真实自对比×10 {10.0 * self_dist:.4g}"
