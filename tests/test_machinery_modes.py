"""多故障模态（rotating_machinery_fault）测试。

覆盖：任务 schema / 七类守卫优先级与留痕 / 标定源充分性预检 / 七模态签名与
闸门 / VS 四子类 / 错模态阻断 / 端到端（mock noisecheck） / 旧族 run.json 兼容。
"""
import json
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from synthm import adequacy, archive as arch, gates as gate, guards as guards_mod
from synthm import ALGORITHM_VERSION, validate
from synthm.calibrate import calibrate
from synthm.pipeline import run
from synthm.synthesize import (resolve_mechanism, synth_fn,
                               verify_mode_signature)
from synthm.task import load_task

ROOT = Path(__file__).resolve().parents[1]
MODES = ["GD", "UB", "AL", "BL", "FP", "VS", "LB"]
MODE_TASK = {m: ROOT / "tasks" / f"synthm_mode_{m.lower()}.yaml" for m in MODES}
CAL_SRC = ("../data/hn_fdl_by_fault/WP-GEN-EC/sample/"
           "ZD-WP-RM-FL-GEN-EC-001-VIB-0001.json.head.json")
CAL_PATH = (ROOT / CAL_SRC).resolve()
FS = 2560.0


def _mode_doc(tmp_path, *, mode="UB", task_id="SYN-VIB-20261215-101",
              **over):
    doc = {
        "task_id": task_id,
        "config_ver": "Switch10-CFG-2026-12-15",
        "modality": "vibration",
        "algorithm": "rotating_machinery_fault",
        "mode": {"mode": mode} if isinstance(mode, str) else mode,
        "fault": {"severity_band": "moderate"},
        "operating": {"shaft_rpm": 1500, "sample_rate_hz": 2560,
                      "duration_s": 51.2},
        "calibration": {"source": CAL_SRC,
                        "fdl": "fdl_formats/vibration_ad_raw.yaml",
                        "position_id": 1, "resonance_hz": 600.0},
        "synthesis": {"seed": 42, "jitter_pct": 0.0, "snr_db": 20,
                      "harmonics": 3},
        "posterior": {"interpreter": "noisecheck/.venv/Scripts/python.exe",
                      "cli": "noisecheck/app/cli/noise_check.py"},
        "output": {"root": str(tmp_path / "out")},
    }
    doc.update(over)
    return doc


def _write(tmp_path, doc, name="task.yaml"):
    p = tmp_path / name
    p.write_text(yaml.safe_dump(doc, allow_unicode=True), encoding="utf-8")
    return p


# ---------------------------------------------------------------- schema
def test_mode_schema_validation(tmp_path):
    # 缺 mode 段
    doc = _mode_doc(tmp_path)
    doc.pop("mode")
    with pytest.raises(ValidationError):
        load_task(_write(tmp_path, doc, "no_mode.yaml"))
    # GD 缺齿数 / 齿数过小
    for bad in ({"mode": "GD"}, {"mode": "GD", "gear_teeth": 4}):
        doc = _mode_doc(tmp_path, mode=bad)
        with pytest.raises(ValidationError):
            load_task(_write(tmp_path, doc, "bad_gd.yaml"))
    # FP 缺叶片数
    with pytest.raises(ValidationError):
        load_task(_write(tmp_path, _mode_doc(tmp_path, mode={"mode": "FP"}),
                         "bad_fp.yaml"))
    # GD / FP 合法
    t_gd = load_task(_write(tmp_path, _mode_doc(
        tmp_path, mode={"mode": "GD", "gear_teeth": 40}), "ok_gd.yaml"))
    assert t_gd.mode.gear_teeth == 40
    t_fp = load_task(_write(tmp_path, _mode_doc(
        tmp_path, mode={"mode": "FP", "blade_count": 8}), "ok_fp.yaml"))
    assert t_fp.mode.blade_count == 8
    # VS 未给 channel_fault 时默认 dc_offset
    t_vs = load_task(_write(tmp_path, _mode_doc(
        tmp_path, mode={"mode": "VS"}), "ok_vs.yaml"))
    assert t_vs.mode.channel_fault == "dc_offset"
    # rotating_machinery_fault 要求 shaft_rpm > 0
    doc = _mode_doc(tmp_path)
    doc["operating"]["shaft_rpm"] = 0
    with pytest.raises(ValidationError):
        load_task(_write(tmp_path, doc, "zero_rpm.yaml"))


# ---------------------------------------------------------------- guards
def test_guards_priority_and_dump(tmp_path):
    task = load_task(_write(tmp_path, _mode_doc(tmp_path)))
    g = guards_mod.resolve(task)
    assert g.mode == "UB"
    assert g.target == pytest.approx(0.45)          # moderate 档严重度表
    row = g.report["1_severity"]["target"]
    assert row["source"] == "derived"
    assert g.report["summary"]["total"] == 15

    # task 显式 > 严重度表派生
    doc = _mode_doc(tmp_path, guards={"target": 0.3, "tolerance": 0.2})
    task2 = load_task(_write(tmp_path, doc, "explicit.yaml"))
    g2 = guards_mod.resolve(task2)
    assert g2.target == pytest.approx(0.3)
    assert g2.tolerance == pytest.approx(0.2)
    assert g2.report["1_severity"]["target"]["source"] == "task"

    # mode.target_dominance 优先级最高
    doc = _mode_doc(tmp_path, mode={"mode": "UB", "target_dominance": 0.5},
                    guards={"target": 0.3})
    task3 = load_task(_write(tmp_path, doc, "mode_td.yaml"))
    g3 = guards_mod.resolve(task3)
    assert g3.target == pytest.approx(0.5)
    assert g3.report["1_severity"]["target"]["rule"] == \
        "task.mode.target_dominance"

    # dump 留痕
    out = tmp_path / "audit" / "SYN-VIB-20261215-101.guards.json"
    guards_mod.dump(out, g2)
    d = json.loads(out.read_text(encoding="utf-8"))
    assert d["mode"] == "UB"
    assert d["1_severity"]["target"]["value"] == 0.3
    assert d["summary"]["task"] >= 2
    assert "0_profile" not in d               # 无 prof 时不写
    # VS 默认通道故障进入报告
    vs_task = load_task(_write(tmp_path, _mode_doc(
        tmp_path, mode={"mode": "VS"}), "vs.yaml"))
    gv = guards_mod.resolve(vs_task)
    assert gv.channel_fault == "dc_offset"
    assert gv.target == pytest.approx(3.0)
    assert gv.report["mode"] == "VS"


# ---------------------------------------------------------------- adequacy
def test_adequacy_degenerate_and_warnings():
    zero = {"source_kind": "snapshot", "n_records": 1, "n_points": 8192,
            "rms": 0.0, "sigma": 0.0, "sigma_cv": 0.0, "kurt": 0.0,
            "crest": 0.0, "peak": 0.0}
    rep = adequacy.check(prof=zero)
    assert not rep.ok
    text = "；".join(rep.problems)
    assert "全零" in text and "sigma 退化" in text

    short = dict(zero, n_points=1024, rms=0.12, sigma=0.03, peak=0.5,
                 kurt=3.0, crest=4.0)
    rep2 = adequacy.check(prof=short)
    assert not rep2.ok
    assert any("< 4096" in p for p in rep2.problems)
    assert any("仅 1 条" in w for w in rep2.warnings)

    good = dict(short, n_points=8192, sigma_cv=0.8)
    rep3 = adequacy.check(prof=good)
    assert rep3.ok
    assert any("变异系数" in w for w in rep3.warnings)
    desc = adequacy.describe(rep3, "x")
    assert "PASS" in desc


# ---------------------------------------------------------------- 七模态
@pytest.fixture(scope="module")
def calib_real():
    return calibrate(CAL_PATH, FS, position_id=1, resonance_hz=600.0)


@pytest.mark.parametrize("mode", MODES)
def test_mode_synth_signature_and_gates(mode, calib_real):
    task = load_task(MODE_TASK[mode])
    prof = guards_mod.profile(CAL_PATH, FS, position_id=1)
    adq = adequacy.check(prof=prof)
    assert adq.ok, adq.problems
    g = guards_mod.resolve(task, cal=calib_real, prof=prof)
    assert g.mode == mode
    mech = resolve_mechanism(task, guards=g)
    w = synth_fn(task, calib_real, guards=g)
    ok, detail = verify_mode_signature(w, FS, task, mech, tol=g.tolerance)
    assert ok, detail

    physics = gate.PhysicsSpec.from_task(task)
    physics.severity_tol = g.tolerance
    fr = float(task.operating.shaft_rpm) / 60.0
    physics.max_freq_hz = max(mech.fault_hz * 1.05, 3.0 * fr,
                              float(calib_real.resonance_hz))
    physics.fault_hz = mech.fault_hz
    physics.modulation_index = mech.modulation_index
    physics.target_dominance = mech.target_dominance
    physics.anomaly_target = mech.anomaly_target
    physics.sideband_order = mech.sideband_order
    physics.whirl_order = mech.whirl_order
    sig_gate = gate.gate_g2_mode_signature({0: w}, {0: FS}, physics)
    assert sig_gate.passed, [i.message for i in sig_gate.blocked]
    self_gate = gate.gate_g2_selfconsistent(physics)
    assert self_gate.passed, [i.message for i in self_gate.blocked]


@pytest.mark.parametrize("cf", ["dc_offset", "flatline", "dropout", "spike"])
def test_vs_four_channel_faults(cf, calib_real):
    base = load_task(MODE_TASK["VS"])
    task = base.model_copy(deep=True)
    task.mode.channel_fault = cf
    g = guards_mod.resolve(task, cal=calib_real)
    mech = resolve_mechanism(task, guards=g)
    w = synth_fn(task, calib_real, guards=g)
    ok, detail = verify_mode_signature(w, FS, task, mech, tol=g.tolerance)
    assert ok, f"{cf}: {detail}"
    physics = gate.PhysicsSpec(fs_hz=FS, shaft_rpm=task.operating.shaft_rpm,
                               fault_mode="VS", channel_fault=cf,
                               target_dominance=0.0,
                               anomaly_target=mech.anomaly_target,
                               severity_tol=g.tolerance)
    res = gate.gate_g2_mode_signature({0: w}, {0: FS}, physics)
    assert res.passed, [i.message for i in res.blocked]


def test_mode_gate_blocks_wrong_mode(calib_real):
    ub = load_task(MODE_TASK["UB"])
    g = guards_mod.resolve(ub, cal=calib_real)
    mech = resolve_mechanism(ub, guards=g)
    w = synth_fn(ub, calib_real, guards=g)
    # 把 1× 主导的 UB 波形声明成 AL（要求 2× ≥ 0.8×1×）→ 必须阻断
    ps = gate.PhysicsSpec(fs_hz=FS, shaft_rpm=1500.0, fault_mode="AL",
                          target_dominance=0.40, severity_tol=0.35)
    res = gate.gate_g2_mode_signature({0: w}, {0: FS}, ps)
    assert not res.passed
    codes = [i.code for i in res.blocked]
    assert any(c.startswith("G2M_AL_2X") for c in codes)
    # 声明为 UB 则通过
    ps_ub = gate.PhysicsSpec(fs_hz=FS, shaft_rpm=1500.0, fault_mode="UB",
                             target_dominance=0.45, severity_tol=0.35)
    res_ub = gate.gate_g2_mode_signature({0: w}, {0: FS}, ps_ub)
    assert res_ub.passed, [i.message for i in res_ub.blocked]


# ---------------------------------------------------------------- 归档兼容
def test_run_json_mode_field_conditional():
    ub = load_task(MODE_TASK["UB"])
    doc = arch.build_run_json(ub, "pass", {}, "success", None, [])
    assert doc["params"]["mode"]["mode"] == "UB"
    ec = load_task(ROOT / "tasks" / "synthm_gen_ec001.yaml")
    doc_ec = arch.build_run_json(ec, "pass", {}, "success", None, [])
    assert "mode" not in doc_ec["params"]
    bd = load_task(ROOT / "tasks" / "synthm_mbr_bd002_outer.yaml")
    doc_bd = arch.build_run_json(bd, "pass", {}, "success", None, [])
    assert "mode" not in doc_bd["params"]
    assert "ec" not in doc_bd["params"]


# ---------------------------------------------------------------- 端到端
def _fake_pass_noisecheck(task, target_dir, report_path):
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps({
        "directory": ".", "generated_at": "t", "checked": 1,
        "files": [{"file": "a.bin", "modality": "VIB", "verdict": "pass",
                   "sampled": False, "checker_version": "1.1",
                   "checked_at": "t", "items": []}],
        "unsupported": [], "errors": []}), encoding="utf-8")
    return report_path


def test_mode_pipeline_e2e(tmp_path, monkeypatch):
    monkeypatch.setattr(validate, "run_noisecheck", _fake_pass_noisecheck)
    tp = _write(tmp_path, _mode_doc(tmp_path, mode="UB"))
    res = run(tp)
    assert res["status"] == "success", res
    steps = res["steps"]
    for key in ("adequacy", "guards", "gate", "synthesize", "posterior",
                "archive"):
        assert key in steps, key
    assert steps["posterior"] == "pass"
    assert "PASS" in steps["adequacy"]
    assert "primary=" in steps["synthesize"]

    root = tmp_path / "out" / "SYN-VIB-20261215-101"
    gj = root / "audit" / "SYN-VIB-20261215-101.guards.json"
    assert gj.exists()
    guards_doc = json.loads(gj.read_text(encoding="utf-8"))
    assert guards_doc["mode"] == "UB"
    rj = root / "audit" / "SYN-VIB-20261215-101.run.json"
    doc = json.loads(rj.read_text(encoding="utf-8"))
    assert doc["algorithm"] == {"name": "rotating_machinery_fault",
                                 "version": ALGORITHM_VERSION}
    assert doc["caliber_ver"]
    assert doc["quality"]["training_usability"] is None
    assert doc["params"]["mode"]["mode"] == "UB"
    assert doc["params"]["mechanism"]["fault_mode"] == "UB"
    assert "guards" not in doc["params"]  # guards 只在 audit 单独文件
    assert doc["quality"]["gates"]["passed"] is True
    assert any(k.startswith("g2_mode_signature")
               for k in doc["quality"]["gates"]["gates"])


def test_pipeline_rejects_degenerate_calibration(tmp_path):
    bad = tmp_path / "zero.json"
    bad.write_text(json.dumps([
        {"positionId": 1, "samplingRate": 2560, "floats": [0.0] * 5000}
    ]), encoding="utf-8")
    doc = _mode_doc(tmp_path)
    doc["calibration"]["source"] = str(bad)
    res = run(_write(tmp_path, doc))
    assert res["status"] == "failed"
    assert "充分性" in res["reject_reason"]
    assert "adequacy" in res["steps"]
