"""validate：noisecheck 命令拼装 + --json 报告 verdict 解析。"""
import json
from pathlib import Path

import pytest

from synthm.task import TaskConfig
from synthm.validate import noisecheck_root, parse_verdict, run_noisecheck


def _task() -> TaskConfig:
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
        "output": {"root": "synthetic"},
    })


def _report(tmp_path, files):
    doc = {"directory": ".", "generated_at": "t", "checked": len(files),
           "files": files, "unsupported": [], "errors": []}
    p = tmp_path / "report.json"
    p.write_text(json.dumps(doc), encoding="utf-8")
    return p


def _entry(verdict, fname="a.bin"):
    return {"file": fname, "modality": "VIB", "verdict": verdict,
            "sampled": False, "checker_version": "1.1", "checked_at": "t",
            "items": []}


def test_parse_verdict_pass(tmp_path):
    v, doc = parse_verdict(_report(tmp_path, [_entry("pass")]))
    assert v == "pass"
    assert doc["checked"] == 1


def test_parse_verdict_fail(tmp_path):
    v, _ = parse_verdict(_report(tmp_path, [_entry("fail")]))
    assert v == "fail"


def test_parse_verdict_no_bin_raises(tmp_path):
    with pytest.raises(ValueError):
        parse_verdict(_report(tmp_path, [_entry("pass", "a.wav")]))


def test_parse_verdict_empty_raises(tmp_path):
    with pytest.raises(ValueError):
        parse_verdict(_report(tmp_path, []))


def test_run_noisecheck_cmd(monkeypatch, tmp_path):
    """命令形态：-m app.cli.noise_check --dir <dir> --json <report>，
    cwd=noisecheck 仓库根（-m 保证其内部 from app.core 可导入）。"""
    calls = {}

    class _Proc:
        returncode = 0
        stderr = ""

    def fake_run(cmd, cwd, capture_output, text, encoding, errors, timeout):
        calls["cmd"], calls["cwd"], calls["timeout"] = cmd, cwd, timeout
        return _Proc()

    monkeypatch.setattr("subprocess.run", fake_run)
    target = tmp_path / "validation"
    out = run_noisecheck(_task(), target, tmp_path / "r" / "report.json")
    assert calls["cmd"][1:] == ["-m", "app.cli.noise_check",
                                "--dir", str(target),
                                "--json", str(tmp_path / "r" / "report.json")]
    assert Path(calls["cwd"]).name == "noisecheck"
    assert calls["timeout"] == 300
    assert out == tmp_path / "r" / "report.json"


def test_run_noisecheck_nonzero_raises(monkeypatch, tmp_path):
    class _Proc:
        returncode = 2
        stderr = "boom"

    monkeypatch.setattr(
        "subprocess.run",
        lambda *a, **k: _Proc())
    with pytest.raises(RuntimeError, match="退出码 2"):
        run_noisecheck(_task(), tmp_path, tmp_path / "report.json")


def test_noisecheck_root_is_fdl_engine_sibling():
    assert (noisecheck_root() / "app" / "cli" / "noise_check.py").exists()
