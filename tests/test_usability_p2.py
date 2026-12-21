"""维度③ P1/P2：模态特征层 / MMD / 坍缩原料 / 判别不可分性 / 历史兼容 / 批次清单。

两层验证：
1. 合成/随机数据的契约单测（无外部依赖，快速）；
2. 真实数据实测（samples/thermal_dcs_oxidation_fan_csv.parquet、
   sample_real_out/wind_gen_bt_004.parquet 存在时运行，缺件 skip）。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import batch
import compat
import modal_eval as me
import modal_features as mf
from scada_sim.features import mmd_rbf

_ROOT = Path(__file__).resolve().parents[1]
_SCADA_REAL = _ROOT / "samples" / "thermal_dcs_oxidation_fan_csv.parquet"
_GENBT_REAL = _ROOT / "sample_real_out" / "wind_gen_bt_004.parquet"


def _rand(seed: int = 0, n: int = 120, d: int = 4) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=(n, d))


# ---------------------------------------------------------------- MMD

def test_mmd_rbf_self_zero_and_shift_positive():
    R = _rand(0, 200, 2)
    assert mmd_rbf(R, R) < 0.02
    assert mmd_rbf(R, R + 1.0) > 0.05
    assert mmd_rbf(R, R + 1.0) == pytest.approx(
        mmd_rbf(R + 1.0, R), rel=1e-9)          # 对称
    assert mmd_rbf(R[:2], R) == 0.0             # 样本不足 → 0


# ---------------------------------------------------------------- 模态特征层

def test_feature_spec_and_extract_finite():
    assert mf.feature_spec("scada", 3)["dim"] == 27 == len(mf.feature_names("scada", 3))
    assert mf.feature_spec("gen_bt")["dim"] == 11 == len(mf.feature_names("gen_bt"))
    rng = np.random.default_rng(1)
    n = 500
    X_sc = rng.normal(50.0, 5.0, size=(n, 6))
    X_sc[:50, [0, 2, 4]] = rng.normal(5000.0, 100.0, size=(50, 3))   # RUN 段
    X_sc[:20, [1, 3, 5]] = 60.0                                        # RUN 导叶
    f = mf.extract("scada", X_sc)
    assert f.shape == (27,) and np.isfinite(f).all()
    # 每台三态占比和 ≈ 1
    for k in range(3):
        assert f[9 * k:9 * k + 3].sum() == pytest.approx(1.0)

    X_g = np.column_stack([
        rng.normal(8.0, 1.0, n), rng.normal(1200.0, 200.0, n),
        rng.normal(0.1, 0.01, n), rng.normal(60.0, 2.0, n),
        rng.normal(20.0, 1.0, n)])
    g = mf.extract("gen_bt", X_g)
    assert g.shape == (11,) and np.isfinite(g).all()
    with pytest.raises(ValueError):
        mf.extract("unknown", X_g)


def test_knn_metrics_self_beats_noise():
    R = _rand(2, 120, 5)
    noise = R + np.random.default_rng(3).normal(0, 0.5, size=R.shape) * R.std(axis=0)
    a = mf.knn_metrics(R, R)
    b = mf.knn_metrics(R, noise)
    assert a["coverage"] > 0.8 and a["coverage"] > b["coverage"]
    assert a["density"] >= 1.0


def test_collapse_metrics_detects_copied_batch():
    R = _rand(4, 120, 5)
    tile = np.repeat(R[:1], 20, axis=0) + \
        np.random.default_rng(5).normal(0, 1e-4, size=(20, R.shape[1]))
    same = mf.collapse_metrics(R, R)
    assert same["collapsed"] is False
    assert same["mean_pairwise_ratio"] == pytest.approx(1.0)
    assert same["cluster_ratio"] == pytest.approx(1.0)
    coll = mf.collapse_metrics(R, tile)
    assert coll["collapsed"] is True
    assert coll["cluster_ratio"] < 0.5
    assert coll["mean_pairwise_ratio"] < 0.5


# ---------------------------------------------------------------- 判别不可分性

def test_discriminate_same_distribution_and_controls():
    R = _rand(6, 150, 4)
    ev = me.evaluate(R, R, seeds=(0, 1), folds=3)
    assert ev["ai_detect_rate"] == pytest.approx(0.5, abs=0.12)
    assert ev["s_disc"] == pytest.approx(1.0, abs=0.3)
    assert ev["valid"] is True
    assert ev["controls"]["negative"]["ok"] is True
    assert ev["controls"]["positive"]["ok"] is True

    # 明显偏移的合成集：判别率应显著高于 0.5
    ev2 = me.discriminate(R, R + 1.0, seeds=(0, 1), folds=3)
    assert ev2["ai_detect_rate"] > 0.75
    assert ev2["s_disc"] < 0.5


def test_discriminate_too_small():
    res = me.discriminate(np.zeros((3, 2)), np.zeros((3, 2)))
    assert res["ai_detect_rate"] is None and res["n_folds"] == 0


def test_backfill_quality_copy():
    run = {"task_id": "T", "quality": {
        "dist_alignment": {"score": {"aggregate": 0.9},
                           "envelope_coverage": {"u": {"cf": 0.8}}},
        "ai_detect_rate": None}}
    detect = {"ai_detect_rate": 0.5, "s_disc": 1.0}
    out = me.backfill_quality(run, detect)
    assert out is not run and run["quality"]["ai_detect_rate"] is None
    assert out["quality"]["ai_detect_rate"] == 0.5
    tu = out["quality"]["training_usability"]
    assert tu["backfilled_by"] == "evaluator"
    assert tu["items"] == {"discriminability": 1.0, "alignment": 0.9,
                           "coverage": 0.8}
    assert tu["aggregate"] == pytest.approx(np.mean([1.0, 0.9, 0.8]))
    assert tu["worst"] == pytest.approx(0.8)


# ---------------------------------------------------------------- 历史兼容 / 批次清单

def test_compat_legacy_and_new_schema():
    legacy = {"task_id": "OLD", "quality": {"m6_pass_rate": 1.0}}
    n = compat.normalize_run_json(legacy)
    assert "quality_schema_ver" not in legacy              # 不改原对象
    assert n["quality_schema_ver"] == "1.0"
    assert n["quality"]["noisecheck_verdict"] == "pass"
    assert n["quality"]["m6_pass_rate"] is None
    assert n["compat"]["legacy_schema"] is True
    assert n["compat"]["legacy_m6_pass_rate_raw"] == 1.0
    for k in compat._QUALITY_KEYS:
        assert k in n["quality"]

    new = {"quality_schema_ver": "1.1",
           "quality": {"m6_pass_rate": 0.9, "physical_rules": {},
                       "noisecheck_verdict": "pass"}}
    nn = compat.normalize_run_json(new)
    assert nn["quality_schema_ver"] == "1.1"
    assert nn["quality"]["m6_pass_rate"] == 0.9
    assert "compat" not in nn


def _run(tid: str, tpl: str, fault: str, m6=0.9, align=0.8) -> dict:
    return {
        "task_id": tid, "status": "success", "quality_schema_ver": "1.1",
        "params": {"asset": {"template": tpl},
                   "fault": {"type": fault}},
        "quality": {"m6_pass_rate": m6, "noisecheck_verdict": "pass",
                    "dist_alignment": {"score": {"aggregate": align}}},
        "labels": {"label": [] if fault == "none" else [fault]},
    }


def test_batch_manifest_summary_and_collapse(tmp_path):
    runs = [
        _run("G1", "wind_gen_bt", "none", m6=0.9),
        _run("G2", "wind_gen_bt", "bearing_drift", m6=0.7),
        _run("G3", "wind_gen_bt", "none", m6=0.8),
        _run("S1", "oxidation_fan", "none"),
        _run("X1", "unknown_tpl", "none"),
    ]
    R = _rand(7, 100, 5)
    tile = np.repeat(R[:1], 10, axis=0) + \
        np.random.default_rng(8).normal(0, 1e-4, size=(10, 5))
    man = batch.build_batch_manifest(
        runs,
        real_feats={"wind.gen_bt": R, "scada.oxidation_fan": R},
        synth_feats={"wind.gen_bt": R, "scada.oxidation_fan": tile})
    assert man["n_tasks"] == 5
    wg = man["categories"]["wind.gen_bt"]
    assert wg["n_tasks"] == 3 and wg["n_success"] == 3
    assert wg["conditions"] == {"normal": 2, "bearing_drift": 1}
    assert wg["declared_conditions"] == ["bearing_drift", "normal"]
    assert wg["mean_m6_pass_rate"] == pytest.approx(0.8)
    assert wg["small_sample"] is False
    sc = man["categories"]["scada.oxidation_fan"]
    assert sc["n_tasks"] == 1 and sc["small_sample"] is True
    assert "unknown" in man["categories"]
    assert man["collapse"]["wind.gen_bt"]["collapsed"] is False
    assert man["collapse"]["scada.oxidation_fan"]["collapsed"] is True
    p = batch.write_batch_manifest(man, tmp_path / "batch_manifest.json")
    assert p.is_file()


def test_batch_condition_of_sensor_subtype():
    r = _run("S2", "oxidation_fan", "sensor")
    r["params"]["fault"]["sensor_subtype"] = "spike"
    assert batch.condition_of(r) == "sensor.spike"


# ---------------------------------------------------------------- 真实数据实测

@pytest.mark.skipif(not _SCADA_REAL.is_file(), reason="缺真实 SCADA 标定源")
def test_real_scada_modal_pipeline():
    import pyarrow.parquet as pq
    t = pq.read_table(_SCADA_REAL)
    names = t.column_names
    arr = np.column_stack([
        t.column(i).to_numpy(zero_copy_only=False).astype(np.float64)
        for i in range(t.num_columns)])
    cf = sorted(i for i, n in enumerate(names)
                if any(f"{u}CF001" in n for u in ("11", "12", "13")))
    cg = sorted(i for i, n in enumerate(names)
                if any(f"{u}CG001" in n for u in ("11", "12", "13")))
    A = arr[:, [i for pair in zip(cf, cg) for i in pair]]
    win, stride = 1440, 1440
    W = np.stack([A[s:s + win] for s in range(0, len(A) - win + 1, stride)])
    F = np.stack([mf.extract("scada", w) for w in W])
    assert F.shape[1] == 27 and np.isfinite(F).all()
    knn = mf.knn_metrics(F, F)
    assert knn["coverage"] > 0.8 and knn["density"] >= 1.0
    tile = np.repeat(F[:1], 12, axis=0) + \
        np.random.default_rng(0).normal(0, 1e-4, size=(12, F.shape[1]))
    assert mf.collapse_metrics(F, tile)["collapsed"] is True
    ev = me.evaluate(F, F, seeds=(0, 1), folds=3)
    assert ev["valid"] is True
    assert ev["ai_detect_rate"] == pytest.approx(0.5, abs=0.12)
    # MMD：同段两半 < 不同源
    half = len(A) // 2
    assert mmd_rbf(A[:half], A[half:]) > 0.0


@pytest.mark.skipif(not _GENBT_REAL.is_file(), reason="缺真实 gen_bt 标定源")
def test_real_genbt_modal_pipeline():
    import pyarrow.parquet as pq
    t = pq.read_table(_GENBT_REAL, columns=["BP", "BT"])
    bp = t.column("BP").to_numpy(zero_copy_only=False).astype(np.float64)
    bt = t.column("BT").to_numpy(zero_copy_only=False).astype(np.float64)
    m = np.isfinite(bp) & np.isfinite(bt)
    bp, bt = bp[m], bt[m]
    W = np.stack([np.column_stack([
        np.zeros(1440), bp[s:s + 1440], np.zeros(1440),
        bt[s:s + 1440], np.zeros(1440)])
        for s in range(0, len(bp) - 1440 + 1, 1440)])
    F = np.stack([mf.extract("gen_bt", w) for w in W])
    assert F.shape[1] == 11 and np.isfinite(F).all()
    assert mf.knn_metrics(F, F)["coverage"] > 0.8
    ev = me.evaluate(F, F, seeds=(0, 1), folds=3)
    assert ev["valid"] is True and ev["ai_detect_rate"] == pytest.approx(0.5, abs=0.12)
    tile = np.repeat(F[:1], 10, axis=0) + \
        np.random.default_rng(1).normal(0, 1e-4, size=(10, F.shape[1]))
    assert mf.collapse_metrics(F, tile)["collapsed"] is True
    a = np.column_stack([bp, bt])
    assert mmd_rbf(a[:len(a) // 2], a[len(a) // 2:]) > 0.0
