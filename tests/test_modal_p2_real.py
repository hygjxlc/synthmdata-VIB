"""P1/P2 真实数据测试：MMD / 模态特征层 / kNN / 坍缩 / 判别器 / 兼容 / 批次清单。

依赖真实数据：
- `samples/thermal_dcs_oxidation_fan_csv.parquet`（SCADA 氧化风机）
- `sample_real_out/wind_gen_bt_004.parquet` / `wind_gen_bt_005.parquet`（GEN-BT）
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

import batch
import compat
import modal_eval
import modal_features as mf
from gen_bt_sim.calibrate import calibrate as genbt_calibrate, calib_to_json as genbt_json
from scada_sim.calibrate import calibrate as scada_calibrate, calib_to_json as scada_json
from scada_sim.features import mmd_rbf

ROOT = Path(__file__).resolve().parents[1]
SCADA = ROOT / "samples" / "thermal_dcs_oxidation_fan_csv.parquet"
GENBT4 = ROOT / "sample_real_out" / "wind_gen_bt_004.parquet"
GENBT5 = ROOT / "sample_real_out" / "wind_gen_bt_005.parquet"
WIN, STRIDE = 1440, 600


def _windows(A: np.ndarray) -> np.ndarray:
    return np.stack([A[s:s + WIN] for s in range(0, len(A) - WIN + 1, STRIDE)])


def _scada_arrays():
    t = pq.read_table(SCADA)
    names = t.column_names
    arr = np.column_stack([t.column(i).to_numpy(zero_copy_only=False).astype(np.float64)
                           for i in range(t.num_columns)])
    cf = sorted(i for i, n in enumerate(names) if "CF001" in n and "UNIT6" in n)
    cg = sorted(i for i, n in enumerate(names) if "CG001" in n and "UNIT6" in n)
    return arr, cf, cg


@pytest.fixture(scope="module")
def scada_real():
    if not SCADA.is_file():
        pytest.skip("需要真实 SCADA Parquet")
    arr, cf, cg = _scada_arrays()
    A = arr[:, [i for pair in zip(cf, cg) for i in pair]]
    feats = np.stack([mf.extract("scada", w) for w in _windows(A)])
    return {"arr": arr, "cf": cf, "cg": cg, "feats": feats}


@pytest.fixture(scope="module")
def genbt_real():
    if not (GENBT4.is_file() and GENBT5.is_file()):
        pytest.skip("需要真实 GEN-BT Parquet")
    t4 = pq.read_table(GENBT4, columns=["BP", "BT"])
    t5 = pq.read_table(GENBT5, columns=["BP", "BT"])
    bp4 = t4.column("BP").to_numpy(zero_copy_only=False).astype(np.float64)
    bt4 = t4.column("BT").to_numpy(zero_copy_only=False).astype(np.float64)
    bp5 = t5.column("BP").to_numpy(zero_copy_only=False).astype(np.float64)
    bt5 = t5.column("BT").to_numpy(zero_copy_only=False).astype(np.float64)
    m4 = np.isfinite(bp4) & np.isfinite(bt4)
    bp4, bt4 = bp4[m4], bt4[m4]
    m5 = np.isfinite(bp5) & np.isfinite(bt5)
    bp5, bt5 = bp5[m5], bt5[m5]
    W = _windows(np.column_stack([bp4, bt4]))
    feats = np.stack([mf.extract("gen_bt", np.column_stack([
        np.zeros(len(w)), w[:, 0], np.zeros(len(w)), w[:, 1], np.zeros(len(w))]))
        for w in W])
    return {"bp": bp4, "bt": bt4, "bp5": bp5, "bt5": bt5, "feats": feats}


# ---------------------------------------------------------------- 1. 标定 + MMD
def test_calibrate_mmd_baseline_real(scada_real, genbt_real):
    sc = scada_calibrate(SCADA)
    ref = sc.reference_stats
    assert set(ref["mmd_samples"]) == {"11", "12", "13"}
    for u, rows in ref["mmd_samples"].items():
        assert len(rows) == 400 and len(rows[0]) == 2
    assert ref["baseline"]["mmd_max"] > 0.0
    json.dumps(scada_json(sc))                      # 必须可序列化

    gc = genbt_calibrate(GENBT4)
    gref = gc.reference
    assert len(gref["mmd_samples"]) == 400
    assert len(gref["mmd_samples"][0]) == 2
    assert gref["baseline"]["mmd"] > 0.0
    json.dumps(genbt_json(gc))


def test_mmd_discrimination_real(scada_real, genbt_real):
    arr = scada_real["arr"]
    u0 = np.column_stack([arr[:, scada_real["cf"][0]], arr[:, scada_real["cg"][0]]])
    half = len(u0) // 2
    rng = np.random.default_rng(0)
    noisy = u0 + rng.normal(0, 0.5, size=u0.shape) * u0.std(axis=0)
    halves = mmd_rbf(u0[:half], u0[half:])
    vs_noise = mmd_rbf(u0, noisy)
    assert 0.0 < halves < 0.1
    assert vs_noise > 5.0 * halves                 # 噪声扰动可辨
    assert mmd_rbf(u0, u0) < 0.01                  # 自身对照≈0

    J4 = np.column_stack([genbt_real["bp"], genbt_real["bt"]])
    J5 = np.column_stack([genbt_real["bp5"][:len(J4)], genbt_real["bt5"][:len(J4)]])
    assert 0.0 < mmd_rbf(J4[:len(J4) // 2], J4[len(J4) // 2:]) < 0.1
    assert mmd_rbf(J4[::10], J5[::10]) > 0.1       # 不同机组/文件可辨


# ---------------------------------------------------------------- 2. 模态特征层
def test_modal_features_dims_real(scada_real, genbt_real):
    assert mf.feature_spec("scada", 3)["dim"] == 27
    assert scada_real["feats"].shape[1] == 27
    assert np.isfinite(scada_real["feats"]).all()
    assert mf.feature_spec("gen_bt")["dim"] == 11
    assert genbt_real["feats"].shape[1] == 11
    assert np.isfinite(genbt_real["feats"]).all()
    assert len(mf.feature_names("scada", 3)) == 27 == len(set(mf.feature_names("scada", 3)))
    assert len(mf.feature_names("gen_bt")) == 11 == len(set(mf.feature_names("gen_bt")))


def test_knn_coverage_density_real(scada_real):
    R = scada_real["feats"]
    noise = R + np.random.default_rng(1).normal(0, 0.5, size=R.shape) * R.std(axis=0)
    self_ = mf.knn_metrics(R, R)
    other = mf.knn_metrics(R, noise)
    assert self_["coverage"] > 0.9 and self_["density"] > 1.0
    assert other["coverage"] < self_["coverage"] - 0.3
    assert other["density"] < self_["density"] * 0.5


def test_collapse_detection_real(scada_real, genbt_real):
    for key in ("feats",):
        R = scada_real[key]
        tile = np.repeat(R[:1], 20, axis=0) + np.random.default_rng(2).normal(
            0, 1e-4, size=(20, R.shape[1]))
        same = mf.collapse_metrics(R, R)
        assert same["collapsed"] is False
        assert same["mean_pairwise_ratio"] == pytest.approx(1.0)
        col = mf.collapse_metrics(R, tile)
        assert col["collapsed"] is True
        assert col["synth_effective_clusters"] == 1
        assert col["mean_pairwise_ratio"] < 0.05

        Rg = genbt_real["feats"]
        tile_g = np.repeat(Rg[:1], 20, axis=0) + np.random.default_rng(3).normal(
            0, 1e-4, size=(20, Rg.shape[1]))
        assert mf.collapse_metrics(Rg, Rg)["collapsed"] is False
        cg = mf.collapse_metrics(Rg, tile_g)
        assert cg["collapsed"] is True and cg["synth_effective_clusters"] == 1


# ---------------------------------------------------------------- 3. 判别不可分性 + 回填
def test_modal_eval_controls_and_identical_real(scada_real, genbt_real):
    for feats in (scada_real["feats"], genbt_real["feats"]):
        ev = modal_eval.evaluate(feats, feats)
        assert ev["controls"]["negative"]["ok"] is True
        assert ev["controls"]["positive"]["ok"] is True
        assert ev["valid"] is True
        assert ev["ai_detect_rate"] == pytest.approx(0.5, abs=0.02)  # 同分布不可分
        assert ev["s_disc"] == pytest.approx(1.0)


def test_backfill_quality_legacy_run():
    hist = {
        "task_id": "SYN-X", "status": "success",
        "quality": {
            "m6_pass_rate": 1.0,
            "dist_alignment": {"score": {"aggregate": 0.8},
                               "envelope_coverage": {"BP": 0.9, "BT": 0.7}},
        },
    }
    detect = {"ai_detect_rate": 0.52, "s_disc": 0.96}
    out = modal_eval.backfill_quality(hist, detect)
    q = out["quality"]
    assert q["ai_detect_rate"] == 0.52
    tu = q["training_usability"]
    assert tu["backfilled_by"] == "evaluator"
    assert set(tu["items"]) == {"discriminability", "alignment", "coverage"}
    assert tu["aggregate"] == pytest.approx(np.mean([0.96, 0.8, 0.8]))
    assert tu["worst"] == pytest.approx(0.8)
    assert "training_usability" not in hist["quality"]   # 原对象不改


# ---------------------------------------------------------------- 4. 兼容层
def test_compat_legacy_and_new():
    legacy = {
        "task_id": "SYN-OLD", "status": "success",
        "quality": {"m6_pass_rate": 1.0,
                    "dist_alignment": {"mode_tv": 0.01},
                    "ai_detect_rate": None},
    }
    n = compat.normalize_run_json(legacy)
    assert n["quality_schema_ver"] == "1.0"
    assert n["compat"]["legacy_schema"] is True
    assert n["compat"]["legacy_m6_pass_rate_raw"] == 1.0
    assert n["quality"]["noisecheck_verdict"] == "pass"
    assert n["quality"]["m6_pass_rate"] is None
    assert n["quality"]["physical_rules"] is None
    assert "training_usability" in n["quality"]

    zero = compat.normalize_run_json({"quality": {"m6_pass_rate": 0.0}})
    assert zero["quality"]["noisecheck_verdict"] == "fail"

    new = {"quality_schema_ver": "1.1",
           "quality": {"m6_pass_rate": 0.9, "physical_rules": {},
                       "noisecheck_verdict": "pass"}}
    n2 = compat.normalize_run_json(new)
    assert "compat" not in n2
    assert n2["quality"]["m6_pass_rate"] == 0.9


# ---------------------------------------------------------------- 5. 批次聚合清单
def test_batch_manifest_real_runs(scada_real, genbt_real):
    runs = [
        {"task_id": "SYN-G-1", "status": "success",
         "params": {"asset": {"template": "wind_gen_bt"}, "fault": {"type": "none"}},
         "quality": {"quality_schema_ver": "1.1", "m6_pass_rate": 1.0,
                     "noisecheck_verdict": "pass",
                     "dist_alignment": {"score": {"aggregate": 0.95}}},
         "labels": {"label": ["normal"]}},
        {"task_id": "SYN-G-2", "status": "rejected",
         "params": {"asset": {"template": "wind_gen_bt"},
                    "fault": {"type": "bearing_drift"}},
         "quality": {"quality_schema_ver": "1.1", "m6_pass_rate": 0.5,
                     "noisecheck_verdict": "fail",
                     "dist_alignment": {"score": {"aggregate": 0.4}}}},
        {"task_id": "SYN-S-1", "status": "success",
         "params": {"asset": {"template": "oxidation_fan"},
                    "fault": {"type": "sensor", "sensor_subtype": "spike"}},
         "quality": {"quality_schema_ver": "1.1", "m6_pass_rate": 0.8,
                     "noisecheck_verdict": "pass",
                     "dist_alignment": {"score": {"aggregate": 0.9}}},
         "labels": {"label": ["sensor.spike"]}},
    ]
    R = scada_real["feats"]
    tile = np.repeat(R[:1], 20, axis=0) + np.random.default_rng(2).normal(
        0, 1e-4, size=(20, R.shape[1]))
    man = batch.build_batch_manifest(
        runs,
        real_feats={"scada.oxidation_fan": R},
        synth_feats={"scada.oxidation_fan": tile})
    assert man["n_tasks"] == 3
    cats = man["categories"]
    assert set(cats) == {"wind.gen_bt", "scada.oxidation_fan"}
    g = cats["wind.gen_bt"]
    assert g["n_tasks"] == 2 and g["n_success"] == 1 and g["n_rejected"] == 1
    assert g["mean_m6_pass_rate"] == pytest.approx(0.75)
    assert g["mean_alignment_score"] == pytest.approx(0.675)
    assert g["conditions"] == {"normal": 1, "bearing_drift": 1}
    assert g["declared_conditions"] == ["bearing_drift", "normal"]
    assert g["small_sample"] is True                # 2 < min_samples 3
    s = cats["scada.oxidation_fan"]
    assert s["conditions"] == {"sensor.spike": 1}
    assert s["small_sample"] is True               # 1 < min_samples 3
    assert man["collapse"]["scada.oxidation_fan"]["collapsed"] is True
    json.dumps(man)                                # 可序列化
