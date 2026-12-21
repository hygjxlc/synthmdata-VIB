"""归档：Parquet 落盘（复用 FDL converter）+ EVT 挂接 + indicator=1 +
Switch10 run.json（方案 §5.2 权威示例同构六项字段）。"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy.signal
import scipy.stats

from . import ALGORITHM_VERSION, CALIBER_VER
from .task import TaskConfig
from .writeback import VIB_FDL

_ROOT = Path(__file__).resolve().parents[1]


def evt_id_of(task: TaskConfig) -> str:
    """task_id SYN-VIB-20260916-001 → EVT_SYN_20260916_001（规格 §五）。"""
    parts = task.task_id.split("-")  # [SYN, VIB, 20260916, 001]
    return f"EVT_{parts[0]}_{parts[2]}_{parts[3]}"


def dist_alignment(real: np.ndarray, synth: np.ndarray,
                   fs: float) -> dict[str, float]:
    """对齐层指标：PSD Wasserstein + Hilbert 包络直方图 KL（规格 §七）。"""
    _, pr = scipy.signal.welch(real, fs, nperseg=2048)
    _, ps = scipy.signal.welch(synth, fs, nperseg=2048)
    psd_wass = float(scipy.stats.wasserstein_distance(pr, ps))
    er = np.abs(scipy.signal.hilbert(real))
    es = np.abs(scipy.signal.hilbert(synth))
    lo = min(float(er.min()), float(es.min()))
    hi = max(float(er.max()), float(es.max()))
    hr, _ = np.histogram(er, bins=32, range=(lo, hi), density=True)
    hs, _ = np.histogram(es, bins=32, range=(lo, hi), density=True)
    eps = 1e-12
    hist_kl = float(np.sum(hr * np.log((hr + eps) / (hs + eps))))
    return {"psd_wass": psd_wass, "hist_kl": hist_kl}


def build_run_json(task: TaskConfig, verdict: str, alignment: dict,
                   status: str, reject_reason: str | None,
                   generated_refs: list[str],
                   gate_summary: dict | None = None,
                   mechanism: dict | None = None) -> dict:
    """Switch10 运行档案：六项字段（task_id/config_ver/algorithm/
    input_samples/params/quality）+ status/reject_reason/generated_refs/
    occurred_at（规格 §四.3，与方案 §5.2 权威示例同构）。

    gate_summary：G0–G4 闸门逐项结果（P1 起）。为 None 时不写该字段，
    旧档案格式不变。

    algorithm 为 `{name, version}` 对象（version 取生成器代码常量），
    另含 caliber_ver（口径版本）与 quality.training_usability 占位。
    """
    quality = {
        "m6_pass_rate": 1.0 if verdict == "pass" else 0.0,
        "dist_alignment": alignment,
        "ai_detect_rate": None,
        "training_usability": None,
        "manual_check": None,
        "downstream_gain": None,
    }
    if gate_summary is not None:
        quality["gates"] = gate_summary
    return {
        "task_id": task.task_id,
        "config_ver": task.config_ver,
        "caliber_ver": CALIBER_VER,
        "algorithm": {"name": task.algorithm, "version": ALGORITHM_VERSION},
        "input_samples": {
            "seed_set": [task.synthesis.seed],
            "sample_ref": task.calibration.source,
            "conditions": {
                "shaft_rpm": task.operating.shaft_rpm,
                "sample_rate_hz": task.operating.sample_rate_hz,
                "duration_s": task.operating.duration_s,
            },
        },
        "params": {
            # EC 族无轴承几何：写 null 而不是 omit，保持 params 键结构稳定
            "bearing": (task.bearing.model_dump()
                        if task.bearing is not None else None),
            "fault": task.fault.model_dump(),
            "operating": task.operating.model_dump(),
            "synthesis": task.synthesis.model_dump(),
            "acquisition": task.acquisition.model_dump(),
            # EC 字段只在 EC 任务上出现：BD 的 run.json 保持逐字节不变
            **({"ec": task.ec.model_dump()} if task.ec is not None else {}),
            # 多模态字段只在模态任务上出现：BD/EC 的 run.json 保持逐字节不变
            **({"mode": task.mode.model_dump()}
               if task.mode is not None else {}),
            **({"mechanism": mechanism} if mechanism else {}),
        },
        "quality": quality,
        "status": status,
        "reject_reason": reject_reason,
        "generated_refs": generated_refs,
        "occurred_at": datetime.now(timezone.utc).isoformat(),
    }


def build_descriptor(task: TaskConfig) -> dict:
    """EVT 描述文件：indicator=1 + task_id + config_ver + algorithm
    （<id> 与 EVT_ID 同值；预留标注字段形态，C3 接入时填充）。"""
    return {
        "event_id": evt_id_of(task),
        "generated_data_indicator": 1,
        "task_id": task.task_id,
        "config_ver": task.config_ver,
        "algorithm": {"name": task.algorithm, "version": ALGORITHM_VERSION},
        "modality": task.modality,
        "annotation_method": None,
        "annotator": None,
        "label": [],
    }


def archive(task: TaskConfig, bin_path: str | Path, verdict: str,
            alignment: dict, status: str, reject_reason: str | None,
            report_path: str | Path,
            gate_summary: dict | None = None,
            mechanism: dict | None = None) -> dict[str, str]:
    """⑤ 归档：.bin → Parquet（FDL converter 同源 schema）→ EVT 描述文件
    → audit/<task_id>.run.json。三件套任一缺件抛 RuntimeError（失败即停）。"""
    from app.fdl.converter import convert
    from app.fdl.field_reader import parse_file
    from app.fdl.validator import load_and_validate

    out_root = Path(task.output.root)
    if not out_root.is_absolute():
        # 相对 root（如 demo 的 synthetic）基于 synthmdata 根解析，
        # 与 pipeline 传入的绝对 bin_path/report_path 保持同基
        out_root = _ROOT / out_root
    task_dir = out_root / task.task_id
    evt_dir = task_dir / evt_id_of(task)
    evt_dir.mkdir(parents=True, exist_ok=True)

    # 1) Parquet 落盘：写回 .bin 经 FDL 读方向解析 → converter 转换
    fdl = load_and_validate(str(_ROOT / VIB_FDL))
    parsed = parse_file(str(bin_path), fdl)
    convert(parsed, fdl, evt_dir, file_name="unused")
    parquet_path = evt_dir / "vibration_ad_raw.parquet"
    schema_path = evt_dir / "vibration_ad_raw.schema.json"

    # 2) EVT 挂接：descriptors/<EVT_ID>.json（indicator=1）
    desc_path = evt_dir / "descriptors" / f"{evt_id_of(task)}.json"
    desc_path.parent.mkdir(parents=True, exist_ok=True)
    desc_path.write_text(
        json.dumps(build_descriptor(task), ensure_ascii=False, indent=2),
        encoding="utf-8")

    # 3) Switch10 运行档案：audit/<task_id>.run.json（证据外链 refs）
    refs = [
        str(parquet_path.relative_to(out_root)).replace("\\", "/"),
        str(desc_path.relative_to(out_root)).replace("\\", "/"),
        str(Path(bin_path).relative_to(out_root)).replace("\\", "/"),
    ]
    if Path(report_path).exists():
        refs.append(str(Path(report_path).relative_to(out_root))
                    .replace("\\", "/"))
    run_json = build_run_json(task, verdict, alignment, status,
                              reject_reason, refs, gate_summary, mechanism)
    run_path = task_dir / "audit" / f"{task.task_id}.run.json"
    run_path.parent.mkdir(parents=True, exist_ok=True)
    run_path.write_text(
        json.dumps(run_json, ensure_ascii=False, indent=2), encoding="utf-8")

    # 三件套结构检查（缺件即停）
    for p in (parquet_path, schema_path, desc_path, run_path):
        if not p.exists():
            raise RuntimeError(f"归档缺件: {p.relative_to(out_root)}")
    return {"parquet": str(parquet_path), "schema": str(schema_path),
            "descriptor": str(desc_path), "run_json": str(run_path)}
