"""batch — 批次聚合清单（P2）。

把同一批次（多任务 run.json）汇总为一个 `batch_manifest.json`：

- 按 `categories.yaml` 的 `asset_template` 归类（氧化风机 / 风电发电机）；
- 每类聚合：任务数、成功/拒样数、`m6_pass_rate` 均值、对齐 `score.aggregate`
  均值、工况 `condition` 分布、标签分布；
- 批次级坍缩原料：给定各分类的真实/合成特征矩阵（`modal_features.extract` 产物）
  时，输出平均成对距离 / 有效簇数对比（`modal_features.collapse_metrics`）。

任务级台账（`categories_manifest.json`）由归档侧逐任务增量维护；本模块是
**跨任务只读汇总**，不修改任何 run 产物。
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

try:                                    # 包内相对导入 / 脚本直跑兼容
    from .compat import normalize_file, normalize_run_json
    from .modal_features import collapse_metrics
except ImportError:                     # pragma: no cover
    from compat import normalize_file, normalize_run_json
    from modal_features import collapse_metrics

_ROOT = Path(__file__).resolve().parent
BATCH_SCHEMA_VER = "1.0"


def load_categories(path: str | Path | None = None) -> dict:
    """读类别清单台账（缺省 synthmdata/categories.yaml）。"""
    p = Path(path) if path else _ROOT / "categories.yaml"
    return yaml.safe_load(p.read_text(encoding="utf-8")) or {}


def condition_of(run: dict) -> str:
    """run.json → 工况/故障条件 id（normal / <fault_type> / sensor.<subtype>）。"""
    f = (run.get("params") or {}).get("fault") or {}
    ft = str(f.get("type") or "none")
    if ft == "none":
        return "normal"
    if ft == "sensor":
        sub = str(f.get("sensor_subtype") or "unknown")
        return f"sensor.{sub}"
    return ft


def category_of(run: dict, categories: dict) -> str:
    """按 asset_template 归类；未登记模板归 "unknown"。"""
    tpl = ((run.get("params") or {}).get("asset") or {}).get("template")
    for c in categories.get("categories") or []:
        if c.get("asset_template") == tpl:
            return str(c.get("id"))
    return "unknown"


def _num(x) -> float | None:
    try:
        if x is None:
            return None
        return float(x)
    except (TypeError, ValueError):
        return None


def _alignment_score(run: dict) -> float | None:
    da = (run.get("quality") or {}).get("dist_alignment")
    if isinstance(da, dict):
        sc = da.get("score")
        if isinstance(sc, dict):
            return _num(sc.get("aggregate"))
        return _num(sc)                      # 兼容旧版数值型 score
    return None


def summarize_runs(runs: list[dict], categories: dict | None = None) -> dict:
    """纯函数：规范化后的 run.json 列表 → 批次清单 dict（不含坍缩原料）。"""
    cats = categories if categories is not None else load_categories()
    cats = [c.to_dict() if hasattr(c, "to_dict") else c
            for c in (cats.get("categories") or [])]
    cat_defs = {str(c.get("id")): c for c in cats}

    tasks: list[dict] = []
    groups: dict[str, list[dict]] = {}
    for raw in runs:
        r = normalize_run_json(raw)
        cid = category_of(r, {"categories": cats})
        cond = condition_of(r)
        q = r.get("quality") or {}
        row = {
            "task_id": r.get("task_id"),
            "category": cid,
            "condition": cond,
            "status": r.get("status"),
            "quality_schema_ver": r.get("quality_schema_ver"),
            "m6_pass_rate": _num(q.get("m6_pass_rate")),
            "noisecheck_verdict": q.get("noisecheck_verdict"),
            "alignment_score": _alignment_score(r),
            "labels": list(r.get("labels", {}).get("label", []))
            if isinstance(r.get("labels"), dict) else [],
        }
        tasks.append(row)
        groups.setdefault(cid, []).append(row)
    tasks.sort(key=lambda t: str(t.get("task_id")))

    summary: dict[str, dict] = {}
    for cid, rows in sorted(groups.items()):
        m6 = [r["m6_pass_rate"] for r in rows if r["m6_pass_rate"] is not None]
        al = [r["alignment_score"] for r in rows if r["alignment_score"] is not None]
        conds: dict[str, int] = {}
        labels: dict[str, int] = {}
        for r in rows:
            conds[r["condition"]] = conds.get(r["condition"], 0) + 1
            for lb in r["labels"]:
                labels[lb] = labels.get(lb, 0) + 1
        status_counts: dict[str, int] = {}
        for r in rows:
            s = str(r["status"])
            status_counts[s] = status_counts.get(s, 0) + 1
        definition = cat_defs.get(cid) or {}
        declared = [t.get("condition") for t in (definition.get("tasks") or [])]
        summary[cid] = {
            "n_tasks": len(rows),
            "status_counts": status_counts,
            "n_success": status_counts.get("success", 0),
            "n_rejected": status_counts.get("rejected", 0),
            "n_failed": status_counts.get("failed", 0),
            "mean_m6_pass_rate": float(np.mean(m6)) if m6 else None,
            "mean_alignment_score": float(np.mean(al)) if al else None,
            "conditions": conds,
            "labels": labels,
            "declared_conditions": sorted({c for c in declared if c}),
            "min_samples": definition.get("min_samples"),
            "small_sample": (len(rows) < int(definition.get("min_samples", 0))
                             if definition.get("min_samples") else None),
        }
    return {
        "schema_ver": BATCH_SCHEMA_VER,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "n_tasks": len(tasks),
        "categories": summary,
        "tasks": tasks,
    }


def collapse_by_category(real_by_cat: dict[str, np.ndarray],
                         synth_by_cat: dict[str, np.ndarray]) -> dict[str, dict]:
    """批次级坍缩原料：{类: real_feats / synth_feats → collapse_metrics}。"""
    out: dict[str, dict] = {}
    for cid in sorted(set(real_by_cat) & set(synth_by_cat)):
        out[str(cid)] = collapse_metrics(real_by_cat[cid], synth_by_cat[cid])
    return out


def build_batch_manifest(run_paths: list[str | Path] | list[dict], *,
                         categories_path: str | Path | None = None,
                         real_feats: dict[str, np.ndarray] | None = None,
                         synth_feats: dict[str, np.ndarray] | None = None) -> dict:
    """多 run 汇总：读 run.json（路径或 dict）→ 批次清单（可选坍缩原料）。"""
    cats = load_categories(categories_path)
    runs: list[dict] = []
    for item in run_paths:
        runs.append(normalize_file(item) if isinstance(item, (str, Path))
                    else normalize_run_json(item))
    manifest = summarize_runs(runs, cats)
    manifest["collapse"] = (collapse_by_category(real_feats, synth_feats)
                            if real_feats and synth_feats else {})
    return manifest


def write_batch_manifest(manifest: dict, out_path: str | Path) -> Path:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                 encoding="utf-8")
    return p
