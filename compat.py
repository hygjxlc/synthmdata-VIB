"""compat — 历史 run.json 兼容层（P2）。

`quality_schema_ver = "1.1"` 之前产出的 run.json 缺 `quality_schema_ver` /
`quality.physical_rules` / `quality.noisecheck_verdict`，且旧 `m6_pass_rate` 语义为
noisecheck 0/1 通过标志（非规则严重度加权通过率）。评估侧读取统一走本模块
`normalize_run_json`，不直接消费原始字段：

- 缺 `quality_schema_ver` → 兜底 `"1.0"`；
- legacy 判定 = 缺 `physical_rules` 且缺 `noisecheck_verdict` 且存在 `m6_pass_rate`：
  * `noisecheck_verdict` 由旧 0/1 标志映射（1.0→"pass" / 0.0→"fail" / 其它→"n/a"）；
  * `m6_pass_rate` 置 None（旧值不是加权通过率，不冒充新口径）；
  * 写 `compat = {legacy_schema: true, from_schema_ver: "1.0", legacy_m6_pass_rate_raw}`；
- 无论新旧，quality 缺失键补 None，保证下游 `q[key]` 可直取。
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

LEGACY_SCHEMA_VER = "1.0"

_QUALITY_KEYS = (
    "m6_pass_rate", "physical_rules", "noisecheck_verdict", "dist_alignment",
    "ai_detect_rate", "training_usability", "manual_check", "downstream_gain",
)


def _legacy_verdict(m) -> str:
    try:
        v = float(m)
    except (TypeError, ValueError):
        return "n/a"
    if v >= 0.5:
        return "pass"
    return "fail"


def normalize_run_json(d: dict) -> dict:
    """返回规范化副本（不改原对象）；缺失字段按上文规则补齐。"""
    out = copy.deepcopy(d)
    ver = out.get("quality_schema_ver")
    if ver is None:
        ver = LEGACY_SCHEMA_VER
    out["quality_schema_ver"] = str(ver)

    q = out.get("quality")
    if not isinstance(q, dict):
        q = {}
        out["quality"] = q

    legacy = ("physical_rules" not in q and "noisecheck_verdict" not in q
              and "m6_pass_rate" in q)
    if legacy:
        raw = q.get("m6_pass_rate")
        q["noisecheck_verdict"] = _legacy_verdict(raw)
        q["m6_pass_rate"] = None
        q["physical_rules"] = None
        out["compat"] = {
            "legacy_schema": True,
            "from_schema_ver": LEGACY_SCHEMA_VER,
            "legacy_m6_pass_rate_raw": raw,
            "note": "旧 m6_pass_rate 为 noisecheck 0/1 标志，已映射到 "
                    "noisecheck_verdict；加权通过率未知置 None",
        }
    for k in _QUALITY_KEYS:
        q.setdefault(k, None)
    return out


def normalize_file(path: str | Path) -> dict:
    """读 run.json 文件并规范化。"""
    p = Path(path)
    return normalize_run_json(json.loads(p.read_text(encoding="utf-8")))


def normalize_batch(runs) -> list[dict]:
    """批量规范化（元素可为 dict 或路径）。"""
    out = []
    for r in runs:
        if isinstance(r, (str, Path)):
            out.append(normalize_file(r))
        else:
            out.append(normalize_run_json(r))
    return out
