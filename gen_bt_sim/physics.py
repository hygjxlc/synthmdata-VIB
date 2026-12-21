"""gen_bt_sim.physics — 业务物理规则适配层（规则 YAML → 通道列字典）。

规则 YAML（`rules/modal/scada_wind_gen_bt.yaml`）以物理列名（BP/BS/BT/BU/A1）
声明变量，故本层只做「X 矩阵列 → 物理列名」的命名映射 + 有限性校验；求值引擎
与白名单函数全部复用 `scada_sim.physics_rules`（口径只此一份）。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from scada_sim.physics_rules import evaluate_rules_detail, rule_violations

_ROOT = Path(__file__).resolve().parents[1]       # synthmdata 根
DEFAULT_RULES_PATH = _ROOT / "rules" / "modal" / "scada_wind_gen_bt.yaml"


def channel_cols(X: np.ndarray, template) -> dict[str, np.ndarray]:
    """X（n × 数据列）→ {物理列名: 列向量}（列名取模板声明，不按位置硬编码）。"""
    idx = template.all_channel_indices()
    return {c: np.asarray(X[:, i], dtype=np.float64) for c, i in idx.items()}


def nonfinite_columns(X: np.ndarray, template) -> list[str]:
    """非有限值列名（NaN/Inf 会让规则求值静默偏差，生成侧必须为零）。"""
    return [c for c, v in channel_cols(X, template).items()
            if not np.all(np.isfinite(v))]


def violations_of(X: np.ndarray, template,
                  rules_path: str | Path | None = None) -> list[dict]:
    """对产物矩阵求规则违规集（[{id, rule_id, message, severity, position}]）。"""
    return rule_violations(channel_cols(X, template),
                           rules_path or DEFAULT_RULES_PATH)


def evaluate_of(X: np.ndarray, template,
                rules_path: str | Path | None = None, *,
                expected_ids=(), mode: str | None = "accept") -> dict:
    """对产物矩阵求逐条求值明细（含严重度加权 score）。

    expected_ids 命中项按预期故障豁免（exempted）；mode 按 rules YAML 的
    usage.modes 过滤规则集（缺省 accept = 验收口径）。
    """
    return evaluate_rules_detail(channel_cols(X, template),
                                 rules_path or DEFAULT_RULES_PATH,
                                 expected_ids=expected_ids, mode=mode)
