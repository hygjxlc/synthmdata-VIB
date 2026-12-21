"""scada_sim.physics_rules — 业务物理规则的白名单 AST 求值器（§14#5 锁定）。

安全设计：不使用 eval/exec；ast.parse(mode="eval") + 节点/函数双白名单；
预置变量仅通道数组（SCADA：CF001..CF003 / CG001..CG003；gen_bt 经适配层
映射为 BP/BS/BT/BU/A1）。
规则语义：constraint 成立 = 合法；不成立 = 违规项（id/message/severity/position）。
空集合语义：无 RUN 段 / 无 True 段 / 无低值帧 → 相关聚合按"不违规"处理
（min_run_length → +inf、maxv 空 → -inf、within 空 → True）。

维度② 物理一致性（m14-eval §4.2）：
- `within` 返回逐元素掩码（不再压成标量），违规时可定位到帧区间；
- `evaluate_detail` 逐条遍历 trigger → constraint → severity，输出
  `{rules, pass_rate, raw_score, score, violations}`，其中 `score` 为严重度加权
  通过率（权重由规则 YAML 顶层 `scoring.weights` 声明，缺省 error=3 / warning=1）；
- `trigger` 非 always 时先求值，不成立则该条 skipped（不计入分母）；
- `expected_ids` 命中项（预期故障触发）保留违规留痕并标 `exempted`，不计入 score
  分母（`raw_score` 仍按未豁免口径计算，便于评估侧还原原始违规率）；
- 规则 YAML 顶层可声明 `version/device/usage/coverage`，引擎输出 `rules_ver` /
  `rules_coverage`（"已落 N/目标 50"）指针与逐条 `action/scope/trigger` 明细。
"""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import yaml

DEFAULT_RULES_PATH = (Path(__file__).resolve().parents[1]
                      / "rules" / "modal" / "scada_oxidation_fan.yaml")

# 严重度权重（规则 YAML 顶层 scoring.weights 可覆盖）
DEFAULT_WEIGHTS = {"error": 3.0, "warning": 1.0}
_MAX_POSITION_RANGES = 5      # position.ranges 最多保留前 N 段（防超大 JSON）


class RuleError(ValueError):
    """规则表达式非法（语法 / 未授权节点 / 未定义变量 / 未授权函数）。"""


# ---------------------------------------------------------------- 白名单函数

def _runs_of(mask: np.ndarray) -> list[tuple[int, int]]:
    """True 段的 [起, 止] 闭区间列表（向量化）。"""
    m = np.asarray(mask, dtype=bool).ravel()
    idx = np.flatnonzero(m)
    if idx.size == 0:
        return []
    br = np.flatnonzero(np.diff(idx) != 1)
    st = np.concatenate(([0], br + 1))
    en = np.concatenate((br, [idx.size - 1]))
    return [(int(idx[a]), int(idx[b])) for a, b in zip(st, en)]


def _max_run(mask) -> int:
    runs = _runs_of(mask)
    return max((b - a + 1 for a, b in runs), default=0)


def _min_run(mask) -> float:
    runs = _runs_of(mask)
    return float(min(b - a + 1 for a, b in runs)) if runs else float("inf")


def _long_standby_mask(cf, min_len: int = 60) -> np.ndarray:
    """CF 处于低值（≤100）且连续 ≥ min_len 分钟的帧掩码。"""
    low = np.asarray(cf, dtype=np.float64) <= 100.0
    out = np.zeros(low.size, dtype=bool)
    for a, b in _runs_of(low):
        if b - a + 1 >= int(min_len):
            out[a:b + 1] = True
    return out


WHITELIST = {
    # 逐元素掩码（规则可组合 & / |，违规时可定位帧区间）
    "within": lambda x, lo, hi: (np.asarray(x) >= lo) & (np.asarray(x) <= hi),
    "quantile": lambda x, q: float(np.quantile(x, q)) if np.size(x) else float("inf"),
    "maxv": lambda x: float(np.max(x)) if np.size(x) else float("-inf"),
    "minv": lambda x: float(np.min(x)) if np.size(x) else float("inf"),
    "between": lambda x, lo, hi: (np.asarray(x) > lo) & (np.asarray(x) < hi),
    "ratio": lambda m: float(np.mean(m)) if np.size(m) else 0.0,
    "count": lambda m: int(np.sum(m)),
    "max_run_length": lambda m: _max_run(m),
    "min_run_length": lambda m: _min_run(m),
    "max_abs_diff": lambda x: float(np.max(np.abs(np.diff(x)))) if np.size(x) > 1 else 0.0,
    "long_standby": lambda cf, min_len=60: _long_standby_mask(cf, min_len),
}


# ---------------------------------------------------------------- AST 求值器

def _apply_binop(op, a, b):
    if isinstance(op, ast.BitAnd):
        return a & b
    if isinstance(op, ast.BitOr):
        return a | b
    if isinstance(op, ast.Add):
        return a + b
    if isinstance(op, ast.Sub):
        return a - b
    if isinstance(op, ast.Mult):
        return a * b
    if isinstance(op, ast.Div):
        return a / b
    raise RuleError(f"未授权运算符 {type(op).__name__}")


def _apply_cmp(op, a, b):
    if isinstance(op, ast.Gt):
        return a > b
    if isinstance(op, ast.GtE):
        return a >= b
    if isinstance(op, ast.Lt):
        return a < b
    if isinstance(op, ast.LtE):
        return a <= b
    if isinstance(op, ast.Eq):
        return a == b
    if isinstance(op, ast.NotEq):
        return a != b
    raise RuleError(f"未授权比较符 {type(op).__name__}")


class _Evaluator:
    def __init__(self, variables: dict[str, np.ndarray]):
        self.vars = variables

    def evaluate(self, expr: str):
        try:
            tree = ast.parse(str(expr), mode="eval")
        except SyntaxError as e:
            raise RuleError(f"规则表达式语法错误: {expr!r}（{e.msg}）") from None
        return self._node(tree.body)

    # ------------------------------------------------------------ 节点分派

    def _node(self, node):
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in self.vars:
                return self.vars[node.id]
            raise RuleError(f"未定义变量 {node.id!r}")
        if isinstance(node, ast.BoolOp):
            vals = [self._node(v) for v in node.values]
            acc = vals[0]
            for v in vals[1:]:
                acc = (acc & v) if isinstance(node.op, ast.And) else (acc | v)
            return acc
        if isinstance(node, ast.BinOp):
            return _apply_binop(node.op, self._node(node.left),
                                self._node(node.right))
        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.Not):
                return np.logical_not(self._node(node.operand))
            if isinstance(node.op, ast.USub):
                return -self._node(node.operand)
            raise RuleError(f"未授权一元运算符 {type(node.op).__name__}")
        if isinstance(node, ast.Compare):
            cur = self._node(node.left)
            for op, comp in zip(node.ops, node.comparators):
                nxt = self._node(comp)
                res = _apply_cmp(op, cur, nxt)
                if isinstance(res, np.ndarray):
                    if len(node.ops) > 1:
                        raise RuleError("不支持数组的链式比较")
                    return res
                if not bool(res):
                    return False
                cur = nxt
            return True
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in WHITELIST:
                name = getattr(node.func, "id", "?")
                raise RuleError(f"未授权函数 {name!r}")
            if node.keywords:
                raise RuleError("规则表达式不支持关键字参数")
            fn = WHITELIST[node.func.id]
            args = [self._node(a) for a in node.args]
            return fn(*args)
        if isinstance(node, ast.Subscript):
            base = self._node(node.value)
            if isinstance(node.slice, ast.Slice):
                lo = self._node(node.slice.lower) if node.slice.lower else None
                hi = self._node(node.slice.upper) if node.slice.upper else None
                return base[lo:hi]
            return base[self._node(node.slice)]
        if isinstance(node, ast.Tuple):
            return tuple(self._node(e) for e in node.elts)
        raise RuleError(f"禁止的语法节点 {type(node).__name__}")


def _truth(val) -> bool:
    """求值结果 → 布尔（数组按全帧成立口径）。"""
    if isinstance(val, np.ndarray):
        return bool(np.all(val))
    return bool(val)


def evaluate_constraint(expr: str, cols: dict[str, np.ndarray]) -> bool:
    """对通道列求值单条 constraint；返回是否成立（合法）。"""
    return _truth(_Evaluator(cols).evaluate(expr))


def _expr_vars(expr: str) -> list[str]:
    """表达式引用的变量名（排序去重；用于违规位置留痕）。"""
    try:
        tree = ast.parse(str(expr), mode="eval")
    except SyntaxError:
        return []
    return sorted({n.id for n in ast.walk(tree)
                   if isinstance(n, ast.Name)})


def _position_of(val, variables: list[str]) -> dict:
    """违规位置：数组掩码 → frames 区间；标量聚合 → aggregate。"""
    if isinstance(val, np.ndarray):
        m = np.asarray(val, dtype=bool).ravel()
        bad = np.flatnonzero(~m)
        if bad.size:
            runs = _runs_of(~m)
            return {
                "kind": "frames",
                "first_frame": int(bad[0]),
                "last_frame": int(bad[-1]),
                "n_frames": int(bad.size),
                "n_total": int(m.size),
                "ranges": [[int(a), int(b)]
                           for a, b in runs[:_MAX_POSITION_RANGES]],
                "variables": variables,
            }
    return {"kind": "aggregate", "variables": variables}


def _trigger_active(trigger, cols: dict[str, np.ndarray]) -> bool:
    """trigger 缺省/always → 参与求值；否则按表达式求值（不成立 = skipped）。"""
    if trigger is None:
        return True
    s = str(trigger).strip()
    if not s or s.lower() == "always":
        return True
    return _truth(_Evaluator(cols).evaluate(s))


# ---------------------------------------------------------------- 规则引擎

DEFAULT_RULES_TARGET = 50       # M6 规则库规模口径（rules_coverage = 已落/目标）


class RuleEngine:
    """规则集求值：成立 = 合法；返回违规集 / 逐条明细 + 严重度加权通过率。"""

    def __init__(self, rules: list[dict], weights: dict[str, float] | None = None,
                 *, meta: dict | None = None):
        self.rules = list(rules)
        self.weights = dict(DEFAULT_WEIGHTS)
        if weights:
            self.weights.update({str(k): float(v) for k, v in weights.items()})
        self.meta = dict(meta or {})
        self.device = str(self.meta.get("device") or "")
        self.version = str(self.meta.get("version") or "")
        self.usage = dict(self.meta.get("usage") or {})
        self.rules_ver = str(self.meta.get("rules_ver") or "")
        if not self.rules_ver and (self.device or self.version):
            self.rules_ver = f"{self.device or 'rules'}-v{self.version or '0'}"
        self.rules_total = int(self.meta.get("rules_total", len(self.rules)))
        self.rules_target = int(self.meta.get("rules_target") or DEFAULT_RULES_TARGET)

    @classmethod
    def load(cls, path=DEFAULT_RULES_PATH, *, mode: str | None = None) -> "RuleEngine":
        """加载规则 YAML。

        mode 给定（如 "accept"/"generate"）时按 `usage.modes` 过滤：规则级
        `usage.modes` 优先，缺省继承顶层 `usage.modes`；均未声明视为全模式可用。
        文件内总条数记入 `rules_total`（用于 rules_coverage 指针）。
        """
        p = Path(path)
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        rules = data.get("rules") if isinstance(data, dict) else data
        if not rules:
            raise RuleError(f"规则文件无 rules 列表: {p}")
        seen = set()
        for r in rules:
            for key in ("id", "constraint"):
                if key not in r:
                    raise RuleError(f"规则缺 {key!r} 字段: {r!r}")
            if r["id"] in seen:
                raise RuleError(f"规则 id 重复: {r['id']!r}")
            seen.add(r["id"])
        meta: dict = {}
        weights = None
        if isinstance(data, dict):
            meta = {
                "version": data.get("version"),
                "device": data.get("device"),
                "modality": data.get("modality"),
                "usage": data.get("usage") or {},
                "rules_ver": data.get("rules_ver"),
                "rules_total": len(rules),
            }
            cov = data.get("coverage") if isinstance(data.get("coverage"), dict) else {}
            if cov.get("target") is not None:
                meta["rules_target"] = int(cov["target"])
            scoring = data.get("scoring")
            if isinstance(scoring, dict) and isinstance(scoring.get("weights"), dict):
                weights = scoring["weights"]
        if mode is not None:
            default_modes = set((meta.get("usage") or {}).get("modes") or [])
            kept = []
            for r in rules:
                rm = set((r.get("usage") or {}).get("modes") or default_modes)
                if not rm or mode in rm:
                    kept.append(r)
            rules = kept
        return cls(rules, weights, meta=meta)

    def _violation(self, r: dict, val) -> dict:
        """单条违规项（含 position；id 与 rule_id 同值双写，兼容既有消费方）。"""
        rid = str(r["id"])
        return {"id": rid, "rule_id": rid,
                "message": str(r.get("message", "")),
                "severity": str(r.get("severity", "warning")),
                "position": _position_of(val, _expr_vars(r["constraint"]))}

    def evaluate(self, cols: dict[str, np.ndarray]) -> list[dict]:
        """违规集 [{id, rule_id, message, severity, position}]（trigger 不成立的跳过）。"""
        out: list[dict] = []
        for r in self.rules:
            if not _trigger_active(r.get("trigger"), cols):
                continue
            val = _Evaluator(cols).evaluate(r["constraint"])
            if not _truth(val):
                out.append(self._violation(r, val))
        return out

    def evaluate_detail(self, cols: dict[str, np.ndarray],
                        expected_ids=()) -> dict:
        """逐条求值明细 + 严重度加权通过率（m14-eval 维度② 原料）。

        - 每条：{id, name, category, action, scope, trigger, severity, weight,
                 passed, status, exempted, position, message}
          （status ∈ passed / failed / expected_failed / skipped）；
        - `expected_ids` 命中的违规项（预期故障语义）标 `exempted=true`，
          保留违规位置留痕但不计入 `score` 分母；`raw_score` 为未豁免口径；
        - `pass_rate` 为未加权条数通过率；`score` 为严重度加权通过率 ∈ [0,1]，
          归档为 quality.m6_pass_rate；被 trigger 跳过的条不计入分母；
        - 头部带 `rules_ver` / `rules_total` / `rules_target` / `rules_coverage`。
        """
        expected = {str(x) for x in expected_ids}
        rows: list[dict] = []
        violations: list[dict] = []
        total_w = passed_w = 0.0
        raw_total_w = raw_passed_w = 0.0
        n_passed = n_violated = n_exempted = n_skipped = 0
        for r in self.rules:
            rid = str(r["id"])
            sev = str(r.get("severity", "warning"))
            weight = float(self.weights.get(sev, 1.0))
            base = {"id": rid, "name": str(r.get("name", "")),
                    "category": str(r.get("category", "")),
                    "action": str(r.get("action", "reject")),
                    "scope": list(r.get("scope") or []),
                    "trigger": str(r.get("trigger", "always")),
                    "severity": sev, "weight": weight}
            if not _trigger_active(r.get("trigger"), cols):
                n_skipped += 1
                rows.append({**base, "passed": None, "status": "skipped",
                             "exempted": False, "position": None,
                             "message": ""})
                continue
            val = _Evaluator(cols).evaluate(r["constraint"])
            ok = _truth(val)
            raw_total_w += weight
            if ok:
                n_passed += 1
                passed_w += weight
                raw_passed_w += weight
                total_w += weight
                rows.append({**base, "passed": True, "status": "passed",
                             "exempted": False, "position": None,
                             "message": ""})
                continue
            v = self._violation(r, val)
            exempted = rid in expected
            violations.append({"rule_id": rid, "severity": sev,
                               "position": v["position"],
                               "message": v["message"],
                               "exempted": exempted})
            if exempted:
                n_exempted += 1
                rows.append({**base, "passed": False, "status": "expected_failed",
                             "exempted": True, "position": v["position"],
                             "message": v["message"]})
                continue
            n_violated += 1
            total_w += weight
            rows.append({**base, "passed": False, "status": "failed",
                         "exempted": False, "position": v["position"],
                         "message": v["message"]})
        participating = n_passed + n_violated + n_exempted
        n_rules = self.rules_total or len(self.rules)
        return {
            "rules_ver": self.rules_ver,
            "device": self.device,
            "version": self.version,
            "usage": dict(self.usage),
            "rules_total": n_rules,
            "rules_evaluated": len(self.rules),
            "rules_target": self.rules_target,
            "rules_coverage": f"{n_rules}/{self.rules_target}",
            "rules": rows,
            "weights": dict(self.weights),
            "total": participating,
            "passed": n_passed,
            "violated": n_violated,
            "exempted": n_exempted,
            "skipped": n_skipped,
            "pass_rate": (n_passed / participating) if participating else 1.0,
            "raw_score": (raw_passed_w / raw_total_w) if raw_total_w > 0 else 1.0,
            "score": (passed_w / total_w) if total_w > 0 else 1.0,
            "violations": violations,
        }


def rule_violations(cols: dict[str, np.ndarray], rules_path=None) -> list[dict]:
    """便捷入口：加载规则文件并对 cols 求违规集。"""
    engine = RuleEngine.load(rules_path or DEFAULT_RULES_PATH)
    return engine.evaluate(cols)


def evaluate_rules_detail(cols: dict[str, np.ndarray],
                          rules_path=None, *, expected_ids=(),
                          mode: str | None = None) -> dict:
    """便捷入口：加载规则文件并返回逐条求值明细（含加权 score）。"""
    engine = RuleEngine.load(rules_path or DEFAULT_RULES_PATH, mode=mode)
    return engine.evaluate_detail(cols, expected_ids=expected_ids)


def channel_cols(X: np.ndarray, template) -> dict[str, np.ndarray]:
    """数值矩阵（n×6，模板列序）→ {CF001..CF003, CG001..CG003} 通道字典。

    逻辑通道名按机组序位编号（11#→CF001/CG001、12#→…、13#→…），与规则 YAML 一致。
    """
    out: dict[str, np.ndarray] = {}
    for i, u in enumerate(template.units):
        out[f"CF{i + 1:03d}"] = np.asarray(
            X[:, template.channel_index(u, "current")], dtype=np.float64)
        out[f"CG{i + 1:03d}"] = np.asarray(
            X[:, template.channel_index(u, "guide_vane")], dtype=np.float64)
    return out
