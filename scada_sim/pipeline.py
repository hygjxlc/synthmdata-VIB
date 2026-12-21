"""scada_sim.pipeline — 五步编排（设计 §8）：①规则注入→②标定+生成→③后验→④评分→⑤归档。

失败即停 + 拒样留痕（blade 同构）：任一硬门不过 → 任务终止；CSV 已生成时归档
status=failed + reject_reason 留痕（丢弃+留痕，不做回流重生成）。

合成侧硬门（②）：
- 结构锚点：联合模式 TV ≤ 0.15 + 各台 RUN 段长中位 ∈ 实测 p10–p90（判据 2 前移）；
- 故障生效：窗口内 RUN 内部帧 > 0（防 flicker 环空操作）；
- 故障可见性：wear 注入增量（X2−X）首尾差 ≥ 0.8×(0.75×k_w×μ0)、surge 注入
  增量谱峰比 ≥ 3（增量口径免疫正常数据的段级水平抖动与非 RUN 低值域稀释
  ——demo seed 42 回归）、freeze 恒定 ≥ 60min；
- 业务物理规则自检：clean 0 违反 / sensor 违反 ⊆ expected_findings（判据 4 前移）。

③ 双通过模式（validate.evaluate）：clean 闸门 pass / sensor 预期命中；拒样不中断，
归档 status=rejected 留痕。⑤ evals 渲染失败降级 None（run.json 留痕 unavailable）。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import archive as arch
from . import faults
from . import features
from . import physics_rules
from . import validate
from .calibrate import calibrate
from .signals import synthesize_clean
from .state_machine import expand_states, sample_episodes
from .task import TaskConfig, load_task
from .template import get_template
from .writeback import build_timestamps, roundtrip_check, write_csv

_ROOT = Path(__file__).resolve().parents[1]
_TV_MAX = 0.15
_SURGE_PEAK_MIN = 3.0
_FREEZE_HOLD_MIN = 60.0     # noisecheck 冻结检出阈（minutes）
_WEAR_FRAC = 0.8 * 0.75     # 判据 5 折算：线性趋势首尾 1/4 中点差 = 0.75×幅度


class ScadaSimError(RuntimeError):
    """合成任务失败（失败即停 + 拒样留痕）。"""


def csv_name_of(task: TaskConfig) -> str:
    """validation 副本名（FORMAT_REGISTRY 前缀约束，见 validate 模块 docstring）。"""
    return f"thermal_dcs_oxidation_fan_{task.task_id}.csv"


def _validation_dir(task: TaskConfig) -> Path:
    return arch.task_dir_of(task) / "audit" / "validation"


def _resolve(p: str | Path) -> Path:
    """相对路径按 synthmdata 仓库根解析；绝对路径原样。"""
    p = Path(p)
    return p if p.is_absolute() else _ROOT / p


def run(task_path) -> dict:
    """执行一个 task.yaml（或 TaskConfig）：返回 {status, steps, reject_reason, artifacts}。

    失败即停：标定/生成锚点/规则自检/roundtrip/后验环境任一步不过 → 任务终止；
    CSV 已生成时归档拒样记录（status=failed + reject_reason）。
    """
    task = task_path if isinstance(task_path, TaskConfig) else load_task(task_path)
    tpl = get_template(task.asset.template)
    steps: dict[str, str] = {}
    calib = None
    X2 = None
    states = None
    csv_path = None
    expected: list[str] = []
    physical: dict | None = None
    report_path = _validation_dir(task) / "noisecheck_report.json"
    try:
        steps["rule_inject"] = "ok"
        calib = calibrate(str(_resolve(task.calibration.source)),
                          task.calibration.scale_mode)
        steps["calibrate"] = f"ok ({len(calib.units)} 台)"

        # ② 标定+生成：状态机 → 信号层 → 故障注入 → 合成侧硬门
        n = int(round(task.operating.duration_days * 86400.0
                      / task.operating.sample_interval_s))
        rng = np.random.default_rng(task.synthesis.seed)
        episodes = sample_episodes(calib.regimes, n, rng)
        states = expand_states(episodes, tpl.units, n)
        X = synthesize_clean(calib, tpl, states, n, rng)
        X2, meta = faults.inject(task, calib, tpl, X, states, rng)
        expected = faults.expected_findings(task, calib)
        tv = _structure_gate(calib, states, tpl)
        _fault_gate(task, calib, tpl, X, X2, meta)
        physical = _rule_gate(tpl, X2, expected)
        steps["synthesize"] = (f"ok (n={n}, tv={tv:.3f}, "
                               f"fault={meta['fault']}, run_frames={meta['n_run_frames']}, "
                               f"m6_score={physical['score']:.3f})")

        # 写回 + roundtrip（6 位小数精度内逐值一致）
        ts = build_timestamps(task.operating.start_time, n,
                              task.operating.sample_interval_s)
        csv_path = _validation_dir(task) / csv_name_of(task)
        write_csv(X2, ts, tpl, calib.probe, csv_path)
        ok_rt, diff = roundtrip_check(csv_path, X2, calib.probe)
        if not ok_rt:
            raise ScadaSimError(f"写回 roundtrip 失败：最大偏差 {diff:.6f}")
        steps["writeback"] = "ok"

        # ③ 后验真调：noisecheck → 双通过模式
        validate.run_noisecheck(task, _validation_dir(task), report_path)
        mode, det = validate.evaluate(report_path, task, expected)
        steps["posterior"] = mode

        # ④ 标志评分
        alignment = arch.dist_alignment(calib, X2)
        steps["scoring"] = f"ok (tv={alignment['mode_tv']:.3f})"

        if mode == "rejected":
            reason = (f"noisecheck 检出 {det['detected']} != 预期 {det['expected']}"
                      if det["expected"] else
                      f"noisecheck verdict={det['verdict']}")
            status = "rejected"
        else:
            status, reason = "success", None

        # ⑤ 归档（evals 为线 C 扩展：渲染失败降级 None，不阻断）
        evals = _render_evals(task, calib, X2, states, csv_path)
        steps["evals"] = f"ok ({len(evals)} 件)" if evals else "unavailable"
        artifacts = arch.archive(task, csv_path, calib, mode, alignment,
                                 expected, status, reason, report_path, evals,
                                 physical=physical, X2=X2, states=states)
        steps["archive"] = "ok"
        return {"status": status, "reject_reason": reason,
                "steps": steps, "artifacts": artifacts}
    except ScadaSimError as e:
        return _fail(task, steps, csv_path, calib, report_path, expected, str(e),
                     physical=getattr(e, "physical", physical), X2=X2,
                     states=states)
    except Exception as e:
        # 环境性错误（FDL 缺失 / 路径错误 / noisecheck 不可用等）同样走留痕路径
        return _fail(task, steps, csv_path, calib, report_path, expected,
                     f"{type(e).__name__}: {e}", physical=physical, X2=X2,
                     states=states)


# ---------------------------------------------------------------- 合成侧硬门

def _structure_gate(calib, states_by_unit, tpl) -> float:
    """结构锚点：联合模式 TV ≤ 0.15 + 各台 RUN 段长中位 ∈ 实测 p10–p90。"""
    ref = calib.reference_stats or {}
    tv = features.tv_distance(features.mode_distribution(states_by_unit),
                              ref.get("patterns", {}))
    if tv > _TV_MAX:
        raise ScadaSimError(f"结构锚点回检失败：联合模式 TV={tv:.3f} > {_TV_MAX}")
    for u in tpl.units:
        band = (ref.get("run_len_p") or {}).get(u)
        qs = features.run_len_quantiles(states_by_unit[u])
        if not band or len(band) < 2 or not qs:
            continue                          # 参考缺分位（mini 标定）：跳过段长门
        lo, hi = float(band[0]), float(band[-1])
        p50 = float(qs.get("p50"))
        if not (lo <= p50 <= hi):
            raise ScadaSimError(
                f"结构锚点回检失败：{u}# RUN 段长中位 {p50:.0f}min "
                f"越出实测区间 [{lo:.0f}, {hi:.0f}]")
    return float(tv)


def _fault_gate(task: TaskConfig, calib, tpl, X: np.ndarray, X2: np.ndarray,
                meta: dict) -> None:
    """故障生效 + 可见性（判据 5 前移）。"""
    f = task.fault
    if f.type == "none":
        return
    if int(meta.get("n_run_frames", 0)) <= 0:
        raise ScadaSimError(
            f"故障未生效：窗口内无 RUN 内部帧（{f.type}/{f.target_unit}#）")
    w = tuple(meta.get("window") or (0, 0))
    ci = tpl.channel_index(f.target_unit, "current")
    if f.type == "wear":
        k_w = faults.WEAR_LEVELS[f.severity][0]
        mu0 = float(calib.units[f.target_unit].mu_run)
        need = _WEAR_FRAC * k_w * mu0
        # 增量口径：X2−X 首尾差，避免正常数据段级水平抖动抵消（demo seed 42 回归）
        got = features.wear_head_tail_gain(X, X2, ci, w)
        if got < need:
            raise ScadaSimError(
                f"故障可见性回检失败：wear 增量首尾差 {got:.1f} < {need:.1f}")
    elif f.type == "surge":
        period = faults.SURGE_LEVELS[f.severity][1]
        # 增量口径：避免非 RUN 帧低值域稀释谱峰（demo seed 42 回归）
        ratio = features.surge_gain_fft_peak_ratio(X, X2, ci, w, period)
        if ratio < _SURGE_PEAK_MIN:
            raise ScadaSimError(
                f"故障可见性回检失败：surge 增量谱峰比 {ratio:.2f} < {_SURGE_PEAK_MIN}")
    elif f.sensor_subtype == "freeze":
        col = tpl.channel_index(f.target_unit, f.signal)
        hold = features.freeze_hold_minutes(X2, col, w)
        if hold < _FREEZE_HOLD_MIN:
            raise ScadaSimError(
                f"故障可见性回检失败：freeze 恒定 {hold:.0f}min < {_FREEZE_HOLD_MIN:.0f}min")
    elif f.sensor_subtype == "spike":
        if int((meta.get("detail") or {}).get("n_points", 1)) <= 0:
            raise ScadaSimError("故障可见性回检失败：spike 注入 0 点")


def _rule_gate(tpl, X2: np.ndarray, expected: list[str]) -> dict:
    """业务物理规则自检：违反项 ⊆ expected_findings（clean 时 expected 为空 = 零违反）。

    expected 命中项按预期故障豁免（exempted，不计入 score 分母但保留违规留痕）；
    返回逐条求值明细（含严重度加权 score 与违规 position）供归档。
    """
    cols = physics_rules.channel_cols(X2, tpl)
    detail = physics_rules.evaluate_rules_detail(cols, expected_ids=expected,
                                                 mode="accept")
    ids = {str(v["rule_id"]) for v in detail["violations"]
           if not v.get("exempted")}
    extra = sorted(ids - {str(x) for x in expected})
    if extra:
        err = ScadaSimError(
            f"业务物理规则自检失败：违反 {extra}（expected={sorted(expected)}）")
        err.physical = detail          # 失败留痕：明细随异常回传给 _fail 归档
        raise err
    return detail


# ---------------------------------------------------------------- 线 C 钩子 / 留痕

def _render_evals(task, calib, X2, states, csv_path) -> dict[str, str] | None:
    """可视化评估包（线 C）：evals.py 未部署/渲染失败 → None（不阻断归档）。"""
    try:
        from .evals import render_evals
    except Exception:
        return None
    try:
        out_dir = arch.task_dir_of(task) / "audit" / "evals"
        return render_evals(calib, X2, states, csv_path, task, out_dir) or None
    except Exception:
        return None


def _fail(task: TaskConfig, steps: dict, csv_path, calib, report_path,
          expected: list[str], reason: str, *, physical: dict | None = None,
          X2=None, states=None) -> dict:
    """失败留痕：CSV 已生成 → 归档 status=failed + reject_reason；
    归档本身失败不掩盖原始错误。"""
    steps["_failed"] = reason
    if calib is not None and csv_path is not None and Path(csv_path).exists():
        try:
            arch.archive(task, csv_path, calib, "n/a", {}, expected or [],
                         "failed", reason, report_path, None,
                         physical=physical, X2=X2, states=states)
            steps["_reject_archived"] = "ok"
        except Exception:
            pass
    return {"status": "failed", "reject_reason": reason,
            "steps": steps, "artifacts": None}
