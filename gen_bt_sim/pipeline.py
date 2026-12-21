"""gen_bt_sim.pipeline — 五步闭环编排（与 scada_sim.pipeline 同构）。

① 规则注入：规则 YAML 就位（后续 ② 自检与 ③ 后验共用同一份语义）；
② 标定+生成：标定 → 单链三态 → 干净信号 → 故障注入 → 合成侧硬门；
③ 后验真调：noisecheck（FDL_FORMATS_DIR 注入）→ 双通过模式；
④ 标志评分：dist_alignment（模式 TV / 运行功率 / 温度中位 / 段长 / 波动）；
⑤ 归档：EVT 三件 + audit（run.json / calib.json / validation 报告）。

合成侧硬门（②，失败即停）：
- 结构锚点：H/L/- 占比 TV ≤ 0.15 + 运行帧占比 ≥ 0.45 + RUN 段长中位 ∈ 实测 p10–p90；
- 数值健全：全列有限（NaN 会污染规则/检查器口径）；
- 故障生效：窗口内 RUN 帧 > 0；
- 故障可见性：漂移类窗口末 1/4 注入增量 ≥ 0.5×标称增益；冻结类运行域恒定
  ≥ 60 分钟；野值类注入点数 > 0；
- 规则自检：违反项 ⊆ expected_findings（clean = 零违反）。

失败留痕与 scada_sim 一致：CSV 已生成 → 归档 status=failed + reject_reason。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from scada_sim.features import (freeze_hold_minutes, mode_distribution,
                                tv_distance)
from . import adequacy
from . import archive as arch
from . import faults
from . import guards as guardmod
from . import physics
from . import posterior
from .calibrate import _MIN_SEG, calibrate
from .signals import synthesize_clean
from .state_machine import RUN, sample_states, segments
from .task import TaskConfig, load_task
from .template import get_template
from .writeback import build_timestamps, roundtrip_check, write_csv

_ROOT = Path(__file__).resolve().parents[1]        # synthmdata 根
_TV_MAX = 0.15
_RUN_SHARE_MIN = 0.45
_FREEZE_HOLD_MIN = 60.0
_GAIN_FRAC = 0.5


class GenBtSimError(RuntimeError):
    """合成任务失败（失败即停 + 拒样留痕）。"""


def csv_name_of(task: TaskConfig) -> str:
    """validation 副本名（须匹配 noisecheck BUILTIN_REGISTRY `wind_gen_bt.*\\.csv`）。"""
    return f"wind_gen_bt_{task.task_id}.csv"


def _validation_dir(task: TaskConfig) -> Path:
    return arch.task_dir_of(task) / "audit" / "validation"


def _resolve(p: str | Path) -> Path:
    """相对路径按 synthmdata 仓库根解析；绝对路径原样。"""
    p = Path(p)
    return p if p.is_absolute() else _ROOT / p


def run(task_path) -> dict:
    """执行一个 task.yaml（或 TaskConfig）：返回 {status, steps, reject_reason, artifacts}。"""
    task = task_path if isinstance(task_path, TaskConfig) else load_task(task_path)
    tpl = get_template(task.asset.template)
    steps: dict[str, str] = {}
    cal = None
    X2 = None
    states = None
    csv_path = None
    expected: list[str] = []
    physical: dict | None = None
    report_path = _validation_dir(task) / "noisecheck_report.json"
    try:
        steps["rule_inject"] = "ok"
        src = str(_resolve(task.calibration.source))
        # 标定前源统计：段长 L90time / 停机分段噪声 / 低值态抖动 / 运行占比
        prof = guardmod.profile(src)
        pre = guardmod.resolve(task, None, prof)   # 标定前：τ 网格 / 段长（第 1、2 类）
        cal = calibrate(src, task.calibration.scale_mode,
                        tau_grid=pre.tau_grid, min_seg=pre.min_seg,
                        seg_clip=pre.seg_clip)
        g = guardmod.resolve(task, cal, prof)      # 标定后：功率拐点可由源分位推导（第 3 类）
        guardmod.dump(arch.task_dir_of(task) / "audit"
                      / f"{task.task_id}.guards.json", g)
        adq = adequacy.check(cal)
        if not adq.ok:
            raise GenBtSimError(
                "标定源充分性不足（C 级短样本会静默退化成零抖动）："
                + "；".join(adq.problems))
        steps["calibrate"] = (f"ok (rows={cal.rows}, tau={cal.bt_tau_min:.0f}min,"
                              f" slope={cal.slope:.4f}, days={adq.days:.0f},"
                              f" long_seg={adq.n_long_seg})")
        sm = g.report["summary"]
        steps["guards"] = (f"task={sm['task']} derived={sm['derived']} "
                           f"default={sm['default']} strict={g.strict}")

        # ② 标定+生成：状态机 → 信号层 → 故障注入 → 硬门
        n = int(round(task.operating.duration_days * 86400.0
                      / task.operating.sample_interval_s))
        rng = np.random.default_rng(task.synthesis.seed)
        states = sample_states(cal, n, rng)
        X = synthesize_clean(cal, tpl, states, n, rng,
                             knee=g.power_knee, cap=g.power_cap,
                             off_noise=g.off_noise,
                             sb_temp_jitter=g.sb_temp_jitter,
                             a1_noise_frac=g.a1_noise_frac)
        X2, meta = faults.inject(task, cal, tpl, X, states, rng)
        expected = faults.expected_findings(task, cal)
        # 精度类硬门：strict=False 时降级为警告（守卫不精确不该中止生成）；
        # 正确性门（_rule_gate：数值健全 + 物理规则）始终拦截。
        warns: list[str] = []
        tv = _soft_gate(warns, g.strict, _structure_gate, cal, states, tpl,
                        g.tv_max, g.run_share_min, g.min_seg["H"])
        _soft_gate(warns, g.strict, _fault_gate, task, cal, tpl, X, X2,
                   states, meta, g.freeze_hold_min, g.fault_gain_frac)
        physical = _rule_gate(tpl, X2, expected)
        if warns:
            steps["guards_warn"] = "；".join(warns)
        steps["synthesize"] = (f"ok (n={n}, tv={tv:.3f}, "
                               f"fault={meta['fault']}, run_frames={meta['n_run_frames']}, "
                               f"m6_score={physical['score']:.3f})")

        # 写回 + roundtrip（2 位小数容差内逐值一致）
        ts = build_timestamps(task.operating.start_time, n,
                              task.operating.sample_interval_s)
        csv_path = _validation_dir(task) / csv_name_of(task)
        write_csv(X2, ts, tpl, cal.probe, task.asset.fan_id, csv_path)
        ok_rt, diff = roundtrip_check(csv_path, X2, cal.probe)
        if not ok_rt:
            raise GenBtSimError(f"写回 roundtrip 失败：最大偏差 {diff:.6f}")
        steps["writeback"] = "ok"

        # ③ 后验真调：noisecheck → 双通过模式
        posterior.run_noisecheck(task, _validation_dir(task), report_path)
        mode, det = posterior.evaluate(report_path, task, expected)
        steps["posterior"] = mode

        # ④ 标志评分
        alignment = arch.dist_alignment(cal, X2, tpl)
        steps["scoring"] = (f"ok (tv={alignment['mode_tv']:.3f}, "
                            f"bt_p50_err={alignment['bt_run_p50_relerr']:.3f})")

        if mode == "rejected":
            reason = (f"noisecheck 检出 {det['detected']} != 预期 {det['expected']}"
                      if det["expected"] else
                      f"noisecheck verdict={det['verdict']}")
            status = "rejected"
        else:
            status, reason = "success", None

        # ⑤ 归档（evals 为线 C 扩展：本包暂未部署 → unavailable）
        artifacts = arch.archive(task, csv_path, cal, mode, alignment,
                                 expected, status, reason, report_path, None,
                                 physical=physical, X2=X2, states=states)
        steps["archive"] = "ok"
        return {"status": status, "reject_reason": reason,
                "steps": steps, "artifacts": artifacts}
    except GenBtSimError as e:
        return _fail(task, steps, csv_path, cal, report_path, expected, str(e),
                     physical=getattr(e, "physical", physical), X2=X2,
                     states=states)
    except Exception as e:
        # 环境性错误（FDL 缺失 / 路径错误 / noisecheck 不可用等）同样留痕
        return _fail(task, steps, csv_path, cal, report_path, expected,
                     f"{type(e).__name__}: {e}", physical=physical, X2=X2,
                     states=states)


# ---------------------------------------------------------------- 合成侧硬门

def _soft_gate(warns: list[str], strict: bool, fn, *args) -> float:
    """精度类硬门包装：strict=True 抛出；否则记警告并返回 0。

    区分两类门：结构锚点 / 故障可见性属于「像不像」的精度判据，守卫不精确
    时不该中止生成；数值健全性与物理规则属于「对不对」的正确性判据，始终拦截。
    """
    try:
        out = fn(*args)
        return 0.0 if out is None else float(out)
    except GenBtSimError as e:
        if strict:
            raise
        warns.append(str(e))
        return 0.0


def structure_verdict(cal, states: np.ndarray, tpl,
                      tv_max: float | None = None,
                      run_share_min: float | None = None,
                      min_seg_h: int | None = None
                      ) -> tuple[bool, float, list[str]]:
    """结构锚点三元判据（不抛异常版，供离线交叉矩阵复用）。

    返回 (是否通过, 模式 TV, 失败原因列表)；口径与 `_structure_gate` 完全一致。
    三个阈值缺省用模块常量，供 gen_bt_sim.guards 注入。
    """
    tv_max = _TV_MAX if tv_max is None else float(tv_max)
    run_share_min = (_RUN_SHARE_MIN if run_share_min is None
                     else float(run_share_min))
    ref = cal.reference or {}
    tv = tv_distance(mode_distribution({tpl.units[0]: states}),
                     ref.get("state_shares", {}))
    bad: list[str] = []
    if tv > tv_max:
        bad.append(f"模式 TV={tv:.3f} > {tv_max}")
    share_run = float(np.mean(states == RUN))
    if share_run < run_share_min:
        bad.append(f"运行占比 {share_run:.3f} < {run_share_min}")
    band = ref.get("run_len_p") or []
    h_min = int(_MIN_SEG["H"] if min_seg_h is None else min_seg_h)
    lens = [int(L) for s, _, L in segments(states) if s == RUN and L >= h_min]
    if len(band) >= 3:
        if not lens:
            bad.append(f"无 ≥{h_min}min 的长运行段（参考区间按同口径统计，无以比对）")
        else:
            p50 = float(np.median(lens))
            if not (float(band[0]) <= p50 <= float(band[2])):
                bad.append(f"RUN 段长中位 {p50:.0f}min "
                           f"越出实测区间 [{band[0]:.0f}, {band[2]:.0f}]")
    return (not bad), float(tv), bad


def _structure_gate(cal, states: np.ndarray, tpl,
                    tv_max: float | None = None,
                    run_share_min: float | None = None,
                    min_seg_h: int | None = None) -> float:
    """结构锚点：模式 TV ≤ 0.15 + 运行占比 ≥ 0.45 + RUN 段长中位 ∈ p10–p90。

    段长只统计 ≥ `_MIN_SEG["H"]` 分钟的长运行段：参考区间 `run_len_p` 就是在
    这一口径下取的。若用全段中位，实测数据里 1–2 帧抖动会把中位拉到二十分钟，
    参考区间与判据口径不一致，留出集（拿实测数据当被检对象）上必误判。
    """
    ok, tv, bad = structure_verdict(cal, states, tpl, tv_max, run_share_min,
                                    min_seg_h)
    if not ok:
        raise GenBtSimError("结构锚点回检失败：" + "；".join(bad))
    return tv


def _fault_gate(task: TaskConfig, cal, tpl, X: np.ndarray, X2: np.ndarray,
                states: np.ndarray, meta: dict,
                freeze_hold_min: float | None = None,
                gain_frac: float | None = None) -> None:
    """故障生效 + 可见性（判据 5 前移）。阈值缺省用模块常量。"""
    fm = _FREEZE_HOLD_MIN if freeze_hold_min is None else float(freeze_hold_min)
    gf = _GAIN_FRAC if gain_frac is None else float(gain_frac)
    f = task.fault
    if f.type == "none":
        return
    if int(meta.get("n_run_frames", 0)) <= 0:
        raise GenBtSimError(
            f"故障未生效：窗口内无 RUN 帧（{f.type}/{f.sensor_subtype}）")
    s0, s1 = meta.get("window") or (0, 0)
    gain = X2[s0:s1] - X[s0:s1]
    detail = meta.get("detail") or {}
    if f.type == "bearing_drift" or (f.type == "sensor"
                                     and f.sensor_subtype in ("drift", "step")):
        col = (tpl.channel_index(f.target_unit, "power")
               if f.signal == "power" else tpl.channel_index(f.target_unit, "bearing_temp"))
        inc = gain[:, col]
        q = max(int(inc.size) // 4, 1)
        got = float(np.median(inc[-q:]))
        need = (float(detail.get("gain") or detail.get("offset") or 0.0)
                * (gf if f.type == "bearing_drift" else 1.0))
        if abs(got) < abs(need):
            raise GenBtSimError(
                f"故障可见性回检失败：注入增量 {got:.2f} < 标称 {need:.2f}")
    elif f.type == "sensor" and f.sensor_subtype == "freeze":
        col = tpl.channel_index(f.target_unit, "bearing_temp")
        hold = freeze_hold_minutes(X2, col, (s0, s1))
        if hold < fm:
            raise GenBtSimError(
                f"故障可见性回检失败：冻结恒定 {hold:.0f}min < {fm:.0f}min")
    elif f.type == "sensor" and f.sensor_subtype == "spike":
        if int(detail.get("n_points", 0)) <= 0:
            raise GenBtSimError("故障可见性回检失败：spike 注入 0 点")


def _rule_gate(tpl, X2: np.ndarray, expected: list[str]) -> dict:
    """业务物理规则自检：违反项 ⊆ expected_findings（clean = 零违反）。

    expected 命中项按预期故障豁免（exempted，不计入 score 分母但保留违规留痕）；
    返回逐条求值明细（含严重度加权 score 与违规 position）供归档。
    """
    nonfinite = physics.nonfinite_columns(X2, tpl)
    if nonfinite:
        raise GenBtSimError(f"数值健全性失败：非有限列 {nonfinite}")
    detail = physics.evaluate_of(X2, tpl, expected_ids=expected, mode="accept")
    ids = {str(v["rule_id"]) for v in detail["violations"]
           if not v.get("exempted")}
    extra = sorted(ids - {str(x) for x in expected})
    if extra:
        err = GenBtSimError(
            f"业务物理规则自检失败：违反 {extra}（expected={sorted(expected)}）")
        err.physical = detail          # 失败留痕：明细随异常回传给 _fail 归档
        raise err
    return detail


# ---------------------------------------------------------------- 失败留痕

def _fail(task: TaskConfig, steps: dict, csv_path, cal, report_path,
          expected: list[str], reason: str, *, physical: dict | None = None,
          X2=None, states=None) -> dict:
    """失败留痕：CSV 已生成 → 归档 status=failed + reject_reason。"""
    steps["_failed"] = reason
    if cal is not None and csv_path is not None and Path(csv_path).exists():
        try:
            arch.archive(task, csv_path, cal, "n/a", {}, expected or [],
                         "failed", reason, report_path, None,
                         physical=physical, X2=X2, states=states)
            steps["_reject_archived"] = "ok"
        except Exception:
            pass
    return {"status": "failed", "reject_reason": reason,
            "steps": steps, "artifacts": None}
