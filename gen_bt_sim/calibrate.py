"""gen_bt_sim.calibrate — 参考 Parquet → 生成参数标定（五步流程②的输入）。

与 `scada_sim.calibrate` 的关系：
- **复用**统计口径原语（`_unit_calib` / `_diff_std_lowpass` / `_drift_stats` /
  `_states_of` / `_segments`）——运行/停机判据与低通 diff 口径只此一份；
- **新增** GEN-BT 专属标定量：发电机热惯性时间常数 `bt_tau_min`、功率-温度映射
  （回归斜率/截距即 `_unit_calib` 的 vane_slope/vane_intercept）、伴随通道
  BS/BU 相对 BT 的分状态偏移、风速 A1 与功率的相关斜率；
- **单链三态**（H/L/-）的状态机参数：时长占比、经验段长池、转移矩阵、夹逼区间。

热惯性估计：以「状态目标温度」（RUN ← slope·BP+intercept，STANDBY/OFF ←
对应中位读数）为一阶滞后输入，网格搜索 τ 使 `BT ≈ lfilter([1-a],[1,-a], target)`
（a = e^(-1/τ)）的残差最小——τ 只取物理量级 [2, 60] 分钟。

缺失口径：BP/BT 任一为 NaN 的行整行剔除（`_unit_calib` 不清洗 NaN 且会传染）。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.signal import lfilter

from scada_sim.calibrate import (OFF, RUN, STANDBY, _diff_std_lowpass,
                                _drift_stats, _segments, _states_of,
                                _unit_calib)
from scada_sim.features import envelope, mmd_rbf, tv_distance

_TAU_GRID = (2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 15.0, 18.0,
             20.0, 25.0, 30.0, 40.0, 50.0, 60.0)
_MIN_SEG = {"H": 120, "L": 10, "-": 10}   # 段长池下限（分钟）：H 对齐 profile 长运行段口径
_DEFAULT_LENS = {"H": [240], "L": [60], "-": [480]}
_DEFAULT_CLIP = {"H": (30.0, 4320.0), "L": (1.0, 720.0), "-": (1.0, 2880.0)}
NAMES = ("H", "L", "-")
_AMBIENT_PRIORITY = ("H3", "CN")     # 环境温度代理列（优先 H3，退化 CN）


@dataclass
class CompanionCalib:
    """伴随温度通道（BS/BU）相对 BT 的分状态偏移（实测差 < 1 ℃）。"""
    column: str
    run_delta: float
    standby_delta: float
    off_delta: float
    sigma: float = 0.08


@dataclass
class GenBtProbe:
    """产物 CSV 格式探针（与 fdl_formats/wind_gen_bt_csv.yaml 声明一致）。"""
    encoding: str = "utf-8-sig"
    line_ending: str = "\r\n"
    decimals: int = 2
    dt_fmt: str = "%Y/%m/%d %H:%M:%S"
    header: str = "fanId,timestamp,A1,BP,BS,BT,BU"


@dataclass
class GenBtCalib:
    """单机组 GEN-BT 生成标定（signals / faults / state_machine 消费）。"""
    unit: str
    fan_id: int
    rows: int
    span: list[str]
    # 功率（主信号）
    mu_run: float
    sigma_run: float
    seg_level_std: float
    power_diff_std: float
    power_drift_sigma: float      # 绝对 kW（= band × μ）
    power_drift_tau_h: float
    standby_mu: float
    standby_sigma: float
    standby_seg_std: float
    off_mu: float
    # 轴承温度（副信号）
    slope: float                  # BT = slope·BP + intercept（运行域）
    intercept: float
    bt_run_p50: float
    bt_standby_p50: float
    bt_off_p50: float
    bt_tau_min: float
    bt_diff_std: float
    bt_drift_sigma: float
    bt_drift_tau_h: float
    # 伴随通道
    companions: dict[str, CompanionCalib]
    wind: dict[str, float]
    # 状态机（单链三态）
    shares: dict[str, float]
    lens: dict[str, list[int]]
    trans: list[list[float]]
    clip: dict[str, list[float]]
    # 对齐参考（存档评分口径）
    reference: dict
    # 格式与溯源自证
    probe: GenBtProbe
    source: str
    # 环境温度耦合（源含 H3/CN 时启用；否则 ambient_col=None、coef=0）
    ambient_col: str | None = None
    ambient_coef: float = 0.0       # BT 对环境的偏回归系数（℃/℃）
    ambient_mu: float = 0.0
    ambient_std: float = 0.0
    ambient_slope_per_day: float = 0.0
    ambient_drift_sigma: float = 0.0
    ambient_drift_tau_h: float = 24.0


def _load(source: str | Path) -> dict[str, np.ndarray]:
    """Parquet → 列字典（float64；timestamp 保 datetime64[ms]）。

    必需列为 BP/BT/BS/BU（GEN-BT 温度域）；H3/CN 为可选环境代理列，
    存在则读入供热方程环境项使用，缺失时退回 BT ~ BP 二元形式。
    """
    p = Path(source)
    if not p.is_file():
        raise FileNotFoundError(f"标定源不存在：{p}")
    cols = ["fanId", "timestamp", "A1", "BP", "BS", "BT", "BU"]
    names = set(pq.ParquetFile(str(p)).schema_arrow.names)
    missing = [c for c in cols if c not in names]
    if missing:
        raise ValueError(
            f"标定源缺必需列：{missing}（该案例不在 PRM-BT 温度域，"
            f"应走 VIB/CMS 或电气分支）")
    read_cols = cols + [c for c in _AMBIENT_PRIORITY if c in names]
    table = pq.read_table(str(p), columns=read_cols)
    out: dict[str, np.ndarray] = {}
    for c in read_cols:
        a = table.column(c).to_numpy(zero_copy_only=False)
        out[c] = a if c == "timestamp" else np.asarray(a, dtype=np.float64)
    return out


def _fill(v: np.ndarray) -> np.ndarray:
    """线性插值补 NaN（实测 BT/BS/BU/A1 有零星空缺；不补会传染分段统计）。"""
    a = np.asarray(v, dtype=np.float64).copy()
    ok = np.isfinite(a)
    if ok.all() or ok.sum() < 2:
        return a
    idx = np.arange(a.size)
    a[~ok] = np.interp(idx[~ok], idx[ok], a[ok])
    return a


def _thermal_fit(bt: np.ndarray, target: np.ndarray,
                 tau_grid: tuple[float, ...] = _TAU_GRID) -> tuple[float, np.ndarray]:
    """一阶热惯性 τ（分钟）与拟合曲线：残差最小的 lfilter 时间常数。"""
    best_tau, best_err, best_fit = 15.0, float("inf"), None
    for tau in tau_grid:
        a = float(np.exp(-1.0 / tau))
        y = lfilter([1.0 - a], [1.0, -a], target,
                    zi=np.array([a * float(target[0])]))[0]
        # 5 分钟块均值后再比，压住分钟噪声对网格选择的影响
        k = min(5, len(bt))
        nb = len(bt) // k
        if nb < 2:
            err = float(np.std(bt - y))
        else:
            err = float(np.std(bt[:nb * k].reshape(nb, k).mean(axis=1)
                               - y[:nb * k].reshape(nb, k).mean(axis=1)))
        if err < best_err:
            best_tau, best_err, best_fit = tau, err, y
    return float(best_tau), best_fit


def _resid_drift(bt: np.ndarray, fit: np.ndarray) -> tuple[float, float]:
    """未建模残差的慢漂移量级（逐小时均值 std，℃）与时间常数（h）。

    不取 BT 本体逐小时 std：那是负荷引起的变化（已被斜率项解释），
    双重计数会使低值态目标被 ±10℃ 漂移冲垮。
    """
    r = np.asarray(bt - fit, dtype=np.float64)
    nb = len(r) // 60
    if nb < 2:
        return 0.05, 3.0
    h = r[:nb * 60].reshape(-1, 60).mean(axis=1)
    band = float(np.std(h))
    tau = 3.0
    if h.size >= 12:
        x = h - h.mean()
        r1 = float(np.dot(x[:-1], x[1:]) / max(np.dot(x, x), 1e-9))
        if 0.0 < r1 < 0.999:
            tau = float(np.clip(-1.0 / np.log(r1), 0.5, 24.0))
    return max(band, 0.02), tau


def _lens_of(states: np.ndarray, st_code: int, min_len: int) -> list[int]:
    """状态链中该态的全部段长（≥ min_len 分钟）。"""
    return [int(L) for s, _, L in _segments(states)
            if s == st_code and L >= min_len]


def _quantiles(vals: list[int], qs=(10, 50, 90)) -> list[float] | None:
    """分位数（百分比口径；numpy 2.x 对元组 q 按百分数解释，勿传 0–1 小数）。"""
    a = np.asarray(vals, dtype=np.float64)
    if a.size == 0:
        return None
    return [float(v) for v in np.percentile(a, qs)]


def _trans_matrix(states: np.ndarray) -> np.ndarray:
    """3×3 转移矩阵（行归一 + 0.5 平滑；自指清零；空行均分给异态）。"""
    counts = np.zeros((3, 3), dtype=np.float64)
    for a, b in zip(states[:-1], states[1:]):
        counts[int(a), int(b)] += 1.0
    np.fill_diagonal(counts, 0.0)
    counts += 0.5 * (1.0 - np.eye(3))
    rows = counts.sum(axis=1, keepdims=True)
    return counts / np.where(rows > 0, rows, 1.0)


def _clip_of(lens: list[int], default: tuple[float, float]) -> list[float]:
    if not lens:
        return [float(default[0]), float(default[1])]
    lo = max(float(np.percentile(lens, 1)), default[0])
    hi = min(float(np.percentile(lens, 99)), default[1])
    return [float(lo), float(max(hi, lo))]


# ---------------------------------------------------------------- 自对比基线

def _half_genbt(bp: np.ndarray, bt: np.ndarray):
    """半段口径统计（与 archive.dist_alignment 同定义）。"""
    st = _states_of(bp)
    segs = _segments(st)
    run = st == RUN
    shares = {"H": float(np.mean(st == RUN)), "L": float(np.mean(st == STANDBY)),
              "-": float(np.mean(st == OFF))}
    mu = float(bp[run].mean()) if run.any() else 0.0
    bt_p50 = float(np.median(bt[run])) if run.any() else 0.0
    lens = [int(L) for s, _, L in segs if s == RUN]
    len_p50 = float(np.median(lens)) if lens else 0.0
    ds = float(_diff_std_lowpass(bt, segs)) if run.any() else 0.0
    return shares, mu, bt_p50, len_p50, ds


def _relerr(a: float, b: float, floor: float) -> float:
    return float(abs(float(a) - float(b)) / max(abs(float(b)), float(floor)))


def _genbt_baseline(bp: np.ndarray, bt: np.ndarray) -> dict:
    """参考数据前后半段互比（自对比基线）。"""
    half = len(bp) // 2
    a = _half_genbt(bp[:half], bt[:half])
    b = _half_genbt(bp[half:], bt[half:])
    return {
        "mode_tv": float(tv_distance(a[0], b[0])),
        "run_mean_relerr": _relerr(a[1], b[1], 1.0),
        "bt_run_p50_relerr": _relerr(a[2], b[2], 1.0),
        "run_len_p50_relerr": _relerr(a[3], b[3], 10.0),
        "bt_diff_std_relerr": _relerr(a[4], b[4], 1e-9),
        "mmd": float(mmd_rbf(np.column_stack([bp[:half], bt[:half]]),
                            np.column_stack([bp[half:], bt[half:]]))),
    }


def calibrate(source: str | Path, scale_mode: str = "phase_b", *,
              tau_grid: tuple[float, ...] | None = None,
              min_seg: dict[str, int] | None = None,
              seg_clip: dict[str, tuple[float, float]] | None = None) -> GenBtCalib:
    """标定入口（scale_mode 保留兼容：GEN-BT 单段数据不分相位）。

    三个关键字参数供 gen_bt_sim.guards 注入守卫；缺省用模块常量，向后兼容。
    """
    _ = scale_mode
    tau_grid = tuple(tau_grid) if tau_grid else _TAU_GRID
    min_seg = {**_MIN_SEG, **(min_seg or {})}
    seg_clip = {k: tuple(v)
                for k, v in {**_DEFAULT_CLIP, **(seg_clip or {})}.items()}
    raw = _load(source)
    base = np.isfinite(raw["BP"])
    bp = np.asarray(raw["BP"][base], dtype=np.float64)
    # 温度/伴随/风速用线性插值补零星空缺：保持 BP 分段连续（不补会人为切断长运行段）
    bt = _fill(raw["BT"][base])
    if bp.size < 1440:
        raise ValueError(f"有效样本过少（{bp.size} 行），不足以标定日尺度时序")
    bs = _fill(raw["BS"][base])
    bu = _fill(raw["BU"][base])
    a1 = _fill(raw["A1"][base])

    uc = _unit_calib("01", bp, bt)
    st = _states_of(bp)
    segs = _segments(st)
    run = st == RUN

    # 环境温度耦合：BT ~ BP + Amb（运行域偏回归），同时估环境自身的季节趋势
    amb_col: str | None = None
    amb: np.ndarray | None = None
    for c in _AMBIENT_PRIORITY:
        if c in raw:
            cand = _fill(np.asarray(raw[c][base], dtype=np.float64))
            if np.isfinite(cand).mean() > 0.9 and float(np.std(cand)) > 1e-6:
                amb_col, amb = c, cand
                break
    slope, intercept = float(uc.vane_slope), float(uc.vane_intercept)
    amb_coef = amb_mu = amb_std = amb_slope = 0.0
    amb_band, amb_tau = 0.05, 24.0
    if amb is not None and int(run.sum()) > 10:
        xx = np.c_[bp[run], amb[run], np.ones(int(run.sum()))]
        coef3, *_ = np.linalg.lstsq(xx, bt[run], rcond=None)
        slope, amb_coef = float(coef3[0]), float(coef3[1])
        amb_mu = float(np.mean(amb[run]))
        # intercept 折到 amb=amb_mu 处：BT = slope·BP + intercept + coef·(amb−mu)
        intercept = float(coef3[2] + amb_coef * amb_mu)
        amb_std = float(np.std(amb))
        day_idx = np.arange(amb.size, dtype=np.float64) / 1440.0
        sc, *_ = np.linalg.lstsq(np.c_[day_idx, np.ones(amb.size)], amb, rcond=None)
        amb_slope = float(sc[0])
        resid_a = amb - (amb_slope * day_idx + float(sc[1]))
        nb_a = resid_a.size // 60
        if nb_a >= 2:
            ha = resid_a[:nb_a * 60].reshape(-1, 60).mean(axis=1)
            amb_band = float(np.std(ha))
            if ha.size >= 12:
                xa = ha - ha.mean()
                r1a = float(np.dot(xa[:-1], xa[1:]) / max(np.dot(xa, xa), 1e-9))
                if 0.0 < r1a < 0.999:
                    amb_tau = float(np.clip(-1.0 / np.log(r1a), 1.0, 24.0))

    # 伴随与风速（生成层只消费该口径的分状态水平/斜率）
    companions: dict[str, CompanionCalib] = {}
    for name, col in (("BS", bs), ("BU", bu)):
        d = np.asarray(col, dtype=np.float64) - bt
        sd = float(np.std(d[run])) if run.any() else 0.1
        companions[name] = CompanionCalib(
            column=name,
            run_delta=float(np.median(d[run])) if run.any() else 0.0,
            standby_delta=float(np.median(d[st == STANDBY])) if (st == STANDBY).any() else 0.0,
            off_delta=float(np.median(d[st == OFF])) if (st == OFF).any() else 0.0,
            sigma=float(np.clip(sd, 0.02, 0.5)),
        )
    wind = {"run_p50": float(np.median(a1[run])) if run.any() else 0.0,
            "run_sigma": float(np.std(a1[run])) if run.any() else 0.0,
            "off_p50": float(np.median(a1[st == OFF])) if (st == OFF).any() else 0.0}
    wind["slope_vs_power"] = 0.0
    if int(run.sum()) > 10:
        wind["slope_vs_power"] = float(np.polyfit(bp[run], a1[run], 1)[0])

    # 热惯性：状态目标温度（含环境项）→ 一阶滞后拟合
    if amb is not None:
        run_target = slope * bp + intercept + amb_coef * (amb - amb_mu)
    else:
        run_target = uc.vane_slope * bp + uc.vane_intercept
    target = np.where(run, run_target,
                      np.where(st == STANDBY, uc.standby_cg, uc.off_cg))
    tau, fit = _thermal_fit(bt, target, tau_grid)
    # 残差逐小时带宽含滞环/未建模成分；仅取保守下限重注入（防慢漂移冒充真漂移
    # 被 SCADA_CSV_DRIFT 误报——clean 样本要求零 WARN）
    resid_band, bt_drift_tau = _resid_drift(bt, fit)
    bt_drift_sigma = float(np.clip(resid_band, 0.05, 0.6))
    p_band, p_tau = _drift_stats(bp, segs, uc.mu_run)

    lens = {nm: _lens_of(st, code, min_seg[nm])
            for nm, code in (("H", RUN), ("L", STANDBY), ("-", OFF))}
    lens = {nm: (v if v else list(_DEFAULT_LENS[nm])) for nm, v in lens.items()}
    shares = {nm: float(np.mean(st == code))
              for nm, code in (("H", RUN), ("L", STANDBY), ("-", OFF))}
    clip = {nm: _clip_of(lens[nm], seg_clip[nm]) for nm in NAMES}
    trans = _trans_matrix(st)

    ts = raw["timestamp"]
    reference = {
        "state_shares": shares,
        "run_mu": float(uc.mu_run),
        "run_len_p": _quantiles(lens["H"]) or [0.0, 0.0, 0.0],
        "bt_run_p50": float(np.median(bt[run])) if run.any() else 0.0,
        "bt_p50": float(np.median(bt)),
        "bt_diff_std": float(_diff_std_lowpass(bt, segs)),
        "bp_max": float(np.max(bp)),
        "bp_p99": float(np.percentile(bp[run], 99)) if run.any() else 0.0,
        "bp_run_share": float(np.mean(run)),
        # 维度①③ 原料：值域包络 + 自对比基线
        "envelope": {"BP": envelope(bp), "BT": envelope(bt),
                     "BS": envelope(bs), "BU": envelope(bu),
                     "A1": envelope(a1)},
        "baseline": _genbt_baseline(bp, bt),
        "mmd_samples": np.column_stack([bp, bt])[
            np.linspace(0, bp.size - 1, min(bp.size, 400)).astype(int)
        ].tolist(),
    }
    return GenBtCalib(
        unit="01",
        fan_id=int(raw["fanId"][0]) if raw["fanId"].size else 0,
        rows=int(bp.size),
        span=[str(ts[0])[:19].replace("-", "/").replace("T", " "),
              str(ts[-1])[:19].replace("-", "/").replace("T", " ")],
        mu_run=float(uc.mu_run),
        sigma_run=float(uc.sigma_run),
        seg_level_std=float(uc.seg_level_std),
        power_diff_std=float(uc.diff_std),
        power_drift_sigma=float(p_band * uc.mu_run),
        power_drift_tau_h=float(p_tau),
        standby_mu=float(uc.standby_mu),
        standby_sigma=float(uc.standby_sigma),
        standby_seg_std=float(uc.standby_seg_std),
        off_mu=float(uc.off_cf),
        slope=float(slope),
        intercept=float(intercept),
        bt_run_p50=reference["bt_run_p50"],
        bt_standby_p50=float(uc.standby_cg),
        bt_off_p50=float(uc.off_cg),
        bt_tau_min=tau,
        bt_diff_std=float(_diff_std_lowpass(bt, segs)),
        bt_drift_sigma=float(bt_drift_sigma),
        bt_drift_tau_h=float(bt_drift_tau),
        companions=companions,
        wind=wind,
        shares=shares,
        lens=lens,
        trans=trans.tolist(),
        clip=clip,
        reference=reference,
        ambient_col=amb_col,
        ambient_coef=float(amb_coef),
        ambient_mu=float(amb_mu),
        ambient_std=float(amb_std),
        ambient_slope_per_day=float(amb_slope),
        # 环境日际波动：只保留小幅残差（大幅天气波动会经热耦合变成 BT 慢趋势，
        # 在后验里被报成假漂移；季节项已由 ambient_slope_per_day 承担）
        ambient_drift_sigma=float(np.clip(amb_band, 0.02, 0.5)),
        ambient_drift_tau_h=float(amb_tau),
        probe=GenBtProbe(),
        source=str(Path(source).as_posix()),
    )


def _jsonable(obj):
    """dataclass/asdict 结果 → 纯 JSON 类型（numpy 标量/数组降级）。"""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_jsonable(v) for v in obj.tolist()]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


def calib_to_json(cal: GenBtCalib) -> dict:
    """标定快照（audit/<task_id>.calib.json，标定溯源）。"""
    return _jsonable(asdict(cal))
