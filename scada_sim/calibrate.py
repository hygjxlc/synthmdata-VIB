"""scada_sim.calibrate — 参考 Parquet 标定（设计 §5.4 / §3.3-3.5）。

产出三组标定：

- `UnitCalib`：每台风机状态读数/信号/过渡参数（signals.py / faults.py 消费）；
- `RegimeCalib`：联合轮换层（state_machine.py 消费）——从相位 B 的联合状态
  序列按 6 regime（R11/R12/R13/NONE/STOP/MIX）标定时长与转移。
  *实现偏差说明*：设计 §5.1 原文"三台独立链（联合模式自然涌现）"在验收口径
  §10 判据 2（联合模式 TV ≤ 0.15）下不可达——独立链的联合分布 = 三台边缘分布
  之积，L/L/- 高估约 18pp（实测 14.3% vs 独立 32.8%）→ 故实现为"联合 regime 链
  + 组合映射"；MIX 组合中的 H 统一映为 L（RUN 段只由 R* regime 产生，避免
  4-8 分钟的伪 RUN 小段污染判据 2 的段长中位数）。
- `CsvProbe`：原始 CSV 格式探针（writeback.py 写回复刻依据）。

口径（与 C1 统计卡共用，实现于 features.py，此处先落地）：
- `diff_std` = 长运行段（≥1000min）内，去 61min 居中滚动均值后的 HF 残差
  一阶差分 std（实测 25.5/82.3/14.3，对齐设计 §3.5 的 26.72/83.77/16.99）。
- `drift_band` = 长运行段逐小时均值 std / μ（实测 1.22%/3.98%/1.49%）。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .features import (envelope, hist_density, mmd_rbf, quantile_edges,
                       tv_distance)

RUN, STANDBY, OFF = 0, 1, 2
RUN_THRESHOLD = 100.0
OFF_THRESHOLD = 1.0

_MAIN5 = ("H/L/-", "L/H/-", "L/L/H", "L/L/-", "-/-/-")
REGIMES = ("R11", "R12", "R13", "NONE", "STOP", "MIX")
_P2R = dict(zip(_MAIN5, REGIMES[:5]))
_R2UNIT = {"R11": "11", "R12": "12", "R13": "13"}

_CF_RE = re.compile(r"HTG(\d{2})CF001")
_CG_RE = re.compile(r"HTG(\d{2})CG001")

_MAIN_MIN_LEN = 120    # 主运行段最短时长（分钟）：段统计/过度参数用
_LONG_DIFF_LEN = 1000  # diff/drift 口径的最短段
_SB_LONG_MIN = 60      # STANDBY 长/短分界（分钟）
_FLICKER_WINDOW = 60   # 联合段 flicker 吸收窗口（分钟）
_ROLL_K = 61           # 漂移去除滚动窗（分钟）


@dataclass
class UnitCalib:
    """单台风机标定（设计 §3.4/§3.5）。"""
    unit: str
    # 运行段信号
    mu_run: float
    sigma_run: float
    seg_level_std: float      # 运行段间基线水平 std
    diff_std: float           # HF 残差 diff std（低通口径）
    drift_band: float         # 小时均值 std / mu（低频负荷漂移带宽）
    drift_tau_h: float        # 漂移时间尺度（h）
    # 导叶映射 CG = slope·CF + intercept（运行段）
    vane_p50: float
    vane_slope: float
    vane_intercept: float
    vane_resid_std: float
    # 低值段读数
    standby_mu: float
    standby_sigma: float      # 段内 std（池化）
    standby_seg_std: float    # 段间水平 std
    standby_cg: float
    off_cf: float
    off_cg: float
    # 描述性统计（calib.json 溯源；生成不直接消费）
    switch_counts: np.ndarray         # 3×3（自指清零）
    init_dist: np.ndarray             # 状态时间占比
    run_len_ln: tuple[float, float]   # 主运行段长对数正态 (mu, sigma)
    standby_long_p: float
    standby_ln: tuple[float, float]
    standby_short_p50: float
    off_short_p: float
    off_ln: tuple[float, float]
    # 过渡带（设计 §3.4：下降 2-4 步 / 上升 1-2 步）
    trans_down_steps: dict[int, float]
    trans_down_ratio1: tuple[float, float]
    trans_down_decay: tuple[float, float]
    trans_up_two_p: float
    trans_up_mid_ratio: tuple[float, float]
    run_lens: list[int] = field(default_factory=list)   # 经验主运行段长


@dataclass
class RegimeCalib:
    """联合轮换层标定（6 regime 时间占比 + 分层采样参数）。"""
    shares: dict[str, float]
    lens: dict[str, list[int]]
    trans: np.ndarray                       # 6×6，行 = from，自指清零 + 平滑
    mix_weights: list[tuple[str, float]]    # MIX 组合权重（H 已映为 L）
    clip: dict[str, tuple[float, float]]    # 时长采样夹逼（防极端值）
    # 分层采样（state_machine v2）：宏观 R*/GAP 轮换 + 微观 GAP 内 flicker
    gap_lens: list[int] = field(default_factory=list)   # GAP 块长（相邻非 R* 段合并）
    macro_trans: np.ndarray | None = None   # 4×4（R11/R12/R13/GAP，时间加权）
    micro_share: dict[str, float] = field(default_factory=dict)  # GAP 内三态时间占比
    micro_trans: np.ndarray | None = None   # 3×3（GAP 内三态，数量加权）


@dataclass
class CsvProbe:
    """原始 CSV 格式探针（writeback.py 复刻依据）。"""
    header_line: str
    encoding: str = "gbk"
    line_ending: str = "\r\n"
    decimals: int = 6
    segment_id_value: int = 0
    dt_fmt: dict = field(default_factory=lambda: {
        "month_lz": False, "day_lz": False, "hour_lz": False,
        "minute_lz": False, "second_lz": False})


@dataclass
class CalibParams:
    units: dict[str, UnitCalib]
    probe: CsvProbe
    regimes: RegimeCalib
    run_threshold: float = RUN_THRESHOLD
    off_threshold: float = OFF_THRESHOLD
    phase_b_start: int = 0
    scale_mode: str = "phase_b"
    source: str = ""
    reference_stats: dict = field(default_factory=dict)


# ---------------------------------------------------------------- 基础工具

def _rle(seq) -> list[tuple]:
    """run-length 编码 → [(value, start, length)]。"""
    out: list[tuple] = []
    start = 0
    for i in range(1, len(seq)):
        if seq[i] != seq[start]:
            out.append((seq[start], start, i - start))
            start = i
    out.append((seq[start], start, len(seq) - start))
    return out


def _segments(states: np.ndarray) -> list[tuple[int, int, int]]:
    """状态链 → [(state, start, len)]。"""
    return [(int(v), s, L) for v, s, L in _rle(states)]


def _states_of(cf: np.ndarray) -> np.ndarray:
    st = np.ones(len(cf), dtype=np.int8)
    st[cf > RUN_THRESHOLD] = RUN
    st[cf <= OFF_THRESHOLD] = OFF
    return st


def _cat_of(cf: np.ndarray) -> np.ndarray:
    """H/L/- 三档（设计 §3.3）。"""
    return np.where(cf > RUN_THRESHOLD, "H",
                    np.where(cf > OFF_THRESHOLD, "L", "-"))


def _pct(vals, qs, default=0.0) -> list[float]:
    a = np.asarray(vals, dtype=np.float64)
    if a.size == 0:
        return [float(default)] * len(qs)
    return [float(v) for v in np.percentile(a, qs)]


def _log_fit(lens) -> tuple[float, float]:
    a = np.log(np.asarray(lens, dtype=np.float64))
    if a.size == 0:
        return (0.0, 0.0)
    return (float(a.mean()), float(a.std()))


def _diff_std_lowpass(cf: np.ndarray, segs, min_len: int = _LONG_DIFF_LEN) -> float:
    """长运行段：去 _ROLL_K 分钟居中滚动均值后的 HF 残差 diff std。"""
    parts = []
    for s, s0, L in segs:
        if s != RUN or L < min_len:
            continue
        x = cf[s0:s0 + L]
        k = _ROLL_K
        if len(x) <= k:
            continue
        c = np.convolve(x, np.ones(k) / k, mode="valid")
        resid = x[k // 2: k // 2 + len(c)] - c
        parts.append(np.diff(resid))
    if not parts:
        return 0.0
    return float(np.concatenate(parts).std())


def _drift_stats(cf: np.ndarray, segs, mu: float) -> tuple[float, float]:
    """(band, tau_h)：长运行段逐小时均值 std/mu + lag-1 自相关时间尺度。"""
    hours = []
    for s, s0, L in segs:
        if s != RUN or L < _LONG_DIFF_LEN:
            continue
        x = cf[s0:s0 + L]
        h = x[: len(x) // 60 * 60].reshape(-1, 60).mean(axis=1)
        hours.append(h)
    if not hours or mu <= 0:
        return (0.0, 3.0)
    hh = np.concatenate(hours)
    band = float(hh.std() / mu)
    tau = 3.0
    if len(hh) >= 50:
        x = hh - hh.mean()
        r1 = float(np.dot(x[:-1], x[1:]) / max(np.dot(x, x), 1e-9))
        if 0.0 < r1 < 0.999:
            tau = float(np.clip(-1.0 / np.log(r1), 0.5, 24.0))
    return (band, tau)


def _transition_params(cf: np.ndarray, st: np.ndarray):
    """过渡带参数：下降沿（步数/首步比例/衰减比例）+ 上升沿（两步概率/中间值比例）。"""
    n = len(cf)
    k_list, r1_list, dec_list = [], [], []
    up_total = up_two = 0
    mids: list[float] = []
    for idx in range(1, n):
        if st[idx] != RUN and st[idx - 1] == RUN:
            x0s = cf[max(0, idx - 8):max(0, idx - 3)]
            x0 = float(np.median(x0s)) if len(x0s) else float(cf[idx - 1])
            tgt = float(np.median(cf[idx:idx + 60]))
            if abs(x0 - tgt) < 1e-9:
                continue
            x1, x1j = None, None
            for j in range(max(0, idx - 6), min(n, idx + 9)):
                if cf[j] < 0.6 * x0 and cf[j] > tgt * 0.5:
                    x1, x1j = float(cf[j]), j
                    break
            if x1 is None:
                x1, x1j = float(cf[idx]), idx
            r1 = (x0 - x1) / (x0 - tgt)
            if -0.2 <= r1 <= 1.2:
                r1_list.append(r1)
            k, kend = None, None
            for j in range(x1j, min(n, x1j + 10)):
                if abs(cf[j] - tgt) <= max(0.4 * tgt, 5.0):
                    k, kend = j - x1j + 1, j
                    break
            if k is None:
                k, kend = min(6, n - x1j), min(n - 1, x1j + 5)
            k_list.append(min(k, 6))
            for j in range(x1j, kend):
                if abs(cf[j] - tgt) > 1e-9:
                    r = (cf[j + 1] - tgt) / (cf[j] - tgt)
                    if 0.0 <= r <= 1.0:
                        dec_list.append(float(r))
        elif st[idx] == RUN and st[idx - 1] != RUN:
            up_total += 1
            ref = float(np.median(cf[idx:idx + 30]))
            if ref > 0 and cf[idx] < 0.75 * ref:
                up_two += 1
                mids.append(float(cf[idx] / ref))
    # 汇聚
    steps: dict[int, float] = {}
    if k_list:
        for k, c in zip(*np.unique(k_list, return_counts=True)):
            steps[int(k)] = float(c) / len(k_list)
    lo1, hi1 = _pct(r1_list, [10, 90], default=0.5)
    lod, hid = _pct(dec_list, [10, 90], default=0.05)
    lom, him = _pct(mids, [10, 90], default=0.5)
    return {
        "steps": steps,
        "ratio1": (float(np.clip(lo1, 0.05, 1.0)), float(np.clip(hi1, 0.05, 1.0))),
        "decay": (float(np.clip(lod, 0.001, 0.9)), float(np.clip(hid, 0.001, 0.9))),
        "up_two_p": up_two / max(up_total, 1),
        "up_mid": (float(np.clip(lom, 0.05, 0.9)), float(np.clip(him, 0.05, 0.9))),
    }


# ---------------------------------------------------------------- 单台标定

def _unit_calib(unit: str, cf: np.ndarray, cg: np.ndarray) -> UnitCalib:
    st = _states_of(cf)
    segs = _segments(st)
    run_mask = st == RUN

    # 运行段：均值/波动（全运行点，同设计 §3.5 口径）
    mu_run = float(cf[run_mask].mean()) if run_mask.any() else 0.0
    sigma_run = float(cf[run_mask].std()) if run_mask.any() else 0.0
    run_segs = [(s0, L) for s, s0, L in segs if s == RUN and L >= _MAIN_MIN_LEN]
    means = [float(cf[s0:s0 + L].mean()) for s0, L in run_segs]
    seg_level_std = float(np.std(means)) if len(means) > 1 else 0.0
    diff_std = _diff_std_lowpass(cf, segs)
    drift_band, drift_tau_h = _drift_stats(cf, segs, mu_run)

    # 导叶映射（运行点最小二乘）
    if run_mask.sum() > 2:
        slope, intercept = np.polyfit(cf[run_mask], cg[run_mask], 1)
        resid = cg[run_mask] - np.polyval([slope, intercept], cf[run_mask])
        vane_resid = float(resid.std())
    else:
        slope, intercept, vane_resid = 0.0, float(np.median(cg)), 0.0
    vane_p50 = float(np.median(cg[run_mask])) if run_mask.any() else 0.0

    # STANDBY（长段读数 + 长短成分）
    sb_segs = [(s0, L) for s, s0, L in segs if s == STANDBY]
    sb_long = [(s0, L) for s0, L in sb_segs if L > _SB_LONG_MIN]
    sb_short = [L for s0, L in sb_segs if L <= _SB_LONG_MIN]
    if sb_long:
        pooled = np.concatenate([cf[s0:s0 + L] for s0, L in sb_long])
        standby_mu = float(pooled.mean())
        within = np.mean([cf[s0:s0 + L].var() for s0, L in sb_long if L >= 10])
        standby_sigma = float(np.sqrt(max(within, 0.0)))
        between2 = max(float(pooled.std()) ** 2 - standby_sigma ** 2, 0.0)
        standby_seg_std = float(np.sqrt(between2))
    else:
        standby_mu = float(np.median(cf[st == STANDBY])) if (st == STANDBY).any() else 0.0
        standby_sigma = standby_seg_std = 0.0
    standby_pts = st == STANDBY
    standby_cg = float(np.median(cg[standby_pts])) if standby_pts.any() else 0.0
    standby_long_p = len(sb_long) / max(len(sb_segs), 1)
    standby_ln = _log_fit([L for _, L in sb_long])
    standby_short_p50 = float(np.median(sb_short)) if sb_short else 0.0

    # OFF
    off_pts = st == OFF
    off_cf = float(np.median(cf[off_pts])) if off_pts.any() else 0.0
    off_cg = float(np.median(cg[off_pts])) if off_pts.any() else 0.0
    off_segs = [(s0, L) for s, s0, L in segs if s == OFF]
    off_short = [L for s0, L in off_segs if L <= _SB_LONG_MIN]
    off_long = [L for s0, L in off_segs if L > _SB_LONG_MIN]
    off_short_p = len(off_short) / max(len(off_segs), 1)
    off_ln = _log_fit(off_long)

    # 转移计数（自指清零）+ 时间占比
    counts = np.zeros((3, 3), dtype=int)
    for a, b in zip(st[:-1], st[1:]):
        counts[a, b] += 1
    np.fill_diagonal(counts, 0)
    init_dist = np.bincount(st, minlength=3).astype(float) / max(len(st), 1)

    # 过渡带
    tp = _transition_params(cf, st)

    return UnitCalib(
        unit=unit,
        mu_run=mu_run, sigma_run=sigma_run, seg_level_std=seg_level_std,
        diff_std=diff_std, drift_band=drift_band, drift_tau_h=drift_tau_h,
        vane_p50=vane_p50, vane_slope=float(slope), vane_intercept=float(intercept),
        vane_resid_std=vane_resid,
        standby_mu=standby_mu, standby_sigma=standby_sigma,
        standby_seg_std=standby_seg_std, standby_cg=standby_cg,
        off_cf=off_cf, off_cg=off_cg,
        switch_counts=counts, init_dist=init_dist,
        run_len_ln=_log_fit([L for _, L in run_segs]),
        standby_long_p=standby_long_p, standby_ln=standby_ln,
        standby_short_p50=standby_short_p50,
        off_short_p=off_short_p, off_ln=off_ln,
        trans_down_steps=tp["steps"], trans_down_ratio1=tp["ratio1"],
        trans_down_decay=tp["decay"], trans_up_two_p=tp["up_two_p"],
        trans_up_mid_ratio=tp["up_mid"],
        run_lens=[L for _, L in run_segs],
    )


# ---------------------------------------------------------------- 联合层标定

def _merge_flicker(regimes: np.ndarray, window: int = _FLICKER_WINDOW
                   ) -> list[tuple[str, int, int]]:
    """flicker 吸收：夹在相同主 regime 之间、长度 < window 的非主段并入主段。

    返回 [(regime, start, length)]（regime ∈ REGIMES）。
    """
    segs = _rle(regimes)
    changed = True
    while changed:
        changed = False
        out: list[tuple] = []
        i = 0
        while i < len(segs):
            c, s, L = segs[i]
            if (c == "MIX" and L < window and out and i + 1 < len(segs)
                    and out[-1][0] != "MIX" and segs[i + 1][0] == out[-1][0]):
                pc, ps, pL = out.pop()
                out.append((pc, ps, pL + L + segs[i + 1][2]))
                i += 2
                changed = True
                continue
            out.append((c, s, L))
            i += 1
        merged: list[tuple] = []
        for c, s, L in out:
            if merged and merged[-1][0] == c:
                pc, ps, pL = merged.pop()
                merged.append((pc, ps, pL + L))
            else:
                merged.append((c, s, L))
        segs = merged
    return segs


def _regime_calib(cats: dict[str, np.ndarray], units: list[str],
                  unit_calibs: dict[str, UnitCalib]) -> RegimeCalib:
    n = len(next(iter(cats.values())))
    combo = np.array(["/".join(cats[u][i] for u in units) for i in range(n)])
    base = np.array([_P2R.get(c, "MIX") for c in combo])
    episodes = _merge_flicker(base)

    lens: dict[str, list[int]] = {r: [] for r in REGIMES}
    for c, s, L in episodes:
        lens[c].append(int(L))
    shares = {r: sum(v) / n for r, v in lens.items()}

    counts = np.zeros((6, 6), dtype=int)
    for (c0, _, _), (c1, _, _) in zip(episodes, episodes[1:]):
        counts[REGIMES.index(c0), REGIMES.index(c1)] += 1
    np.fill_diagonal(counts, 0)
    trans = (counts + 0.5) / (counts + 0.5).sum(axis=1, keepdims=True)

    # MIX 组合权重（按时间；H 映为 L——RUN 段只由 R* regime 产生，见模块 docstring）
    mix_counter: dict[str, int] = {}
    for c, s, L in _rle(combo):
        if c in _MAIN5:
            continue
        c2 = c.replace("H", "L")
        mix_counter[c2] = mix_counter.get(c2, 0) + int(L)
    total = sum(mix_counter.values()) or 1
    mix_weights = sorted(
        [(c, v / total) for c, v in mix_counter.items() if v / total >= 0.005],
        key=lambda kv: -kv[1])

    # 时长夹逼：主 regime 用原始 RUN 段 p10/p90（判据 2 参考区间）收口
    clip: dict[str, tuple[float, float]] = {}
    for r in REGIMES:
        if r in _R2UNIT:
            lens_raw = unit_calibs[_R2UNIT[r]].run_lens or lens[r] or [1]
            p10, p90 = _pct(lens_raw, [10, 90], default=1.0)
            lo = max(1.0, 1.05 * p10)
            hi = max(2.0, 0.95 * p90)
            clip[r] = (lo, max(hi, lo * 1.05))   # 单段时 p10==p90，保底 hi > lo
        else:
            vals = lens[r] or [1]
            clip[r] = (1.0, max(2.0, 3.0 * float(np.max(vals))))

    # 分层采样参数（state_machine v2）：宏观 R*/GAP 轮换 + 微观 GAP 内三态
    gap_lens: list[int] = []
    macro_nodes: list[tuple[str, int]] = []
    micro_segs: list[tuple[str, int]] = []
    i = 0
    while i < len(episodes):
        c, _, L = episodes[i]
        if c in _R2UNIT:
            macro_nodes.append((c, int(L)))
            i += 1
            continue
        tot = 0
        while i < len(episodes) and episodes[i][0] not in _R2UNIT:
            c2, _, L2 = episodes[i]
            micro_segs.append((c2, int(L2)))
            tot += int(L2)
            i += 1
        gap_lens.append(tot)
        macro_nodes.append(("GAP", tot))

    macro_names = tuple(_R2UNIT) + ("GAP",)
    mcnt = np.zeros((len(macro_names),) * 2, dtype=np.float64)
    for (c0, L0), (c1, _) in zip(macro_nodes, macro_nodes[1:]):
        mcnt[macro_names.index(c0), macro_names.index(c1)] += float(L0)
    np.fill_diagonal(mcnt, 0.0)
    macro_trans = (mcnt + 0.5) / (mcnt + 0.5).sum(axis=1, keepdims=True)

    micro_names = ("NONE", "STOP", "MIX")
    tot_gap = sum(gap_lens) or 1
    micro_share = {s: sum(L for c, L in micro_segs if c == s) / tot_gap
                   for s in micro_names}
    m3 = np.zeros((3, 3), dtype=np.float64)
    for (c0, _), (c1, _) in zip(micro_segs, micro_segs[1:]):
        m3[micro_names.index(c0), micro_names.index(c1)] += 1.0
    np.fill_diagonal(m3, 0.0)
    micro_trans = (m3 + 0.5) / (m3 + 0.5).sum(axis=1, keepdims=True)

    return RegimeCalib(shares=shares, lens=lens, trans=trans,
                       mix_weights=mix_weights, clip=clip,
                       gap_lens=gap_lens, macro_trans=macro_trans,
                       micro_share=micro_share, micro_trans=micro_trans)


# ---------------------------------------------------------------- CSV 探针

def _probe_csv(path: Path) -> CsvProbe:
    with open(path, "rb") as f:
        head = f.read(131072)
    lines = head.decode("gbk", errors="replace").splitlines()
    header = lines[0] if lines else ""
    chunk = head
    crlf = chunk.count(b"\r\n")
    lf_only = chunk.count(b"\n") - crlf
    line_ending = "\r\n" if crlf >= lf_only else "\n"

    widths = {"mo": set(), "d": set(), "h": set(), "mi": set(), "s": set()}
    dec_counter: dict[int, int] = {}
    with open(path, "rb") as f:
        f.readline()
        for _ in range(2000):
            ln = f.readline()
            if not ln:
                break
            s = ln.decode("gbk", errors="replace").strip()
            parts = s.split(",")
            if len(parts) < 2:
                continue
            ts = parts[0].split(" ")
            if len(ts) != 2:
                continue
            md = ts[0].split("/")
            hms = ts[1].split(":")
            if len(md) == 3 and len(hms) == 3:
                widths["mo"].add(len(md[0]))
                widths["d"].add(len(md[1]))
                widths["h"].add(len(hms[0]))
                widths["mi"].add(len(hms[1]))
                widths["s"].add(len(hms[2]))
            for v in parts[2:]:
                if "." in v:
                    dec_counter[len(v.split(".")[1])] = \
                        dec_counter.get(len(v.split(".")[1]), 0) + 1
    decimals = max(dec_counter, key=dec_counter.get) if dec_counter else 6
    # 无补零风格：任一字段出现 1 位宽度 → 整个时间戳不补零。
    # 字段单独判断有采样偏差（如样本全落在 5/29，日宽恒为 2 位），须用全局证据兜底。
    nopad = any(1 in w for w in widths.values())
    dt_fmt = {
        "month_lz": (not nopad) and widths["mo"] == {2},
        "day_lz": (not nopad) and widths["d"] == {2},
        "hour_lz": (not nopad) and widths["h"] == {2},
        "minute_lz": (not nopad) and widths["mi"] == {2},
        "second_lz": (not nopad) and widths["s"] == {2},
    }
    return CsvProbe(header_line=header, line_ending=line_ending,
                    decimals=decimals, dt_fmt=dt_fmt)


# ---------------------------------------------------------------- 自对比基线 / 包络 / 直方图

def _pattern_dist(cats: dict, units: list[str], sub) -> dict[str, float]:
    """联合模式占比（cats 为相位切片内的 H/L/- 数组）。"""
    arrs = {u: cats[u][sub] for u in units}
    n = len(next(iter(arrs.values())))
    combo = np.array(["/".join(arrs[u][i] for u in units) for i in range(n)])
    vals, cnts = np.unique(combo, return_counts=True)
    return {str(v): float(c) / max(n, 1) for v, c in zip(vals, cnts)}


def _half_stats(cf, cg, thr=RUN_THRESHOLD):
    """半段口径统计（与 archive._unit_stats 同定义；不反向依赖 archive）。"""
    run = cf > thr
    mu = float(cf[run].mean()) if run.any() else 0.0
    ds = _diff_std_lowpass(cf, _segments(_states_of(cf))) if run.any() else 0.0
    vp = float(np.median(cg[run])) if run.any() else 0.0
    low = cf[cf <= thr]
    lp = float(np.median(low)) if low.size else 0.0
    return mu, ds, vp, lp


def _rel(a: float, b: float, floor: float) -> float:
    return float(abs(float(a) - float(b)) / max(abs(float(b)), float(floor)))


def _self_baseline(units, cf_idx, cg_idx, arr, cats, sl) -> dict:
    """参考相位前后半段互比（自对比基线）：同一度量在真实数据内部的噪声底。"""
    n = (sl.stop if sl.stop is not None else len(arr)) - sl.start
    half = n // 2
    r1, r2 = slice(0, half), slice(half, n)
    a1 = slice(sl.start, sl.start + half)
    a2 = slice(sl.start + half, sl.stop)
    tv = tv_distance(_pattern_dist(cats, units, r1),
                     _pattern_dist(cats, units, r2))
    mu_e, ds_e, vp_e, lp_e = {}, {}, {}, {}
    for u in units:
        cg = cg_idx.get(u)
        cga = arr[a1, cg] if cg is not None else np.zeros(half)
        cgb = arr[a2, cg] if cg is not None else np.zeros(n - half)
        h1 = _half_stats(arr[a1, cf_idx[u]], cga)
        h2 = _half_stats(arr[a2, cf_idx[u]], cgb)
        mu_e[u] = _rel(h1[0], h2[0], 1e-9)
        ds_e[u] = _rel(h1[1], h2[1], 1e-9)
        vp_e[u] = _rel(h1[2], h2[2], 1.0)
        lp_e[u] = _rel(h1[3], h2[3], 1.0)
    # MMD 自对比基线：参考前后半段 jointly (cf, cg) 的 RBF 核 MMD²
    mmd_max = 0.0
    for u in units:
        cg = cg_idx.get(u)
        cga = arr[a1, cg] if cg is not None else np.zeros(half)
        cgb = arr[a2, cg] if cg is not None else np.zeros(n - half)
        Ma = np.column_stack([arr[a1, cf_idx[u]], cga])
        Mb = np.column_stack([arr[a2, cf_idx[u]], cgb])
        mmd_max = max(mmd_max, mmd_rbf(Ma, Mb))
    return {
        "mode_tv": float(tv),
        "run_mean_relerr_max": max(mu_e.values(), default=0.0),
        "diff_std_relerr_max": max(ds_e.values(), default=0.0),
        "vane_p50_relerr_max": max(vp_e.values(), default=0.0),
        "low_p50_relerr_max": max(lp_e.values(), default=0.0),
        "mmd_max": float(mmd_max),
    }


# ---------------------------------------------------------------- 入口

def _columns(names: list[str]) -> tuple[dict[str, int], dict[str, int]]:
    cf_idx, cg_idx = {}, {}
    for i, n in enumerate(names):
        m1 = _CF_RE.search(n)
        m2 = _CG_RE.search(n)
        if m1:
            cf_idx[m1.group(1)] = i
        if m2:
            cg_idx[m2.group(1)] = i
    return cf_idx, cg_idx


def calibrate(source: str | Path, scale_mode: str = "phase_b",
              raw_csv: str | Path | None = None) -> CalibParams:
    """参考 Parquet → CalibParams（相位切分 + 单台标定 + 联合层 + 格式探针）。"""
    source = Path(source)
    table = pq.read_table(source)
    names = list(table.column_names)
    cf_idx, cg_idx = _columns(names)
    if not cf_idx:
        raise ValueError(f"参考文件未找到 *CF001 列：{names}")
    units = sorted(cf_idx.keys())
    arr = np.column_stack([
        table.column(i).to_numpy(zero_copy_only=False).astype(np.float64)
        for i in range(table.num_columns)])

    # 相位切分：首行 CF 高值（>1000）起
    probe_unit = "11" if "11" in cf_idx else units[0]
    mb = arr[:, cf_idx[probe_unit]] > 1000.0
    if not mb.any():
        raise ValueError("参考数据未出现高值运行段（>1000），无法标定")
    sb = int(np.argmax(mb))
    sl = slice(0, sb) if scale_mode == "phase_a" else slice(sb, None)
    if (sl.stop or len(mb)) - sl.start < 500:
        raise ValueError(f"相位切片过短：{scale_mode} 仅 {(sl.stop or len(mb)) - sl.start} 行")

    unit_calibs = {}
    cats = {}
    for u in units:
        cf = arr[sl, cf_idx[u]]
        cg = arr[sl, cg_idx[u]] if u in cg_idx else np.zeros_like(cf)
        unit_calibs[u] = _unit_calib(u, cf, cg)
        cats[u] = _cat_of(cf)

    regimes = _regime_calib(cats, units, unit_calibs)

    # 格式探针：优先同目录 CSV（真实原始文件），否则用 FDL 声明兜底
    probe_path = Path(raw_csv) if raw_csv else None
    if probe_path is None:
        siblings = sorted(source.parent.glob("*.csv"))
        probe_path = siblings[0] if siblings else None
    if probe_path and probe_path.exists():
        probe = _probe_csv(probe_path)
    else:
        probe = CsvProbe(header_line="")   # writeback 侧再回退到 FDL 声明

    # 参考统计（判据 2/3 对照物，随 calib.json 落盘）
    n_all = len(cats[probe_unit])
    combo = np.array(["/".join(cats[u][i] for u in units) for i in range(n_all)])
    vals, cnts = np.unique(combo, return_counts=True)
    patterns = {str(v): float(c) / n_all for v, c in zip(vals, cnts)}

    # 包络 / 运行域直方图 / 自对比基线（m14-eval 维度①③ 原料）
    env_all, run_hist = {}, {}
    for u in units:
        cf_u = arr[sl, cf_idx[u]]
        cg_u = arr[sl, cg_idx[u]] if u in cg_idx else np.zeros_like(cf_u)
        env_all[u] = {"cf": envelope(cf_u), "cg": envelope(cg_u)}
        run_cf = cf_u[cf_u > RUN_THRESHOLD]
        edges = quantile_edges(run_cf, 10)
        run_hist[u] = ({"edges": edges, "density": hist_density(run_cf, edges)}
                       if edges else None)
    baseline = _self_baseline(units, cf_idx, cg_idx, arr, cats, sl)

    # MMD 参考样本（jointly cf/cg，等距子采样 ≤400 点；旧版本归档时不存样本仍兼容）
    mmd_samples: dict[str, list] = {}
    for u in units:
        cf_u = arr[sl, cf_idx[u]]
        cg_u = arr[sl, cg_idx[u]] if u in cg_idx else np.zeros_like(cf_u)
        M = np.column_stack([cf_u, cg_u])
        idx = np.linspace(0, M.shape[0] - 1,
                          min(M.shape[0], 400)).astype(int)
        mmd_samples[u] = M[idx].tolist()

    ref = {
        "patterns": patterns,
        "run_len_p": {u: _pct(unit_calibs[u].run_lens or [0], [10, 50, 90])
                      for u in units},
        "run_mu": {u: unit_calibs[u].mu_run for u in units},
        "run_diff_std": {u: unit_calibs[u].diff_std for u in units},
        "vane_p50": {u: unit_calibs[u].vane_p50 for u in units},
        "low_p50": {u: float(np.median(arr[sl, cf_idx[u]][
            arr[sl, cf_idx[u]] <= RUN_THRESHOLD])) for u in units},
        "hourly_band": {u: unit_calibs[u].drift_band for u in units},
        "envelope": env_all,
        "run_cf_hist": run_hist,
        "mmd_samples": mmd_samples,
        "baseline": baseline,
    }

    return CalibParams(units=unit_calibs, probe=probe, regimes=regimes,
                       phase_b_start=sb, scale_mode=scale_mode,
                       source=str(source), reference_stats=ref)


# ---------------------------------------------------------------- JSON 序列化

def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    return obj


def calib_to_json(calib: CalibParams) -> dict:
    """CalibParams → JSON-safe dict（calib.json 落盘用）。"""
    return _jsonable({
        "source": calib.source,
        "scale_mode": calib.scale_mode,
        "phase_b_start": calib.phase_b_start,
        "run_threshold": calib.run_threshold,
        "off_threshold": calib.off_threshold,
        "units": {u: vars(uc) for u, uc in calib.units.items()},
        "regimes": {
            "shares": calib.regimes.shares,
            "lens": calib.regimes.lens,
            "trans": calib.regimes.trans,
            "mix_weights": calib.regimes.mix_weights,
            "clip": calib.regimes.clip,
            "gap_lens": calib.regimes.gap_lens,
            "macro_trans": calib.regimes.macro_trans,
            "micro_share": calib.regimes.micro_share,
            "micro_trans": calib.regimes.micro_trans,
        },
        "probe": vars(calib.probe),
        "reference_stats": calib.reference_stats,
    })
