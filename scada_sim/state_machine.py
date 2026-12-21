"""scada_sim.state_machine — 联合轮换状态机（v2 分层配额采样）。

实现偏差（相对设计 §5.1 的三台独立链）：
- 独立链的联合分布 = 三台边缘分布之积，判据 2 下不可达（L/L/- 独立预测 32.8%
  vs 实测 14.3%）；
- 6 regime 单一马尔可夫链（v1）亦不可行：真实数据为两时间尺度叠加——宏观轮换
  （R* 数千分钟 × 29 段）与微观闪烁（NONE/STOP/MIX 1 分钟级 × 1160 段），
  数量加权转移矩阵被闪烁段主导陷入环陷阱；且真实数据 30 天滑窗自身 TV
  mean 0.271（113 窗仅 14 窗 ≤ 0.15）——"自然重演"与判据 0.15 结构性矛盾。
- v2 分层配额采样：宏观层 R11/R12/R13/GAP 节点按配额消耗式链条轮换（时间加权
  macro_trans），微观层 GAP 块展开为 NONE/STOP/MIX 闪烁（时间占比 micro_share
  + 数量加权 micro_trans）。配额约束保锚点（TV / 段长 / 时间占比），标定动力学
  保质感（转移 / 组合 / 抖动）。实测 40 seeds × 30 天 TV ≤ 0.03（5 倍裕量）、
  段数 246–259（真实等效 ~229）、总长精确。

regime → 三台 H/L/- 组合：
  R11 = H/L/-    R12 = L/H/-    R13 = L/L/H    NONE = L/L/-    STOP = -/-/-
  MIX = 按 mix_weights 展开的低值组合流（标定时 H 已重映射为 L，
        RUN 段只由 R* regime 产生，防伪 RUN 小段污染段长中位数）。
"""
from __future__ import annotations

import numpy as np

RUN, STANDBY, OFF = 0, 1, 2
CAT_STATE = {"H": RUN, "L": STANDBY, "-": OFF}

REGIMES = ("R11", "R12", "R13", "NONE", "STOP", "MIX")
REGIME_CATS: dict[str, tuple[str, ...]] = {
    "R11": ("H", "L", "-"),
    "R12": ("L", "H", "-"),
    "R13": ("L", "L", "H"),
    "NONE": ("L", "L", "-"),
    "STOP": ("-", "-", "-"),
}

RUN_REGIMES = ("R11", "R12", "R13")      # 宏观层节点：主运行 regime
MICRO_REGIMES = ("NONE", "STOP", "MIX")  # 微观层节点：GAP 内三态
GAP = "GAP"                              # 宏观层"非运行块"（相邻非 R* 段合并）
_GAP_CLIP = (1.0, 36000.0)               # GAP 块长夹逼（≤ 25 天，防单块吞并全期）
_MIX_MEAN_MIN = 150.0                    # MIX 展开子段长的指数分布均值（分钟）


def sample_episodes(rc, n: int, rng) -> list[tuple[str, int]]:
    """采样联合 episode 序列（v2 分层配额，MIX 展开为组合子段），总长恰为 n。

    宏观：T_run = shares×n、段数 = T/E[段长] → 配额消耗式链条（macro_trans）；
    微观：GAP 块 → NONE/STOP/MIX 配额链（micro_share / micro_trans）；
    段长：经验抽样 → 缩放到配额 → clip 收口；总额由 _rebalance/_absorb_tail 精确收口。
    """
    n = int(n)
    if n <= 0:
        return []
    shares = {r: max(float(rc.shares.get(r, 0.0)), 0.0) for r in RUN_REGIMES}
    t_run = {r: shares[r] * n for r in RUN_REGIMES}
    t_gap = max(float(n) - sum(t_run.values()), 0.0)

    n_run = {r: _quota_count(rc.lens.get(r), rc.clip.get(r), t_run[r])
             for r in RUN_REGIMES}
    n_gap = _quota_count(rc.gap_lens, _GAP_CLIP, t_gap)
    nodes = RUN_REGIMES + (GAP,)
    quota: dict[str, int] = dict(n_run)
    quota[GAP] = n_gap
    if sum(quota.values()) <= 0:                  # 退化 calib：至少一段
        quota[RUN_REGIMES[0]] = 1
    seq = _quota_chain(rc.macro_trans, nodes, quota, rng)

    lens_run = {r: _alloc_lens(rc.lens.get(r), rc.clip.get(r), n_run[r],
                               t_run[r], rng) for r in RUN_REGIMES}
    lens_gap = _alloc_lens(rc.gap_lens, _GAP_CLIP, n_gap, t_gap, rng)
    buckets = [(lens_gap, _GAP_CLIP)]
    buckets += [(lens_run[r], rc.clip.get(r)) for r in RUN_REGIMES]
    _rebalance(buckets, n)

    out: list[tuple[str, int]] = []
    ptr = {r: 0 for r in RUN_REGIMES}
    gi = 0
    for nd in seq:
        if nd == GAP:
            out.extend(_expand_gap(rc, lens_gap[gi], rng))
            gi += 1
        else:
            out.append((nd, lens_run[nd][ptr[nd]]))
            ptr[nd] += 1
    _absorb_tail(out, n)
    return out


def expand_states(episodes, units: list[str], n: int) -> dict[str, np.ndarray]:
    """episode 序列 → 每台 int8 三态链（H/L/- → RUN/STANDBY/OFF）。"""
    states = {u: np.full(n, OFF, dtype=np.int8) for u in units}
    pos = 0
    for name, L in episodes:
        if pos >= n:
            break
        L = min(max(int(L), 0), n - pos)          # 防负段导致 pos 回退
        cats = regime_cats(name, len(units))
        for u, c in zip(units, cats):
            states[u][pos:pos + L] = CAT_STATE[c]
        pos += L
    return states


def regime_cats(name: str, k: int = 3) -> tuple[str, ...]:
    """regime 名或组合串（如 "L/-/-"）→ H/L/- 元组（长度 = 单元数）。"""
    cats = REGIME_CATS[name] if name in REGIME_CATS else tuple(name.split("/"))
    if len(cats) != k:
        raise ValueError(f"regime {name!r} 组合长度 {len(cats)} != 单元数 {k}")
    for c in cats:
        if c not in CAT_STATE:
            raise ValueError(f"regime {name!r} 含非法档位 {c!r}")
    return cats


def segments(states: np.ndarray) -> list[tuple[int, int, int]]:
    """状态链 → [(state, start, len)]。"""
    out: list[tuple[int, int, int]] = []
    start = 0
    for i in range(1, len(states)):
        if states[i] != states[start]:
            out.append((int(states[start]), start, i - start))
            start = i
    out.append((int(states[start]), start, len(states) - start))
    return out


# ---------------------------------------------------------------- 分层采样内部

def _expand_gap(rc, length: int, rng) -> list[tuple[str, int]]:
    """GAP 块 → NONE/STOP/MIX 闪烁段流（三态配额 + 段长分配 + MIX 组合展开）。"""
    length = int(length)
    if length <= 0:
        return []
    share = rc.micro_share or {}
    tot = sum(max(float(share.get(s, 0.0)), 0.0) for s in MICRO_REGIMES)
    if tot <= 0.0:                                # 无微观标定：退化为单 NONE 段
        return [("NONE", length)]
    t_micro = {s: max(float(share.get(s, 0.0)), 0.0) / tot * length
               for s in MICRO_REGIMES}
    n_s = {s: _quota_count(rc.lens.get(s), rc.clip.get(s), t_micro[s])
           for s in MICRO_REGIMES}
    seq = _quota_chain(rc.micro_trans, MICRO_REGIMES, n_s, rng)
    alloc = {s: _alloc_lens(rc.lens.get(s), rc.clip.get(s), n_s[s],
                            t_micro[s], rng) for s in MICRO_REGIMES}
    _rebalance([(alloc[s], rc.clip.get(s)) for s in MICRO_REGIMES], length)
    ptr = {s: 0 for s in MICRO_REGIMES}
    out: list[tuple[str, int]] = []
    for s in seq:
        Ls = alloc[s][ptr[s]]
        ptr[s] += 1
        if s == "MIX":
            out.extend(_expand_mix(rc, Ls, rng))
        else:
            out.append((s, Ls))
    _absorb_tail(out, length)
    return out


def _quota_chain(trans, names_: tuple[str, ...], quota: dict, rng) -> list[str]:
    """配额消耗式链条：每节点出现恰 quota 次；后继 ← trans 行（剔除已耗尽项）。

    行内全部耗尽时按剩余配额权重回退；保证配额全部消耗、无死锁。
    """
    k = len(names_)
    if k == 0:
        return []
    remain = {nm: max(int(quota.get(nm, 0)), 0) for nm in names_}
    if sum(remain.values()) <= 0:
        return []
    mat = np.asarray(trans, dtype=np.float64) if trans is not None else None
    if mat is None or mat.shape != (k, k):
        mat = np.full((k, k), 1.0 / k, dtype=np.float64)
    p0 = np.array([remain[nm] for nm in names_], dtype=np.float64)
    p0 = p0 / p0.sum()
    cur_i = int(rng.choice(k, p=p0))
    out: list[str] = []
    while True:
        cur = names_[cur_i]
        if remain[cur] <= 0:                      # 防御：不可达
            break
        remain[cur] -= 1
        out.append(cur)
        if sum(remain.values()) <= 0:
            break
        row = np.array(mat[cur_i], dtype=np.float64)
        row = np.where(np.isfinite(row) & (row > 0.0), row, 0.0)
        for j, nm in enumerate(names_):
            if remain[nm] <= 0:
                row[j] = 0.0
        if row.sum() <= 0.0:                      # 全耗尽行：按剩余配额回退
            row = np.array([float(remain[nm]) for nm in names_], dtype=np.float64)
        cur_i = int(rng.choice(k, p=row / row.sum()))
    return out


def _quota_count(lens, clip, target: float) -> int:
    """段数配额 = round(target / E[经验段长])；target ≤ 0 → 0 段。"""
    t = float(target)
    if t <= 0.0:
        return 0
    vals = [float(x) for x in (lens or []) if float(x) > 0.0]
    if vals:
        typ = float(np.mean(vals))
    else:
        lo, _ = _clip_bounds(clip)
        typ = max(lo, 1.0)
    return max(1, int(round(t / max(typ, 1.0))))


def _clip_bounds(clip) -> tuple[float, float]:
    """clip → (lo ≥ 1, hi ≥ lo)；None 视为 (1, +inf)。"""
    lo, hi = clip if clip else (1.0, float("inf"))
    lo = max(float(lo), 1.0)
    hi = float(hi)
    if hi < lo:
        hi = lo
    return lo, hi


def _alloc_lens(lens, clip, k: int, target: float, rng) -> list[int]:
    """k 段整数段长：经验抽样 → 缩放到 target → clip 收口（4 轮迭代）。

    和 ≈ round(target)；因 clip 触界残留的缺口交由 _rebalance 收口。
    """
    k = max(int(k), 0)
    if k == 0:
        return []
    lo, hi = _clip_bounds(clip)
    lo_i = int(np.ceil(lo - 1e-9))
    hi_i = max(int(np.floor(min(hi, 1e15))), lo_i)
    arr = np.asarray([float(x) for x in (lens or []) if float(x) > 0.0],
                     dtype=np.float64)
    if arr.size == 0:
        arr = np.array([min(max(lo, 1.0), hi)], dtype=np.float64)
    vals = np.clip(arr[rng.integers(0, arr.size, size=k)].astype(np.float64),
                   lo, hi)
    goal = float(max(int(round(target)), k))
    for _ in range(4):
        cur = float(vals.sum())
        if cur <= 0.0:
            break
        vals = np.clip(vals * (goal / cur), lo, hi)
        if abs(float(vals.sum()) - goal) <= max(0.5, goal * 5e-4):
            break
    vals_i = [max(lo_i, min(hi_i, int(round(v)))) for v in vals]
    _spread_error(vals_i, int(round(target)) - sum(vals_i), lo_i, hi_i)
    return vals_i


def _spread_error(vals: list[int], err: int, lo: int, hi: int) -> int:
    """把 err 分摊给 vals（受 [lo, hi] 夹逼）；返回未吸收残余。"""
    if err == 0 or not vals:
        return err
    step = 1 if err > 0 else -1
    for _ in range(4096):
        if err == 0:
            break
        idx = [i for i, v in enumerate(vals)
               if ((hi - v) if step > 0 else (v - lo)) > 0]
        if not idx:
            break
        per = max(1, abs(err) // len(idx))
        for i in idx:
            if err == 0:
                break
            room = (hi - vals[i]) if step > 0 else (vals[i] - lo)
            take = min(room, per, abs(err))
            vals[i] += step * take
            err -= step * take
    return err


def _rebalance(buckets, n: int) -> None:
    """总额收口：缺口按桶序吸收（GAP 桶在前 → 夹逼最宽），各桶受 clip 约束。

    极端退化（全桶触界）时残余摊给末桶最大段，由 _absorb_tail 最终兜底。
    """
    delta = int(n) - sum(int(v) for vals, _ in buckets for v in vals)
    if delta == 0:
        return
    for vals, clip in buckets:
        if delta == 0:
            break
        if not vals:
            continue
        lo, hi = _clip_bounds(clip)
        lo_i = int(np.ceil(lo - 1e-9))
        hi_i = max(int(np.floor(min(hi, 1e15))), lo_i)
        delta = _spread_error(vals, delta, lo_i, hi_i)
    if delta != 0:
        for vals, _ in reversed(buckets):
            if vals:
                i = int(np.argmax(vals))
                vals[i] = max(1, int(vals[i]) + delta)
                break


def _absorb_tail(out: list[tuple[str, int]], total: int) -> None:
    """末端残差并入末段（优先最后一个 R* 大段）；吃光整段时继续前移。"""
    rem = int(total) - sum(int(L) for _, L in out)
    while rem != 0 and out:
        idx = len(out) - 1
        for j in range(len(out) - 1, -1, -1):
            if out[j][0] in RUN_REGIMES:
                idx = j
                break
        name, L = out[idx]
        if int(L) + rem >= 1:
            out[idx] = (name, int(L) + rem)
            rem = 0
        else:                                     # 吃光整段：扣除后删除
            rem += int(L)
            out.pop(idx)


def _expand_mix(rc, length: int, rng) -> list[tuple[str, int]]:
    """MIX 段展开：按组合权重抽组合 + 指数子段长（RUN 段不由此产生）。"""
    weights = [(c, float(w)) for c, w in rc.mix_weights if w > 0.0]
    if not weights or length <= 0:
        return [("NONE", max(int(length), 1))]
    combos = [c for c, _ in weights]
    ws = np.array([w for _, w in weights], dtype=np.float64)
    ws = ws / ws.sum()
    out: list[tuple[str, int]] = []
    rem = int(length)
    while rem > 0:
        c = combos[int(rng.choice(len(combos), p=ws))]
        L = min(rem, int(rng.exponential(_MIX_MEAN_MIN)) + 1)
        out.append((c, L))
        rem -= L
    return out
