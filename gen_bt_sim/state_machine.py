"""gen_bt_sim.state_machine — 单链三态（RUN/STANDBY/OFF）配额采样。

与 `scada_sim.state_machine` 的差异：风机为**单机组**，无「三台联合 regime」层，
状态机退化为一条 3 态马尔可夫链；采样骨架复用同一套配额原语（`_quota_chain`
配额消耗式链条 / `_alloc_lens` 经验段长缩放 / `_rebalance` 总额收口），保证
「出现次数恰为配额、段长贴合经验分布、总帧数精确等于 n」。

模型：
- 配额：n_s = shares_s·n / E[段长_s]，s ∈ {H(RUN), L(STANDBY), -(OFF)}；
- 链条：`_quota_chain(trans, NAMES, quota)`——每态出现恰 quota_s 次，后继按
  转移矩阵行概率抽取（已耗尽项剔除）；
- 段长：`_alloc_lens`（经验池抽样 → 缩放到配额 → clip 收口）+ `_rebalance`；
- 兜底：极端 clip 触界时残差并入末段（保持总长恰为 n）。
"""
from __future__ import annotations

import numpy as np

from scada_sim.state_machine import (RUN, STANDBY, OFF, _alloc_lens,
                                     _quota_chain, _quota_count, _rebalance,
                                     segments)

NAMES = ("H", "L", "-")
CAT_STATE = {"H": RUN, "L": STANDBY, "-": OFF}
__all__ = ["RUN", "STANDBY", "OFF", "NAMES", "CAT_STATE", "segments",
           "sample_states"]


def sample_states(cal, n: int, rng) -> np.ndarray:
    """采样长度为 n 的单链三态序列（int8，0=RUN/1=STANDBY/2=OFF）。"""
    n = int(n)
    if n <= 0:
        return np.zeros(0, dtype=np.int8)

    shares = {nm: max(float(cal.shares.get(nm, 0.0)), 0.0) for nm in NAMES}
    tot = sum(shares.values())
    if tot <= 0.0:
        shares = {nm: 1.0 / len(NAMES) for nm in NAMES}
    else:
        shares = {nm: v / tot for nm, v in shares.items()}

    quota = {nm: _quota_count(cal.lens.get(nm), cal.clip.get(nm), shares[nm] * n)
             for nm in NAMES}
    seq = _quota_chain(np.asarray(cal.trans, dtype=np.float64), NAMES, quota, rng)
    if not seq:                                  # 退化：全 STANDBY（不可达分支兜底）
        return np.full(n, STANDBY, dtype=np.int8)

    alloc = {nm: _alloc_lens(cal.lens.get(nm), cal.clip.get(nm), quota[nm],
                             shares[nm] * n, rng) for nm in NAMES}
    _rebalance([(alloc[nm], cal.clip.get(nm)) for nm in NAMES], n)

    cursor = {nm: 0 for nm in NAMES}
    segs: list[tuple[int, int]] = []
    for nm in seq:
        i = cursor[nm]
        L = int(alloc[nm][i]) if i < len(alloc[nm]) else 1
        cursor[nm] = i + 1
        segs.append((CAT_STATE[nm], max(L, 1)))
    rem = n - sum(L for _, L in segs)
    while rem != 0 and segs:                     # 总额兜底：残差并入末段
        s, L = segs[-1]
        if L + rem >= 1:
            segs[-1] = (s, L + rem)
            rem = 0
        else:
            rem += L
            segs.pop()
    if rem > 0:                                   # 空链兜底（理论不可达）
        segs.append((STANDBY, rem))

    states = np.empty(n, dtype=np.int8)
    pos = 0
    for s, L in segs:
        L = min(L, n - pos)
        states[pos:pos + L] = s
        pos += L
    return states
