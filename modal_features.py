"""modal_features — 模态统计特征层约定（维度③ 层3 k-NN 嵌入空间）。

把任一模态的时序矩阵映射到**固定维、跨样本同序同量纲**的统计特征向量，
生成侧（特征导出）与评估侧（NAEEM k-NN Coverage/Density、判别不可分性、
模式坍缩检测）共用同一份定义——这是层3 k-NN 的空间约定，也是 P2 坍缩原料与
判别器特征的唯一来源。

约定（version 1.0）：

- `scada`（氧化风机，X 列序 = units × (current, guide_vane)，如 11/12/13）：
  每台 9 维 → `3*n_units` 维
  `[h_share, l_share, off_share, run_cf_mean, run_cf_std, run_cf_p50,
    run_cg_p50, run_len_p50_log, low_cf_p50]`
- `gen_bt`（风电发电机，列序 A1,BP,BS,BT,BU）：
  11 维
  `[h_share, l_share, off_share, bp_run_mean, bp_run_std, bp_run_p50,
    bt_run_p50, bt_run_std, bt_bp_corr, a1_run_p50, run_len_p50_log]`

状态划分与生成/评估同口径：RUN = CF/BP > 100，OFF = ≤ 1，其余 STANDBY。
特征值一律 float64；缺失/退化分支填 0.0（不产出 NaN，保证 k-NN 可用）。
"""
from __future__ import annotations

import numpy as np

from scada_sim.state_machine import OFF, RUN, STANDBY, segments

FEATURE_SPEC_VER = "1.0"
_RUN_THR = 100.0
_OFF_THR = 1.0
_GENBT_COLS = ("A1", "BP", "BS", "BT", "BU")


def _states(cf: np.ndarray) -> np.ndarray:
    st = np.ones(len(cf), dtype=np.int8)
    st[cf > _RUN_THR] = RUN
    st[cf <= _OFF_THR] = OFF
    return st


def _shares(st: np.ndarray) -> list[float]:
    n = max(len(st), 1)
    return [float(np.mean(st == RUN)), float(np.mean(st == STANDBY)),
            float(np.mean(st == OFF))]


def _run_len_p50(st: np.ndarray) -> float:
    lens = [L for s, _, L in segments(np.asarray(st)) if s == RUN]
    if not lens:
        return 0.0
    return float(np.log1p(np.median(lens)))


def _p50(x: np.ndarray, default: float = 0.0) -> float:
    return float(np.median(x)) if x.size else default


def feature_names(kind: str, n_units: int = 3) -> list[str]:
    """特征名（顺序 = `extract` 输出向量顺序）。"""
    if kind == "scada":
        names: list[str] = []
        for i in range(int(n_units)):
            p = f"u{i}"
            names.extend([f"{p}.h_share", f"{p}.l_share", f"{p}.off_share",
                          f"{p}.run_cf_mean", f"{p}.run_cf_std",
                          f"{p}.run_cf_p50", f"{p}.run_cg_p50",
                          f"{p}.run_len_p50_log", f"{p}.low_cf_p50"])
        return names
    if kind == "gen_bt":
        return ["h_share", "l_share", "off_share", "bp_run_mean",
                "bp_run_std", "bp_run_p50", "bt_run_p50", "bt_run_std",
                "bt_bp_corr", "a1_run_p50", "run_len_p50_log"]
    raise ValueError(f"未知模态特征层：{kind}")


def feature_spec(kind: str, n_units: int = 3) -> dict:
    """特征表示层约定（落盘/交付时写入 feature_spec 字段）。"""
    names = feature_names(kind, n_units)
    return {
        "kind": kind,
        "schema_ver": FEATURE_SPEC_VER,
        "dim": len(names),
        "names": names,
        "state_rule": {"RUN": ">100", "OFF": "<=1", "STANDBY": "otherwise"},
        "definition": "模态统计特征层 1.0：状态占比 + 运行域分位/波动 + 段长 p50(log1p)；"
                      "跨样本同序同量纲，供层3 k-NN / 判别器 / 坍缩检测共用",
    }


def extract(kind: str, X: np.ndarray) -> np.ndarray:
    """时序矩阵 → 特征向量（固定维 float64；缺列/非有限值填 0）。"""
    A = np.asarray(X, dtype=np.float64)
    if A.ndim != 2 or A.shape[0] == 0:
        return np.zeros(len(feature_names(kind)), dtype=np.float64)

    if kind == "scada":
        n_units = A.shape[1] // 2
        out: list[float] = []
        for i in range(n_units):
            cf = A[:, 2 * i]
            cg = A[:, 2 * i + 1] if 2 * i + 1 < A.shape[1] else np.zeros(len(cf))
            st = _states(cf)
            run = st == RUN
            cf_r, cg_r = cf[run], cg[run]
            low = cf[cf <= _RUN_THR]
            out.extend(_shares(st))
            out.extend([float(cf_r.mean()) if cf_r.size else 0.0,
                        float(cf_r.std()) if cf_r.size else 0.0,
                        _p50(cf_r), _p50(cg_r),
                        _run_len_p50(st), _p50(low)])
        v = np.asarray(out, dtype=np.float64)
        return np.where(np.isfinite(v), v, 0.0)

    if kind == "gen_bt":
        if A.shape[1] < 5:
            return np.zeros(len(feature_names(kind)), dtype=np.float64)
        a1, bp, bt = A[:, 0], A[:, 1], A[:, 3]
        st = _states(bp)
        run = st == RUN
        bp_r, bt_r, a1_r = bp[run], bt[run], a1[run]
        corr = 0.0
        if bp_r.size > 2 and bp_r.std() > 1e-12 and bt_r.std() > 1e-12:
            corr = float(np.corrcoef(bp_r, bt_r)[0, 1])
        v = np.asarray([
            *_shares(st),
            float(bp_r.mean()) if bp_r.size else 0.0,
            float(bp_r.std()) if bp_r.size else 0.0,
            _p50(bp_r), _p50(bt_r),
            float(bt_r.std()) if bt_r.size else 0.0,
            corr,
            _p50(a1_r),
            _run_len_p50(st),
        ], dtype=np.float64)
        return np.where(np.isfinite(v), v, 0.0)

    raise ValueError(f"未知模态特征层：{kind}")


def standardize_ref(ref: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """按参考集均值/标准差标准化（零方差维置 0，避免除零）。"""
    mu = ref.mean(axis=0)
    sd = ref.std(axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    return (ref - mu) / sd, (x - mu) / sd


def _pairwise(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return np.sqrt(np.maximum(
        np.sum(A * A, axis=1)[:, None] + np.sum(B * B, axis=1)[None, :]
        - 2.0 * (A @ B.T), 0.0))


def knn_metrics(ref_feats: np.ndarray, synth_feats: np.ndarray,
                k: int = 5) -> dict:
    """层3 NAEEM 式 k-NN Coverage / Density（类内版）。

    - R_j：参考样本 j 到其 k 个最近参考邻居的距离（排除自身）；
    - coverage：对每个合成样本，k 个最近参考邻居中落在其自身 2*R_j 半径内的
      比例（参考流形覆盖度，∈[0,1]）；
    - density：每个参考点其 R_j 半径内的合成样本数 / k（参考邻域密度，
      ≥1 表示合成密度不低于参考）。
    """
    R = np.asarray(ref_feats, dtype=np.float64)
    S = np.asarray(synth_feats, dtype=np.float64)
    if R.ndim == 1:
        R = R[:, None]
    if S.ndim == 1:
        S = S[:, None]
    if R.shape[0] < 2 or S.shape[0] < 1:
        return {"k": int(k), "coverage": 0.0, "density": 0.0, "n_ref": int(R.shape[0]),
                "n_synth": int(S.shape[0])}
    kk = max(1, min(int(k), R.shape[0] - 1))
    Rz, Sz = standardize_ref(R, S)
    d_rr = _pairwise(Rz, Rz)
    np.fill_diagonal(d_rr, np.inf)
    R_j = np.sort(d_rr, axis=1)[:, kk - 1]          # 每个参考点的 kNN 半径
    d_sr = _pairwise(Sz, Rz)                         # synth × ref

    idx = np.argpartition(d_sr, min(kk, R.shape[0] - 1), axis=1)[:, :kk]
    hit = 0.0
    for i in range(Sz.shape[0]):
        js = idx[i]
        hit += float(np.mean(d_sr[i, js] <= 2.0 * R_j[js]))
    coverage = hit / max(Sz.shape[0], 1)

    dens_sum = 0.0
    for j in range(Rz.shape[0]):
        dens_sum += float(np.sum(d_sr[:, j] <= R_j[j])) / float(kk)
    density = dens_sum / max(Rz.shape[0], 1)
    return {"k": int(kk), "coverage": float(coverage), "density": float(density),
            "n_ref": int(R.shape[0]), "n_synth": int(S.shape[0])}


def _std_internal(F: np.ndarray) -> np.ndarray:
    sd = F.std(axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    return (F - F.mean(axis=0)) / sd


def _sample_feats(F: np.ndarray, max_n: int, seed: int) -> np.ndarray:
    """超过 max_n 时无放回子采样（控 O(n²)）。"""
    if F.shape[0] > max_n:
        return F[np.random.default_rng(seed).choice(F.shape[0], max_n,
                                                  replace=False)]
    return F


def _median_pairwise(F: np.ndarray, max_n: int = 200, seed: int = 0) -> float:
    Fs = _sample_feats(F, max_n, seed)
    if Fs.shape[0] < 2:
        return 0.0
    d = _pairwise(Fs, Fs)
    iu = np.triu_indices(Fs.shape[0], k=1)
    return float(np.median(d[iu]))


def mean_pairwise_distance(feats: np.ndarray, max_n: int = 200,
                           seed: int = 0, standardize: bool = True) -> float:
    """平均成对欧氏距离（默认内部标准化；子采样 max_n 控 O(n²)）。

    `standardize=False` 用于已按参考集尺度预标准化的特征（如 collapse_metrics）。
    """
    F = np.asarray(feats, dtype=np.float64)
    if F.ndim == 1:
        F = F[:, None]
    if F.shape[0] < 2:
        return 0.0
    if standardize:
        F = _std_internal(F)
    F = _sample_feats(F, max_n, seed)
    d = _pairwise(F, F)
    iu = np.triu_indices(F.shape[0], k=1)
    return float(np.mean(d[iu]))


def effective_cluster_count(feats: np.ndarray, radius: float | None = None,
                            max_n: int = 200, seed: int = 0,
                            standardize: bool = True) -> int:
    """有效簇数（单链接聚类：距离 ≤ radius 归为一簇；默认 radius = 0.5×中位成对距离）。

    用于模式坍缩检测：合成批次的有效簇数显著低于真实批次 → 坍缩。
    `standardize=False` 用于已按参考集尺度预标准化的特征（如 collapse_metrics）。
    """
    F = np.asarray(feats, dtype=np.float64)
    if F.ndim == 1:
        F = F[:, None]
    if F.shape[0] <= 1:
        return int(F.shape[0])
    if standardize:
        F = _std_internal(F)
    F = _sample_feats(F, max_n, seed)
    d = _pairwise(F, F)
    iu = np.triu_indices(F.shape[0], k=1)
    med = float(np.median(d[iu])) if iu[0].size else 0.0
    rad = 0.5 * med if radius is None else float(radius)
    n = F.shape[0]
    parent = list(range(n))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i in range(n):
        for j in range(i + 1, n):
            if d[i, j] <= rad and find(i) != find(j):
                parent[find(i)] = find(j)
    return len({find(i) for i in range(n)})


def collapse_metrics(real_feats: np.ndarray, synth_feats: np.ndarray) -> dict:
    """模式坍缩原料：真实 vs 合成的平均成对距离 / 有效簇数对比。

    关键口径：合成集用**真实集**的均值/标准差标准化（`standardize_ref`），
    两边共享真实集的距离尺度；不能各自内部标准化——否则复制/坍缩的合成集
    因自身 std→0 被放大成高方差集，有效簇数虚高、坍缩漏检。簇半径也统一
    取真实集成对距离中位数的一半。
    """
    R = np.asarray(real_feats, dtype=np.float64)
    S = np.asarray(synth_feats, dtype=np.float64)
    if R.ndim == 1:
        R = R[:, None]
    if S.ndim == 1:
        S = S[:, None]
    if R.shape[0] < 2 or S.shape[0] < 2:
        return {"real_mean_pairwise": 0.0, "synth_mean_pairwise": 0.0,
                "mean_pairwise_ratio": None, "real_effective_clusters": int(R.shape[0]),
                "synth_effective_clusters": int(S.shape[0]), "cluster_ratio": None,
                "collapsed": False}
    Rz, Sz = standardize_ref(R, S)
    r_mpd = mean_pairwise_distance(Rz, standardize=False)
    s_mpd = mean_pairwise_distance(Sz, standardize=False)
    rad = 0.5 * _median_pairwise(Rz)
    r_cl = effective_cluster_count(Rz, radius=rad, standardize=False)
    s_cl = effective_cluster_count(Sz, radius=rad, standardize=False)
    ratio = (s_mpd / r_mpd) if r_mpd > 1e-12 else None
    cluster_ratio = (s_cl / r_cl) if r_cl > 0 else None
    collapsed = bool(
        (ratio is not None and ratio < 0.5)
        or (cluster_ratio is not None and cluster_ratio < 0.5))
    return {
        "real_mean_pairwise": r_mpd,
        "synth_mean_pairwise": s_mpd,
        "mean_pairwise_ratio": ratio,
        "real_effective_clusters": int(r_cl),
        "synth_effective_clusters": int(s_cl),
        "cluster_ratio": cluster_ratio,
        "collapsed": collapsed,
    }
