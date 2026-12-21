"""modal_eval — 维度③ 判别不可分性评估器（P2）+ quality 回填口径。

按 `docs/design/合成工具能力补齐.md` §9.4 第1/4条：

- 特征 = `modal_features.extract` 的模态统计特征向量（与层3 k-NN 同空间）；
- 判别器 = L2 正则逻辑回归（纯 numpy + scipy.optimize，不依赖 sklearn）；
- 协议 = 真实/合成等量采样（min(n_s, n_r)，等量防类别不平衡刷准确率）
  + 按**行内容分组**的 k-fold（同内容行必须同折，防同一样本跨训练/测试泄漏）
    × 多种子 → 测试准确率均值 = `ai_detect_rate`；
  `s_disc = min(1, 2(1 - rate))`（rate=0.5 时 = 1 完全不可分，rate=1 时 = 0）；
- 阴阳对照护栏：阴性 = 真实**随机**对半自判（≈0.5）；阳性 = 真实 vs 偏移真实
  （每维 +0.5σ，线性判别器应 ≫0.5）；对照不过 → 判别结论不可信（valid=False）；
- 回填口径：`ai_detect_rate` / `training_usability` 由评估侧调用
  `backfill_quality` 写入 run.json 副本（生成侧不自报，沿用 §9.3 职责划分）。
  `training_usability = {items, aggregate(等权均值), worst(最差项), backfilled_by}`。
"""
from __future__ import annotations

import copy

import numpy as np
from scipy.optimize import minimize

_SIG_CLIP = 30.0


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -_SIG_CLIP, _SIG_CLIP)))


def fit_logistic(X: np.ndarray, y: np.ndarray, l2: float = 1.0) -> np.ndarray:
    """L2 正则逻辑回归（带截距项；返回 [w..., b]）。"""
    n, d = X.shape
    A = np.c_[X, np.ones(n)]

    def loss_grad(theta: np.ndarray):
        z = A @ theta
        p = _sigmoid(z)
        # 数值稳定 log-loss
        ll = np.logaddexp(0.0, z) - y * z
        loss = float(np.mean(ll) + 0.5 * l2 * np.dot(theta[:-1], theta[:-1]) / max(n, 1))
        err = (p - y) / max(n, 1)
        grad = A.T @ err
        grad[:-1] += l2 * theta[:-1] / max(n, 1)
        return loss, grad

    res = minimize(loss_grad, np.zeros(d + 1), jac=True, method="L-BFGS-B",
                   options={"maxiter": 300})
    return np.asarray(res.x, dtype=np.float64)


def predict_proba(theta: np.ndarray, X: np.ndarray) -> np.ndarray:
    A = np.c_[X, np.ones(X.shape[0])]
    return _sigmoid(A @ theta)


def _stratified_folds(y: np.ndarray, folds: int, rng: np.random.Generator) -> list[np.ndarray]:
    """按类别分层分折（返回每折测试索引）。"""
    folds = max(2, int(folds))
    test_idx: list[list[int]] = [[] for _ in range(folds)]
    for cls in (0, 1):
        idx = np.flatnonzero(y == cls)
        rng.shuffle(idx)
        for k, i in enumerate(idx):
            test_idx[k % folds].append(int(i))
    return [np.asarray(t, dtype=int) for t in test_idx]


def _row_keys(X: np.ndarray) -> np.ndarray:
    """每行内容 → 分组键（同内容行同组，防同一行跨训练/测试泄漏）。"""
    return np.asarray([r.tobytes() for r in np.ascontiguousarray(X)])


def _group_folds(y: np.ndarray, groups: np.ndarray, folds: int,
                 rng: np.random.Generator) -> list[np.ndarray]:
    """按行内容分组的贪心分层分折（同组样本同折；两类尽量均衡）。"""
    folds = max(2, int(folds))
    uniq, inv = np.unique(groups, return_inverse=True)
    n1 = np.bincount(inv, weights=y, minlength=len(uniq))
    n0 = np.bincount(inv, weights=1.0 - y, minlength=len(uniq))
    test_idx: list[list[int]] = [[] for _ in range(folds)]
    load0 = np.zeros(folds)
    load1 = np.zeros(folds)
    for g in rng.permutation(len(uniq)):
        cand = [(load0[k] + load1[k] + n0[g] + n1[g],
                 abs((load0[k] + n0[g]) - (load1[k] + n1[g])), k)
                for k in range(folds)]
        k = min(cand)[2]
        load0[k] += n0[g]
        load1[k] += n1[g]
        test_idx[k].extend(int(i) for i in np.flatnonzero(inv == g))
    return [np.asarray(sorted(t), dtype=int) for t in test_idx]


def _equalize(real: np.ndarray, synth: np.ndarray,
              rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    n = min(real.shape[0], synth.shape[0])
    r = real[rng.choice(real.shape[0], n, replace=False)]
    s = synth[rng.choice(synth.shape[0], n, replace=False)]
    return r, s


def discriminate(real: np.ndarray, synth: np.ndarray,
                 seeds: tuple[int, ...] = (0, 1, 2), folds: int = 5,
                 l2: float = 1.0) -> dict:
    """判别不可分性：真实 vs 合成 等量采样 × k-fold × 多种子。"""
    R = np.asarray(real, dtype=np.float64)
    S = np.asarray(synth, dtype=np.float64)
    if R.ndim == 1:
        R = R[:, None]
    if S.ndim == 1:
        S = S[:, None]
    if R.shape[0] < 4 or S.shape[0] < 4:
        return {"ai_detect_rate": None, "s_disc": None, "accuracy": None,
                "n": int(min(R.shape[0], S.shape[0])), "seeds": list(seeds),
                "folds": folds, "n_folds": 0}
    accs: list[float] = []
    for sd in seeds:
        rng = np.random.default_rng(sd)
        r, s = _equalize(R, S, rng)
        X = np.vstack([r, s])
        y = np.concatenate([np.zeros(len(r)), np.ones(len(s))])
        groups = _row_keys(X)
        for test in _group_folds(y, groups, folds, rng):
            train = np.setdiff1d(np.arange(len(y)), test)
            mu = X[train].mean(axis=0)
            std = X[train].std(axis=0)
            std = np.where(std > 1e-12, std, 1.0)
            Xtr = (X[train] - mu) / std
            Xte = (X[test] - mu) / std
            theta = fit_logistic(Xtr, y[train], l2=l2)
            pred = (predict_proba(theta, Xte) >= 0.5).astype(float)
            accs.append(float(np.mean(pred == y[test])))
    rate = float(np.mean(accs)) if accs else None
    s_disc = float(min(1.0, max(0.0, 2.0 * (1.0 - rate)))) if rate is not None else None
    return {"ai_detect_rate": rate, "accuracy": rate, "s_disc": s_disc,
            "n": int(min(R.shape[0], S.shape[0])), "seeds": list(seeds),
            "folds": folds, "n_folds": len(accs)}


def negative_control(real: np.ndarray, seeds: tuple[int, ...] = (0, 1, 2),
                     folds: int = 5, split_seed: int = 11) -> dict:
    """阴性对照：真实**随机**对半自判（两半互斥且同分布，期望 ≈0.5）。

    不用时间前后分半：时序数据前后段存在真实工况漂移时会被判成"可区分"，
    那不是判别器本身的假阳性。
    """
    R = np.asarray(real, dtype=np.float64)
    if R.ndim == 1:
        R = R[:, None]
    half = R.shape[0] // 2
    if half < 4:
        return {"ai_detect_rate": None, "ok": False}
    perm = np.random.default_rng(split_seed).permutation(R.shape[0])
    res = discriminate(R[perm[:half]], R[perm[half:2 * half]],
                       seeds=seeds, folds=folds)
    rate = res.get("ai_detect_rate")
    ok = bool(rate is not None and 0.35 <= rate <= 0.65)
    return {"ai_detect_rate": rate, "ok": ok}


def positive_control(real: np.ndarray, noise_scale: float = 0.5,
                     seed: int = 7, seeds: tuple[int, ...] = (0, 1, 2),
                     folds: int = 5) -> dict:
    """阳性对照：真实 vs 每维平移 +noise_scale·σ 的偏移真实（期望判别率 ≫0.5）。

    不用对称高斯加噪：均值不变、只改方差时线性逻辑回归几乎不可分
    （实测 0.58，阴性一样过不了）；均值平移才有可检验的判别信号。
    """
    R = np.asarray(real, dtype=np.float64)
    if R.ndim == 1:
        R = R[:, None]
    rng = np.random.default_rng(seed)
    sd = R.std(axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    noisy = R + noise_scale * sd + 0.05 * rng.normal(size=R.shape) * sd
    res = discriminate(R, noisy, seeds=seeds, folds=folds)
    rate = res.get("ai_detect_rate")
    ok = bool(rate is not None and rate >= 0.65)
    return {"ai_detect_rate": rate, "ok": ok}


def evaluate(real: np.ndarray, synth: np.ndarray,
             seeds: tuple[int, ...] = (0, 1, 2), folds: int = 5,
             l2: float = 1.0, run_controls: bool = True) -> dict:
    """判别不可分性完整评估（含阴阳对照护栏）。"""
    res = discriminate(real, synth, seeds=seeds, folds=folds, l2=l2)
    controls = {}
    valid = True
    if run_controls:
        R = np.asarray(real, dtype=np.float64)
        controls = {"negative": negative_control(R, seeds=seeds, folds=folds),
                    "positive": positive_control(R, seeds=seeds, folds=folds)}
        valid = bool(controls["negative"]["ok"] and controls["positive"]["ok"])
    res["controls"] = controls
    res["valid"] = valid
    return res


def backfill_quality(run_json: dict, detect: dict, *,
                     alignment_score: float | None = None,
                     coverage: float | None = None) -> dict:
    """评估侧回填 run.json 副本：ai_detect_rate + training_usability。

    - ai_detect_rate 取判别器读数（detect["ai_detect_rate"]）；
    - training_usability 三项代理归一化等权：
      discriminability = detect["s_disc"]；
      alignment = alignment_score 或 run.json 的 dist_alignment.score.aggregate；
      coverage = coverage 或 dist_alignment.envelope_coverage 均值；
      aggregate = 可用项均值，worst = 最差项；
    - 返回副本，不改原对象；生成侧不自报（backfilled_by = "evaluator"）。
    """
    out = copy.deepcopy(run_json)
    q = out.setdefault("quality", {})
    q["ai_detect_rate"] = detect.get("ai_detect_rate")
    da = q.get("dist_alignment") or {}
    items: dict[str, float] = {}
    if detect.get("s_disc") is not None:
        items["discriminability"] = float(detect["s_disc"])
    al = alignment_score
    if al is None:
        al = ((da.get("score") or {}).get("aggregate")
              if isinstance(da.get("score"), dict) else None)
    if al is not None:
        items["alignment"] = float(al)
    cov = coverage
    if cov is None:
        ec = da.get("envelope_coverage")
        vals: list[float] = []
        if isinstance(ec, dict):
            for v in ec.values():
                if isinstance(v, dict):
                    vals.extend(float(x) for x in v.values()
                                if isinstance(x, (int, float)))
                elif isinstance(v, (int, float)):
                    vals.append(float(v))
        if vals:
            cov = float(np.mean(vals))
    if cov is not None:
        items["coverage"] = float(cov)
    if items:
        q["training_usability"] = {
            "items": items,
            "aggregate": float(np.mean(list(items.values()))),
            "worst": float(min(items.values())),
            "backfilled_by": "evaluator",
        }
    return out
