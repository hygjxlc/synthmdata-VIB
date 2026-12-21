"""gen_bt_sim.ingest — 华能 GEN-BT 日 CSV → 合并 Parquet（标定源）+ 标定量画像。

输入（只读）：`data/hn_cases/<caseNo>/*.csv`（91 个日文件，UTF-8 BOM，54 列）
输出：
- `<out>.parquet`：列 = fanId / timestamp / A1 / BP / BS / BT / BU（有值列，去空列）；
- `<profile>.json`：标定量画像（运行均值/段长分位/BT~BP 斜率与残差/漂移带宽/三态占比）。

清洗口径（依据 data/hn_cases/_PROFILE.md 第四节）：
- 单行 273.06 污染（004 的 2025-03-06 18:25 七温度列 + 2025-02-04 10:26 EK）
  按「任一温度列 == 273.06」整行剔除（共 1 行，占比可忽略）；
- 005 前 12 天 A1 口径漂移不修值，只在画像中留标记（生成层不消费 A1 绝对值，
  只消费其与 BP 的相关形态）。

用法：
    python -m gen_bt_sim.ingest --case data/hn_cases/ZD-WP-RM-FL-GEN-BT-004 \
        --out sample_real_out/wind_gen_bt_004.parquet --profile sample_real_out/wind_gen_bt_004.profile.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

_REPO_ROOT = Path(__file__).resolve().parents[2]   # AIReady 根
_SYNTH_ROOT = Path(__file__).resolve().parents[1]  # synthmdata 根

# 通道映射可配置：必需列只有 fanId/timestamp/BP；温度列与其余过程参数可选（有则落盘）。
# 华能不同案例点表不同（VS-001/CB-002 无 BS/BT/BU），不能用写死列集拒收整案例。
REQUIRED_COLUMNS = ["fanId", "timestamp", "BP"]
CORE_COLUMNS = ["fanId", "timestamp", "A1", "BP", "BS", "BT", "BU"]
OPTIONAL_COLUMNS = ["H3", "CN", "D9", "A3", "A4", "A5",
                    "BQ", "BR", "BV", "BW", "BX", "EK", "CL", "CM",
                    "CU", "DP", "F3", "F9", "CW"]
KEEP_COLUMNS = CORE_COLUMNS           # 向后兼容别名（核心 GEN-BT 列）
TEMP_COLUMNS = ("BQ", "BR", "BS", "BT", "BU", "CN", "D9")
SENTINEL_K = 273.06          # 0 ℃ 的开尔文值（单位换算残留）
RUN_THR = 100.0
OFF_THR = 1.0
MAIN_SEG_MIN = 120           # 主运行段最短时长（分钟）


# ---------------------------------------------------------------- 读取

def read_day(path: Path) -> tuple[list[str], np.ndarray]:
    """UTF-8-sig 解码日文件 → (header, (n, 54) 数值矩阵；空单元格 = NaN)。"""
    text = path.read_text(encoding="utf-8-sig")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return [], np.zeros((0, 0), dtype=np.float64)
    header = lines[0].split(",")
    width = len(header)
    rows = []
    for ln in lines[1:]:
        cells = ln.split(",")
        if len(cells) < width:
            cells = cells + [""] * (width - len(cells))
        vals = []
        for c in cells[:width]:
            c = c.strip()
            try:
                vals.append(float(c) if c else np.nan)
            except ValueError:
                vals.append(np.nan)      # 时间列（timestamp）→ NaN，后续单独取字符串
        rows.append(vals)
    return header, np.asarray(rows, dtype=np.float64)


def load_case(case_dir: str | Path) -> tuple[list[str], np.ndarray, list[str]]:
    """整目录日文件 → 纵向合并矩阵 + 时间戳字符串序列。"""
    d = Path(case_dir)
    files = sorted(d.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"目录下无 CSV：{d}")
    header: list[str] | None = None
    mats: list[np.ndarray] = []
    stamps: list[str] = []
    for f in files:
        h, X = read_day(f)
        if header is None:
            header = h
        elif h != header:
            raise ValueError(f"表头不一致：{f.name}")
        mats.append(X)
        # 时间列 = 表头 index 1
        raw = f.read_text(encoding="utf-8-sig").splitlines()[1:]
        stamps.extend(ln.split(",")[1].strip() for ln in raw if ln.strip())
    return header, np.vstack(mats), stamps


# ---------------------------------------------------------------- 清洗 + 落盘

def bad_row_mask(header: list[str], X: np.ndarray) -> np.ndarray:
    """任一温度列 == 273.06 → 该行判污染（整行剔除）。"""
    idx = {nm: i for i, nm in enumerate(header)}
    bad = np.zeros(X.shape[0], dtype=bool)
    for c in TEMP_COLUMNS:
        if c in idx:
            bad |= np.isclose(X[:, idx[c]], SENTINEL_K, atol=1e-6)
    return bad


def keep_columns(header: list[str]) -> list[str]:
    """按点表实际存在列生成落盘列集（核心列在前，可选过程参数在后）。"""
    have = set(header)
    ordered = CORE_COLUMNS[2:] + [c for c in OPTIONAL_COLUMNS if c not in CORE_COLUMNS]
    return ["fanId", "timestamp"] + [c for c in ordered if c in have]


def to_parquet(header: list[str], X: np.ndarray, stamps: list[str],
               out_path: str | Path,
               columns: list[str] | None = None) -> Path:
    """按可用列 → Parquet（fanId uint32 / timestamp ms / 其余 float32）。"""
    from datetime import datetime, timezone

    idx = {nm: i for i, nm in enumerate(header)}
    keep = keep_columns(header) if columns is None else list(columns)
    missing = [c for c in REQUIRED_COLUMNS if c not in idx or c not in keep]
    if missing:
        raise ValueError(f"源 CSV 缺必需列：{missing}")
    cols = {}
    cols["fanId"] = pa.array(X[:, idx["fanId"]].astype(np.int64), type=pa.uint32())
    ms = []
    for s in stamps:
        dt = datetime.strptime(s, "%Y/%m/%d %H:%M:%S").replace(tzinfo=timezone.utc)
        ms.append(int(dt.timestamp() * 1000))
    cols["timestamp"] = pa.array(ms, type=pa.timestamp("ms"))
    for c in keep:
        if c in ("fanId", "timestamp"):
            continue
        cols[c] = pa.array(X[:, idx[c]].astype(np.float32), type=pa.float32())
    table = pa.table(cols)
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, str(p))
    return p


# ---------------------------------------------------------------- 画像

def _q(a: np.ndarray, k: float) -> float | None:
    a = a[~np.isnan(a)]
    return float(np.quantile(a, k)) if a.size else None


def _runs(mask: np.ndarray) -> list[int]:
    """布尔链 → 连续 True 段长。"""
    out: list[int] = []
    cur = 0
    for v in mask:
        if v:
            cur += 1
        elif cur:
            out.append(cur)
            cur = 0
    if cur:
        out.append(cur)
    return out


def profile(header: list[str], X: np.ndarray, stamps: list[str]) -> dict:
    """标定量画像（生成层阈值与规则 YAML 的唯一取值依据）。"""
    idx = {nm: i for i, nm in enumerate(header)}
    keep = ~bad_row_mask(header, X)
    n_all = int(X.shape[0])
    bp = X[:, idx["BP"]]
    bt = X[:, idx["BT"]] if "BT" in idx else np.full(n_all, np.nan)
    valid = keep & ~np.isnan(bp)
    run = valid & (bp > RUN_THR)
    off = valid & (bp <= OFF_THR)
    sb = valid & (bp > OFF_THR) & (bp <= RUN_THR)

    runs = _runs(run)
    runs_long = [L for L in runs if L >= MAIN_SEG_MIN]

    # BT ~ BP 运行域线性（负荷相关分量）
    ok = run & ~np.isnan(bt)
    if ok.sum() > 10:
        slope, intercept = np.polyfit(bp[ok], bt[ok], 1)
        resid = bt[ok] - np.polyval([slope, intercept], bp[ok])
        resid_std = float(np.std(resid))
    else:
        slope = intercept = resid_std = 0.0

    # BT 逐分钟差分（HF 噪声）+ 逐小时均值带宽（低频负荷漂移）
    run_bt = bt[run & ~np.isnan(bt)]
    diff_std = float(np.std(np.diff(run_bt))) if run_bt.size > 2 else 0.0
    hourly_band = 0.0
    nb = run_bt.size // 60
    if nb >= 2:
        h = run_bt[:nb * 60].reshape(-1, 60).mean(axis=1)
        hourly_band = float(np.std(h) / max(abs(np.mean(h)), 1e-9))

    # 三态转移计数（单链，3×3 自指清零）
    state = np.ones(n_all, dtype=np.int8)       # 默认 STANDBY
    state[bp > RUN_THR] = 0                     # RUN
    state[bp <= OFF_THR] = 2                    # OFF
    state[~keep] = 1
    trans = np.zeros((3, 3), dtype=int)
    for a, b in zip(state[:-1], state[1:]):
        trans[a, b] += 1
    np.fill_diagonal(trans, 0)
    shares = np.bincount(state, minlength=3).astype(float) / max(n_all, 1)

    return {
        "rows": n_all,
        "valid_rows": int(keep.sum()),
        "dropped_rows": int((~keep).sum()),
        "columns_present": keep_columns(header),
        "prm_temp_domain": bool("BT" in idx and np.isfinite(bt).mean() > 0.9),
        "fanId": int(X[0, idx["fanId"]]) if n_all else None,
        "span": [stamps[0], stamps[-1]] if stamps else [],
        "state_shares": {"H": float(shares[0]), "L": float(shares[1]), "-": float(shares[2])},
        "state_trans": trans.tolist(),
        "power": {
            "p01": _q(bp, 0.01), "p50": _q(bp, 0.50), "p99": _q(bp, 0.99),
            "max": _q(bp, 1.0),
            "run_mu": float(bp[run].mean()) if run.any() else None,
            "run_sigma": float(bp[run].std()) if run.any() else None,
            "off_p50": _q(bp[off], 0.5),
            "standby_p50": _q(bp[sb], 0.5),
        },
        "run_segments": {
            "count": len(runs),
            "count_long": len(runs_long),
            "p10": float(np.quantile(runs_long, 0.10)) if runs_long else None,
            "p50": float(np.quantile(runs_long, 0.50)) if runs_long else None,
            "p90": float(np.quantile(runs_long, 0.90)) if runs_long else None,
            "max": max(runs) if runs else None,
        },
        "bearing_temp": {
            "p01": _q(bt, 0.01), "p50": _q(bt, 0.50), "p99": _q(bt, 0.99),
            "min": _q(bt, 0.0), "max": _q(bt, 1.0),
            "run_p50": _q(bt[run], 0.5), "run_p99": _q(bt[run], 0.99),
            "off_p50": _q(bt[off], 0.5), "standby_p50": _q(bt[sb], 0.5),
            "slope_vs_power": float(slope),
            "intercept": float(intercept),
            "resid_std": resid_std,
            "diff_std": diff_std,
            "hourly_band": hourly_band,
        },
        "companions": {
            c: {"p50": _q(X[:, idx[c]], 0.5),
                "run_p50": _q(X[:, idx[c]][run], 0.5),
                "off_p50": _q(X[:, idx[c]][off], 0.5)}
            for c in ("A1", "BS", "BU") if c in idx
        },
    }


# ---------------------------------------------------------------- 入口

def resume_runs(profile_doc: dict, header: list[str], X: np.ndarray) -> list[int]:
    """画像 → 主运行段长经验样本（生成层段长采样池）。"""
    idx = {nm: i for i, nm in enumerate(header)}
    bp = X[:, idx["BP"]]
    return [L for L in _runs(bp > RUN_THR) if L >= MAIN_SEG_MIN]


def ingest(case_dir: str | Path, out_path: str | Path,
           profile_path: str | Path | None = None) -> dict:
    """CSV 目录 → Parquet（+ 画像 JSON）。返回画像 dict。"""
    header, X, stamps = load_case(case_dir)
    keep = ~bad_row_mask(header, X)
    Xc = X[keep]
    stamps_c = [s for s, k in zip(stamps, keep) if k]
    to_parquet(header, Xc, stamps_c, out_path)
    doc = profile(header, Xc, stamps_c)
    if profile_path:
        p = Path(profile_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return doc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="gen_bt_sim.ingest")
    ap.add_argument("--case", required=True, help="case 目录（含日 CSV）")
    ap.add_argument("--out", required=True, help="输出 Parquet 路径")
    ap.add_argument("--profile", default=None, help="输出画像 JSON 路径")
    args = ap.parse_args(argv)
    doc = ingest(args.case, args.out, args.profile)
    print(json.dumps(doc, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
