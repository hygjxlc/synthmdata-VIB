"""scada_sim 测试共享 fixture：mini 参考 Parquet（相位切分 + 三态轮换）+ 原始 CSV。

mini 参考的设计意图（覆盖 calibrate 全路径的最小证据）：
- 相位 A 120 行低值（不触发 >1000 的相位切分）；相位 B 2700 行五段轮换：
  11# 跑 → 12# 跑 → 13# 跑 → 无运行(L/L/-) → 全停(-/-/-)，联合模式恰为主 5 组合；
- 11# 运行段 1200 行 ≥ diff 口径下限 1000，可验证 HF 残差路径；
- 导叶按精确线性 CG = a·CF + b 构造，polyfit 可无损还原；
- 原始 CSV 复刻真实格式：GBK / CRLF / 6 位小数 / "m/d/yyyy H:M:S" 全字段无补零。
"""
import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

PHASE_A = 120                # 相位 A 行数
SEG_LENS = (1200, 500, 500, 300, 200)   # 相位 B 五段（行数）
UNITS = ("11", "12", "13")

# 跑段规格：unit → (基线, 噪声 σ, 导叶斜率, 截距)
RUN_SPEC = {"11": (14600.0, 30.0, 0.004, 20.0),
            "12": (12800.0, 60.0, 0.006, -10.0),
            "13": (14700.0, 20.0, -0.002, 120.0)}
# 各段中每台的状态：RUN / SB / OFF。主 5 组合映射：段1 H/L/-→R11、段2 L/H/-→R12、
# 段3 L/L/H→R13、段4 L/L/-→NONE、段5 -/-/-→STOP
_PLAN = {"11": ("RUN", "SB", "SB", "SB", "OFF"),
         "12": ("SB", "RUN", "SB", "SB", "OFF"),
         "13": ("OFF", "OFF", "RUN", "OFF", "OFF")}
SB_READ = {"11": (20.0, 2.0), "12": (12.0, 2.0), "13": (4.5, 0.3)}    # 备用读数 (µ, σ)
OFF_READ = {"11": (0.4, 0.05), "12": (0.3, 0.05), "13": (0.1, 0.02)}  # 停机读数

_CSV_HEADER = (
    "$Timestamp,$SegmentID,60HTG11CF001-1.UNIT6@W6,60HTG11CG001.UNIT6@W6,"
    "60HTG12CF001.UNIT6@W6,60HTG12CG001.UNIT6@W6,"
    "60HTG13CF001.UNIT6@W6,60HTG13CG001.UNIT6@W6")


def _mini_table(seed: int = 7) -> pa.Table:
    """构造 mini 参考 8 列（$Timestamp/$SegmentID + 3×CF/CG）。"""
    rng = np.random.RandomState(seed)
    n = PHASE_A + sum(SEG_LENS)
    cf = {u: np.zeros(n) for u in UNITS}
    cg = {u: np.zeros(n) for u in UNITS}
    for u in UNITS:                       # 相位 A：低值
        cf[u][:PHASE_A] = OFF_READ[u][0]
        cg[u][:PHASE_A] = -0.4
    start = PHASE_A
    for seg_i, L in enumerate(SEG_LENS):
        for u in UNITS:
            kind = _PLAN[u][seg_i]
            s = slice(start, start + L)
            if kind == "RUN":
                mu, sig, a, b = RUN_SPEC[u]
                x = mu + rng.normal(0.0, sig, L)
                cf[u][s] = x
                cg[u][s] = a * x + b      # 精确线性 → polyfit 可还原
            elif kind == "SB":
                mu, sig = SB_READ[u]
                cf[u][s] = mu + rng.normal(0.0, sig, L)
                cg[u][s] = -0.42
            else:
                mu, sig = OFF_READ[u]
                cf[u][s] = np.clip(mu + rng.normal(0.0, sig, L), 0.0, 0.9)
                cg[u][s] = -0.45
        start += L

    ts = (np.datetime64("2024-01-01T00:00")
          + np.arange(n) * np.timedelta64(1, "m")).astype("datetime64[s]")
    names = ["$Timestamp", "$SegmentID"]
    cols = [pa.array(ts), pa.array(np.zeros(n, dtype=np.int64))]
    for u in UNITS:
        names += [f"60HTG{u}CF001.UNIT6@W6", f"60HTG{u}CG001.UNIT6@W6"]
        cols += [pa.array(cf[u]), pa.array(cg[u])]
    return pa.Table.from_arrays(cols, names=names)


@pytest.fixture
def mini_parquet(tmp_path) -> Path:
    """mini 参考 Parquet（相位 A + 三段轮换相位 B）。"""
    p = tmp_path / "ref.parquet"
    pq.write_table(_mini_table(), p)
    return p


@pytest.fixture
def calib(mini_parquet, mini_raw_csv):
    """mini 参考标定（test_calibrate/test_signals/test_faults 共用）。"""
    from scada_sim.calibrate import calibrate
    return calibrate(mini_parquet, raw_csv=mini_raw_csv)


@pytest.fixture
def mini_raw_csv(tmp_path) -> Path:
    """GBK / CRLF / 6 位小数 / 时间无补零的原始 CSV 样本（300 行）。"""
    lines = [_CSV_HEADER]
    t0 = dt.datetime(2025, 5, 29, 23, 50, 0)
    vals = (5.392597, -0.418093, 23.580374, -0.143434, 0.000000, -0.443265)
    for i in range(300):
        t = t0 + dt.timedelta(minutes=i)
        lines.append(f"{t.month}/{t.day}/{t.year} {t.hour}:{t.minute}:{t.second},0,"
                     + ",".join(f"{v:.6f}" for v in vals))
    p = tmp_path / "raw.csv"
    p.write_bytes(("\r\n".join(lines) + "\r\n").encode("gbk"))
    return p
