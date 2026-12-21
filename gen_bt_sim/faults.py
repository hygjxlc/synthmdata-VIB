"""gen_bt_sim.faults — 故障注入（机理型轴承温升 / 传感器四子型）与预期检出。

故障语义（expected_findings 与 noisecheck 检查器一一镜像，判据 5 检出语义锁定）：
- `bearing_drift`：轴承温升漂移，按 ℃/天 线性抬升 BT/BS/BU（三路同抬，保持
  伴随关系与规则合法性），预期 `SCADA_CSV_DRIFT`；
- `sensor.drift`：传感器零点漂移（同线性斜坡口径），预期 `SCADA_CSV_DRIFT`；
- `sensor.freeze`：窗口内运行域读数冻结（值锁定到窗口内首个运行帧），
  预期 `SCADA_CSV_FREEZE`（阈值 60 分钟）；
- `sensor.step`：阶跃偏置（阶跃经残差趋势口径通常落为漂移），预期
  `SCADA_CSV_DRIFT`（任务侧暂不推荐使用，留接口）；
- `sensor.spike`：野值点（数量 > 0.0005×运行帧 → 命中野值比阈值），
  预期 `SCADA_CSV_SPIKE`。

温度类故障一律作用于 BT/BS/BU **三列同幅**：伴随偏移（BS−BT、BU−BT）与
温升规则（`COUPL_WT_RUN_TEMP_HIGHER` 等）保持成立 → 预期检出只含 SCADA_ 项，
不叠加规则违规。注入后按模板量程剪切。

漂移类只爬升**不复位**：窗口内线性抬升、窗口后保持累计偏移（轴承磨损/传感器
零点偏置不会自愈）。若窗口末帧回零，后验残差趋势抓住的是 −30 ℃ 的“愈合”
边沿（实测报成 −8.15 ℃/天），与注入方向相反的假信号。
"""
from __future__ import annotations

import numpy as np

from .state_machine import RUN

# 幅度档位（℃/天）：trace ≈ 真实轴承磨损量级（+0.016~+0.05 ℃/天，低于 noisecheck
# 1.2 ℃/天检出阈，只作机理展示）；weak = 检出阈下沿（可检出最小档）；mild 以上为注入档。
BEARING_DRIFT_PER_DAY = {"trace": 0.05, "weak": 1.5, "mild": 3.0,
                         "moderate": 6.0, "severe": 12.0}
SENSOR_DRIFT_PER_DAY = {"trace": 0.05, "weak": 1.0, "mild": 2.0,
                        "moderate": 4.0, "severe": 8.0}
STEP_OFFSET = {"trace": 1.0, "weak": 2.0, "mild": 4.0,
               "moderate": 8.0, "severe": 16.0}
SPIKE_OFFSET = {"trace": 1.0, "weak": 2.0, "mild": 4.0,
                "moderate": 8.0, "severe": 16.0}
SPIKE_MIN_POINTS = 30          # 野值点数下限（> 0.0005 × 运行帧，确保检出）
FREEZE_MIN_HOLD = 60.0         # noisecheck 冻结检出阈（分钟）


def _temp_cols(template) -> list[int]:
    """BT + 伴随温度列（BS/BU）的下标。"""
    cols = [template.channel_index("01", "bearing_temp")]
    for key in ("bt2", "bt3"):
        if key in template.companion:
            cols.append(template.companion_index(key))
    return cols


def _window(task, n: int) -> tuple[int, int]:
    """故障窗口 → 帧区间 [s0, s1)（分钟采样口径按 operating.sample_interval_s 折算）。"""
    w = task.fault.window
    per_day = 86400.0 / float(task.operating.sample_interval_s)
    s0 = int(round(float(w.start_day) * per_day))
    s1 = min(n, s0 + int(round(float(w.duration_days) * per_day)))
    return max(0, min(s0, n)), max(0, s1)


def _ramp_days(s0: int, s1: int, n: int) -> np.ndarray:
    """自窗口起点起算的天数序列：窗口内线性爬升，窗口后停在窗口时长。"""
    d = np.arange(n, dtype=np.float64) - float(s0)
    return np.clip(d, 0.0, float(max(s1 - s0, 0))) / 1440.0


def _clip_temps(X: np.ndarray, cols: list[int], template) -> None:
    lo, hi = template.ranges["bearing_temp"]
    for c in cols:
        X[:, c] = np.clip(X[:, c], lo, hi)


def inject(task, cal, template, X: np.ndarray, states: np.ndarray,
           rng) -> tuple[np.ndarray, dict]:
    """故障注入 → (X2, meta)。meta 供合成侧硬门消费（生效帧数/注入幅度）。"""
    X2 = X.copy()
    n = len(states)
    f = task.fault
    if f.type == "none":
        return X2, {"fault": "none", "window": (0, 0), "n_run_frames": 0,
                    "detail": {}}
    s0, s1 = _window(task, n)
    win = states[s0:s1]
    n_run = int(np.sum(win == RUN))
    meta: dict = {"fault": f.type, "window": (s0, s1), "n_run_frames": n_run,
                  "detail": {}}

    if f.type == "bearing_drift":
        rate = BEARING_DRIFT_PER_DAY[f.severity]
        cols = _temp_cols(template)
        ramp = rate * _ramp_days(s0, s1, n)
        X2[:, cols] += ramp[:, None]
        _clip_temps(X2, cols, template)
        meta["detail"] = {"rate_per_day": rate, "gain": rate * (s1 - s0) / 1440.0}
    elif f.type == "sensor":
        if f.signal == "power":
            cols = [template.channel_index(f.target_unit, "power")]
        else:
            cols = _temp_cols(template)
        if f.sensor_subtype == "drift":
            ramp = SENSOR_DRIFT_PER_DAY[f.severity] * _ramp_days(s0, s1, n)
            X2[:, cols] += ramp[:, None]
            meta["detail"] = {"rate_per_day": SENSOR_DRIFT_PER_DAY[f.severity]}
        elif f.sensor_subtype == "freeze":
            idx = np.flatnonzero(win == RUN)
            if idx.size:
                hold = float(X2[s0 + int(idx[0]), cols[0]])
                rows = s0 + idx
                for c in cols:
                    X2[rows, c] = hold
                meta["detail"] = {"hold_minutes": float(idx.size)}
        elif f.sensor_subtype == "step":
            off = STEP_OFFSET[f.severity]
            X2[s0:, cols] += off
            meta["detail"] = {"offset": off}
        elif f.sensor_subtype == "spike":
            run_all = np.flatnonzero(states == RUN)
            k = max(SPIKE_MIN_POINTS, int(0.0007 * run_all.size))
            cand = run_all[(run_all >= s0) & (run_all < s1)]
            if cand.size == 0:
                cand = run_all
            pick = rng.choice(cand, size=min(k, cand.size), replace=False)
            off = SPIKE_OFFSET[f.severity] * float(rng.choice([-1.0, 1.0]))
            for c in cols:
                X2[pick, c] += off
            meta["detail"] = {"n_points": int(pick.size), "offset": off}
        else:
            raise ValueError(f"sensor 子型缺失：{f.sensor_subtype}")
        lo, hi = (template.ranges["power"] if f.signal == "power"
                  else template.ranges["bearing_temp"])
        for c in cols:
            X2[:, c] = np.clip(X2[:, c], lo, hi)
    else:
        raise ValueError(f"未知故障类型：{f.type}")
    return X2, meta


def expected_findings(task, cal=None) -> list[str]:
    """预期检出集（任务侧声明语义；与 noisecheck 检查项 id 一一镜像）。"""
    f = task.fault
    if f.type == "none":
        return []
    if f.type == "bearing_drift":
        return ["SCADA_CSV_DRIFT"]
    if f.type == "sensor":
        return {"drift": ["SCADA_CSV_DRIFT"],
                "freeze": ["SCADA_CSV_FREEZE"],
                "step": ["SCADA_CSV_DRIFT"],
                "spike": ["SCADA_CSV_SPIKE"]}.get(f.sensor_subtype, [])
    return []
