"""多故障模态机理核心：GD / UB / AL / BL / FP / VS / LB 七类旋转机械故障。

设计口径
--------
每个模态都返回**单位 RMS 的确定性分量**（不含直流与背景噪声），由
`synthesize._synth_mode` 统一完成「按目标主导度反解增益 + 背景注入 +
干扰层 + 总量对齐 + int16 护栏 + G1 量化」。与 EC 族（models/electrical.py）
同一约定，便于共用闸门与归档链路。

七类模态与可验证签名（gate_g2_mode_signature 判据）：

| 模态 | 机理方程（主分量） | 主频 | 严重度标尺 |
|---|---|---|---|
| GD 齿轮损伤 | [1+Σmⱼcos(2πj·fr·t)]·Σ cₕcos(2πh·z·fr·t) + 每转冲击 | z·fr (GMF) | 边带深度 m |
| UB 不平衡 | Σ cₕcos(2πh·fr·t + φₕ)，1× 独大 | 1×fr | 1× 主导度 |
| AL 不对中 | 2×fr 为主 + 1×/3×/4× 伴生 | 2×fr | 2× 主导度 |
| BL 基座松动 | 0.5×fr 亚谐波 + 1×/2×/3× 谐波族 | 0.5×fr | 0.5× 主导度 |
| FP 通流部件 | [1+m·cos(2πfr·t)]·Σ cₕcos(2πh·B·fr·t) | B·fr (BPF) | BPF 主导度 + 调制 |
| VS 传感/通道 | 直流偏置 / 冻结保持 / 掉零 / 尖峰（后处理） | — | 异常度量 |
| LB 润滑故障 | 油膜涡动 0.42–0.48×fr + 弱 1×/2× | 0.45×fr | 涡动主导度 |

所有数值均为工程/机理锚点；真实样例到位后由标定与闸门反校，
不把未经验证的常数写成实测结论。
"""
from __future__ import annotations

import numpy as np

from .bearing import synth_fault_waveform

MODES = ("GD", "UB", "AL", "BL", "FP", "VS", "LB")
MODE_NAMES = {
    "GD": "齿轮损伤",
    "UB": "不平衡",
    "AL": "不对中",
    "BL": "基础松动及支撑不良",
    "FP": "通流部件问题",
    "VS": "振动传感器与测量通道故障",
    "LB": "主轴/发电机润滑故障",
}

# 模态默认画像（未被任务/严重度覆盖时的兜底值）
MODE_PROFILES = {
    "GD": {"modulation_index": 0.25, "sideband_order": 1.0},
    "UB": {"modulation_index": 0.0, "sideband_order": 1.0},
    "AL": {"modulation_index": 0.0, "sideband_order": 1.0},
    "BL": {"modulation_index": 0.0, "sideband_order": 1.0},
    "FP": {"modulation_index": 0.25, "sideband_order": 1.0},
    "VS": {"modulation_index": 0.0, "channel_fault": "dc_offset"},
    "LB": {"modulation_index": 0.0, "whirl_order": 0.45},
}

# 严重度档 → (主谱线主导度, 调制深度)。主导度 = 主谱线幅值 / 总 RMS。
# GD/FP 的严重度以边带调制深度 m 为主，主谱线主导度同步给一个可见区间；
# VS 的异常度量在下方按 channel_fault 单独给表。
MODE_SEVERITY = {
    "GD": {"healthy": (0.35, 0.02), "light": (0.45, 0.12),
           "moderate": (0.55, 0.25), "severe": (0.65, 0.40)},
    "UB": {"healthy": (0.05, 0.0), "light": (0.25, 0.0),
           "moderate": (0.45, 0.0), "severe": (0.65, 0.0)},
    "AL": {"healthy": (0.05, 0.0), "light": (0.25, 0.0),
           "moderate": (0.40, 0.0), "severe": (0.55, 0.0)},
    "BL": {"healthy": (0.02, 0.0), "light": (0.13, 0.0),
           "moderate": (0.24, 0.0), "severe": (0.36, 0.0)},
    "FP": {"healthy": (0.05, 0.02), "light": (0.22, 0.15),
           "moderate": (0.38, 0.25), "severe": (0.52, 0.35)},
    "LB": {"healthy": (0.03, 0.0), "light": (0.18, 0.0),
           "moderate": (0.32, 0.0), "severe": (0.45, 0.0)},
}

# VS 子类严重度：dc_offset → |DC|/σ；flatline → 冻结样本占比；
# dropout → 掉零样本占比；spike → 峭度（基线 ≈3）。
VS_SEVERITY = {
    "dc_offset": {"healthy": 0.5, "light": 1.5, "moderate": 3.0, "severe": 5.0},
    "flatline": {"healthy": 0.10, "light": 0.25, "moderate": 0.40, "severe": 0.55},
    "dropout": {"healthy": 0.02, "light": 0.12, "moderate": 0.25, "severe": 0.40},
    "spike": {"healthy": 3.0, "light": 8.0, "moderate": 25.0, "severe": 80.0},
}
VS_FAULTS = tuple(VS_SEVERITY)


def profile(mode: str) -> dict:
    """取模态默认画像（未知模态抛错，不静默兜底）。"""
    if mode not in MODE_PROFILES:
        raise ValueError(f"未知故障模态 {mode!r}，可用 {list(MODES)}")
    return dict(MODE_PROFILES[mode])


def severity_params(band: str, mode: str, channel_fault: str | None = None) -> dict:
    """严重度档 → 目标参数字典。

    返回键：dominance（主谱线主导度）、modulation_index、anomaly（仅 VS）。
    """
    if mode == "VS":
        fault = channel_fault or MODE_PROFILES["VS"]["channel_fault"]
        if fault not in VS_SEVERITY:
            raise ValueError(f"未知 VS 子类 {fault!r}，可用 {list(VS_SEVERITY)}")
        table = VS_SEVERITY[fault]
        if band not in table:
            raise ValueError(f"未知严重度档 {band!r}，可用 {list(table)}")
        return {"dominance": 0.0, "modulation_index": 0.0,
                "anomaly": float(table[band])}
    if mode not in MODE_SEVERITY:
        raise ValueError(f"未知故障模态 {mode!r}，可用 {list(MODES)}")
    table = MODE_SEVERITY[mode]
    if band not in table:
        raise ValueError(f"未知严重度档 {band!r}，可用 {list(table)}")
    dom, mod = table[band]
    return {"dominance": float(dom), "modulation_index": float(mod)}


def primary_order(mode: str, whirl_order: float = 0.45) -> float | None:
    """与转频无关的主阶次；GD/FP 需由齿数/叶片数给出，返回 None。"""
    if mode == "UB":
        return 1.0
    if mode == "AL":
        return 2.0
    if mode == "BL":
        return 0.5
    if mode == "LB":
        return float(whirl_order)
    return None


def mode_primary_hz(mode: str, fr_hz: float, *, gear_teeth: int | None = None,
                    blade_count: int | None = None,
                    whirl_order: float = 0.45) -> float:
    """主特征频率（Hz）：GD=z·fr，FP=B·fr，其余=主阶次×fr。"""
    if mode == "GD":
        if not gear_teeth or gear_teeth <= 0:
            raise ValueError("GD 需要正整数 gear_teeth")
        return float(gear_teeth) * float(fr_hz)
    if mode == "FP":
        if not blade_count or blade_count <= 0:
            raise ValueError("FP 需要正整数 blade_count")
        return float(blade_count) * float(fr_hz)
    if mode == "VS":
        return float(fr_hz)
    return float(primary_order(mode, whirl_order)) * float(fr_hz)


# ------------------------------------------------------------------ 谱线度量
def _ac(x: np.ndarray) -> np.ndarray:
    v = np.asarray(x, dtype=np.float64)
    return v - float(v.mean())


def line_dominance(x: np.ndarray, fs: float, f0: float) -> float:
    """频率 f0 处谱线幅值 / 总 RMS（Hann 窗单边谱还原，与 EC 同口径）。"""
    v = np.asarray(x, dtype=np.float64)
    n = v.size
    if n < 8 or f0 <= 0.0 or f0 >= 0.5 * float(fs):
        return 0.0
    ac = _ac(v)
    rms = float(np.sqrt(np.mean(v ** 2)))
    if rms <= 0.0:
        return 0.0
    spec = np.abs(np.fft.rfft(ac * np.hanning(n)))
    freqs = np.fft.rfftfreq(n, 1.0 / float(fs))
    tol = max(0.02 * f0, 2.0 * float(freqs[1]))
    band = np.abs(freqs - f0) <= tol
    if not band.any():
        return 0.0
    amp = float(spec[band].max()) * 4.0 / n
    return amp / rms


def spectral_sideband_ratio(x: np.ndarray, fs: float, f0: float,
                            fm: float) -> float:
    """原始频谱在 f0±fm 处的边带幅值 / f0 主峰幅值（两侧均值）。"""
    v = np.asarray(x, dtype=np.float64)
    n = v.size
    if n < 8 or f0 <= 0.0 or fm <= 0.0 or f0 >= 0.5 * float(fs):
        return 0.0
    ac = _ac(v)
    spec = np.abs(np.fft.rfft(ac * np.hanning(n)))
    freqs = np.fft.rfftfreq(n, 1.0 / float(fs))
    bin_hz = float(freqs[1])

    tol0 = max(0.01 * f0, 2.0 * bin_hz)
    band0 = np.abs(freqs - f0) <= tol0
    if not band0.any():
        return 0.0
    a0 = float(spec[band0].max())
    if a0 <= 0.0:
        return 0.0
    vals = []
    for sgn in (+1, -1):
        fq = f0 + sgn * fm
        if fq <= 0.0 or fq >= 0.5 * float(fs):
            continue
        tol = max(0.01 * fq, 2.0 * bin_hz)
        b = np.abs(freqs - fq) <= tol
        if b.any():
            vals.append(float(spec[b].max()) / a0)
    return float(np.mean(vals)) if vals else 0.0


def flat_fraction(x: np.ndarray, min_run: int = 32) -> float:
    """落在长度 ≥ min_run 的常值平台内的样本占比（冻结保持度量）。"""
    v = np.asarray(x, dtype=np.float64)
    n = v.size
    if n <= min_run:
        return 0.0
    same = np.concatenate(([False], v[1:] == v[:-1]))
    total = 0
    run = 0
    for flag in same:
        if flag:
            run += 1
        else:
            if run + 1 >= min_run:
                total += run + 1
            run = 0
    if run + 1 >= min_run:
        total += run + 1
    return float(total) / float(n)


def zero_fraction(x: np.ndarray, tol: float = 1e-12) -> float:
    v = np.asarray(x, dtype=np.float64)
    if v.size == 0:
        return 0.0
    peak = float(np.max(np.abs(v)))
    if peak <= 0.0:
        return 1.0
    return float(np.mean(np.abs(v) <= max(tol, 1e-9 * peak)))


def mode_signature(x: np.ndarray, fs: float, *, mode: str, fr_hz: float,
                   gear_teeth: int | None = None,
                   blade_count: int | None = None,
                   sideband_order: float = 1.0,
                   whirl_order: float = 0.45,
                   channel_fault: str | None = None) -> dict:
    """从波形反算模态判别量（供闸门与回检共用，与生成侧独立实现）。"""
    v = np.asarray(x, dtype=np.float64)
    n = v.size
    if n < 8:
        return {"rms": 0.0, "kurt": 0.0, "crest": 0.0, "dc_ratio": 0.0,
                "dominance_primary": 0.0, "sideband_ratio": 0.0,
                "anomaly": 0.0, "lines": {}}
    dc = float(v.mean())
    ac = v - dc
    sig = float(ac.std())
    rms = float(np.sqrt(np.mean(v ** 2)))
    kurt = float(np.mean((ac / sig) ** 4)) if sig > 0 else 0.0
    crest = float(np.max(np.abs(ac)) / sig) if sig > 0 else 0.0
    lines: dict[str, float] = {}
    if mode != "VS" and fr_hz > 0.0:
        lines = {
            "0.5x": line_dominance(v, fs, 0.5 * fr_hz),
            "1x": line_dominance(v, fs, fr_hz),
            "2x": line_dominance(v, fs, 2.0 * fr_hz),
            "3x": line_dominance(v, fs, 3.0 * fr_hz),
        }
        if mode == "LB":
            lines["whirl"] = line_dominance(v, fs, whirl_order * fr_hz)
            # 涡动线即 LB 的主谱线（闸门与回检统一用 dominance_primary）
            lines["primary"] = lines["whirl"]
        elif mode == "GD":
            f0 = mode_primary_hz(mode, fr_hz, gear_teeth=gear_teeth)
            lines["primary"] = line_dominance(v, fs, f0)
        elif mode == "FP":
            f0 = mode_primary_hz(mode, fr_hz, blade_count=blade_count)
            lines["primary"] = line_dominance(v, fs, f0)
        else:
            order = primary_order(mode)
            f0 = float(order) * fr_hz
            lines["primary"] = line_dominance(v, fs, f0)

    sb = 0.0
    if mode in ("GD", "FP") and fr_hz > 0.0:
        if mode == "GD":
            f0 = mode_primary_hz(mode, fr_hz, gear_teeth=gear_teeth)
        else:
            f0 = mode_primary_hz(mode, fr_hz, blade_count=blade_count)
        sb = spectral_sideband_ratio(v, fs, f0, sideband_order * fr_hz)

    anomaly = 0.0
    if mode == "VS":
        fault = channel_fault or "dc_offset"
        if fault == "dc_offset":
            anomaly = abs(dc) / sig if sig > 0 else 0.0
        elif fault == "flatline":
            anomaly = flat_fraction(v)
        elif fault == "dropout":
            anomaly = zero_fraction(v)
        elif fault == "spike":
            anomaly = kurt
    return {
        "rms": rms, "kurt": kurt, "crest": crest,
        "dc_ratio": abs(dc) / sig if sig > 0 else 0.0,
        "dominance_primary": float(lines.get("primary", 0.0)),
        "sideband_ratio": float(sb), "anomaly": float(anomaly),
        "lines": lines,
    }


# ------------------------------------------------------------------ 合成
def _compose_orders(components: list[tuple[float, float]], fs: float, n: int,
                    rng: np.random.RandomState) -> np.ndarray:
    """按 [(频率Hz, 权重)] 合成单位 RMS 确定性信号（幅度权重平方和为能量）。"""
    t = np.arange(n, dtype=np.float64) / float(fs)
    x = np.zeros(n, dtype=np.float64)
    nyq_safe = 0.45 * float(fs)
    for f, w in components:
        if f <= 0.0 or f >= nyq_safe or w <= 0.0:
            continue
        x += float(w) * np.cos(2.0 * np.pi * f * t + rng.uniform(0, 2 * np.pi))
    rms = float(np.sqrt(np.mean(x ** 2)))
    return x / rms if rms > 0 else x


def synth_mode_waveform(*, mode: str, fr_hz: float, fs: float, n_samples: int,
                        seed: int, resonance_hz: float = 1000.0,
                        gear_teeth: int | None = None,
                        blade_count: int | None = None,
                        sideband_order: float = 1.0,
                        whirl_order: float = 0.45,
                        modulation_index: float = 0.0) -> np.ndarray:
    """合成单位 RMS 的确定性模态分量（不含直流/背景/量化）。"""
    n = int(n_samples)
    rng = np.random.RandomState(int(seed))
    fr = float(max(fr_hz, 0.0))
    m = float(np.clip(modulation_index, 0.0, 1.0))

    if mode == "VS":
        return np.zeros(n, dtype=np.float64)

    if mode == "UB":
        return _compose_orders([(fr, 1.0), (2 * fr, 0.10), (3 * fr, 0.04)],
                               fs, n, rng)

    if mode == "AL":
        return _compose_orders([(2 * fr, 1.0), (fr, 0.45),
                                (3 * fr, 0.18), (4 * fr, 0.08)],
                               fs, n, rng)

    if mode == "BL":
        return _compose_orders([(0.5 * fr, 1.0), (fr, 0.75),
                                (2 * fr, 0.50), (3 * fr, 0.28)],
                               fs, n, rng)

    if mode == "LB":
        f_whirl = float(whirl_order) * fr
        return _compose_orders([(f_whirl, 1.0), (fr, 0.15), (2 * fr, 0.06)],
                               fs, n, rng)

    if mode == "FP":
        if not blade_count:
            raise ValueError("FP 需要正整数 blade_count")
        f_bpf = float(blade_count) * fr
        t = np.arange(n, dtype=np.float64) / float(fs)
        nyq_safe = 0.45 * float(fs)
        carrier = np.zeros(n, dtype=np.float64)
        for h, w in ((1, 1.0), (2, 0.20), (3, 0.08)):
            fh = h * f_bpf
            if fh < nyq_safe:
                carrier += w * np.cos(2 * np.pi * fh * t
                                      + rng.uniform(0, 2 * np.pi))
        mod = 1.0 + m * np.cos(2.0 * np.pi * sideband_order * fr * t)
        x = carrier * mod
        rms = float(np.sqrt(np.mean(x ** 2)))
        return x / rms if rms > 0 else x

    if mode == "GD":
        if not gear_teeth:
            raise ValueError("GD 需要正整数 gear_teeth")
        f_mesh = float(gear_teeth) * fr
        t = np.arange(n, dtype=np.float64) / float(fs)
        nyq_safe = 0.45 * float(fs)
        carrier = np.zeros(n, dtype=np.float64)
        for h, w in ((1, 1.0), (2, 0.18), (3, 0.06)):
            fh = h * f_mesh
            if fh < nyq_safe:
                carrier += w * np.cos(2 * np.pi * fh * t
                                      + rng.uniform(0, 2 * np.pi))
        mod = (1.0 + m * np.cos(2.0 * np.pi * sideband_order * fr * t)
               + 0.35 * m * np.cos(4.0 * np.pi * sideband_order * fr * t))
        x = carrier * mod
        # 每转一次的裂纹冲击：随调制深度一起增强，给齿轮损伤以时域冲击成分
        if fr > 0.0 and resonance_hz > 0.0 and m > 0.0:
            imp = synth_fault_waveform(fr * sideband_order, resonance_hz,
                                       fs, n, seed + 7, jitter_pct=1.0,
                                       harmonics=1)
            imp_rms = float(np.sqrt(np.mean(imp ** 2)))
            x_rms = float(np.sqrt(np.mean(x ** 2))) + 1e-12
            if imp_rms > 0.0:
                x = x + imp * (0.25 * min(m / 0.25, 1.0) * x_rms / imp_rms)
        rms = float(np.sqrt(np.mean(x ** 2)))
        return x / rms if rms > 0 else x

    raise ValueError(f"未知故障模态 {mode!r}，可用 {list(MODES)}")


def apply_channel_fault(x: np.ndarray, fs: float, seed: int,
                        channel_fault: str, target: float) -> np.ndarray:
    """VS 族通道故障后处理：直流偏置 / 零阶保持 / 掉零 / 尖峰。"""
    y = np.asarray(x, dtype=np.float64).copy()
    n = y.size
    if n < 8:
        return y
    rng = np.random.RandomState(int(seed))
    if channel_fault == "dc_offset":
        sig = float(np.std(y))
        return y + float(target) * (sig if sig > 0 else 1.0)
    if channel_fault == "flatline":
        n_seg = 16
        edges = np.linspace(0, n, n_seg + 1).astype(int)
        k = int(np.clip(round(float(target) * n_seg), 1, n_seg - 1))
        for i in rng.choice(n_seg, size=k, replace=False):
            lo, hi = edges[i], edges[i + 1]
            y[lo:hi] = y[lo]
        return y
    if channel_fault == "dropout":
        n_seg = 50
        edges = np.linspace(0, n, n_seg + 1).astype(int)
        k = int(np.clip(round(float(target) * n_seg), 1, n_seg - 1))
        for i in rng.choice(n_seg, size=k, replace=False):
            lo, hi = edges[i], edges[i + 1]
            y[lo:hi] = 0.0
        return y
    if channel_fault == "spike":
        sig = float(np.std(y))
        if sig <= 0:
            return y
        kurt_goal = max(float(target), 3.0)
        # 稀疏毛刺的可达峭度上界是 1/p：p 随目标自适应，避免高目标不可达
        p = min(0.02, 0.5 / kurt_goal)
        if kurt_goal <= 3.0:
            amp = 0.0
        else:
            # 求解 (3 + p·u²)/(1 + p·u)² = kurt_goal 的 u = (amp/sig)²
            # （加性毛刺会抬大方差，不能直接用 (K−3)/p 的四次方公式）
            def _kurt(u: float) -> float:
                return (3.0 + p * u * u) / ((1.0 + p * u) ** 2)
            lo, hi = 0.0, 1.0
            while _kurt(hi) < kurt_goal and hi < 1e12:
                hi *= 2.0
            for _ in range(80):
                mid = 0.5 * (lo + hi)
                if _kurt(mid) < kurt_goal:
                    lo = mid
                else:
                    hi = mid
            amp = (0.5 * (lo + hi)) ** 0.5 * sig
        idx = rng.rand(n) < p
        if not idx.any():
            idx[rng.randint(0, n)] = True
        # 单向传感器毛刺：正负交替保留通道冲击的双极性，但幅值同量级
        signs = rng.choice([-1.0, 1.0], size=int(idx.sum()))
        y[idx] += amp * signs
        return y
    raise ValueError(f"未知 VS 子类 {channel_fault!r}，可用 {list(VS_FAULTS)}")
