"""EC 族算法核心：电气与控制信号异常（谐波-偏置-保持模型）。

与 B 族（轴承冲击响应）的本质差别，全部来自 MBR-EC-002 / GEN-EC-001 的两条
实测首记录，不来自教科书：

| 判据 | B 族（BD） | EC 族 |
|---|---|---|
| 峭度 | 1104（冲击） | 2.92 / 2.95（近高斯） |
| 主峰 | 结构共振带（945 Hz） | 1× 转频（29.06 Hz，最强峰但只占 27% 能量） |
| 2× / 1× | 0.85–1.00 | 0.023（弱 40 倍） |
| 包络谱 | BPFO 12 阶谐波族 | 无轴承族 |
| 直流偏置 | ≈0 | MBR-EC 达 3.49σ |
| 50–100 Hz 能量 | — | 0.93%（45–105Hz，**电磁峰并不显著**） |

最后一条是反常识的：按教科书，转子/定子电气故障应在 2×电源频率（100 Hz）
出峰，但 GEN-EC-001 实测 45–105 Hz 只占 0.93% 能量，1× 转频才是最强峰。
因此本模块**不**按「工频电磁振动」建模，而按「转频载波 + 低频拍 + 偏置」建模。

三个子模式
----------
- `electrical`  电气型：转子引出线 / 滑环 / 定子回路。运行态，1× 转频为最强峰，
  但实测只占 27% 能量（dominance = 0.377），其余是宽带底噪——所以峭度仍
  接近 3，与 BD 的冲击型截然不同。拍频来自转速波动或转差（实测 2.50 Hz）。
- `switch`      开关型：接近开关 / 键相 / 转速通道故障。停机态（cond=0，
  转速、功率、风速全 0），异常表现为**传感器工作点直流偏置**，无转频分量。
- `comm`        保持型：控制通讯中断后数据零阶保持。**无实测正例**，机理
  推演，闸门按「不可信」对待，仅用于补齐故障族覆盖。

单位约定：`synth_ec_waveform` 返回 **单位 RMS** 的确定性分量（不含直流、不含
噪声）；直流与噪声由调用方按标定 sigma 注入。这样合成链路与 B 族共用同一套
「背景注入 + SNR 缩放 + 总量对齐」流程。
"""
from __future__ import annotations

import numpy as np

EC_SUBTYPES = ("electrical", "switch", "comm")

# 子模式默认画像。数值锚点（均由 `ec_signature` 在同一实测记录上量得）：
#   electrical — GEN-EC-001：dominance=A1/rms=0.377，kurt=2.95，beat 2.50 Hz
#   switch     — MBR-EC-002：bias_ratio=3.49σ，dominance=0（停机，无转频）
#   comm       — 机理推演，hold_frac 取 0.35（约三分之一样本被冻结）
EC_PROFILES = {
    "electrical": dict(dominance=0.377, bias_ratio=0.0, beat_hz=2.50,
                       beat_index=0.45, harmonics=3, hold_frac=0.0),
    "switch": dict(dominance=0.0, bias_ratio=3.49, beat_hz=0.0,
                   beat_index=0.0, harmonics=1, hold_frac=0.0),
    "comm": dict(dominance=0.60, bias_ratio=0.0, beat_hz=0.0,
                 beat_index=0.0, harmonics=1, hold_frac=0.35),
}

# 严重度档 → (dominance, bias_ratio)。BD 用峭度分档；EC 的峭度恒在 3 附近，
# 无法承载严重度，改用「1× 主导度」与「直流偏置比」两个可测标尺：
#   dominance 实测 GEN-EC-001 = 0.377（1× 能量占总 rms 的比例尺度）
#   bias_ratio 实测 MBR-EC-002 = 3.49
EC_SEVERITY = {
    "healthy": (0.02, 0.00),
    "light": (0.13, 0.80),
    "moderate": (0.25, 1.60),
    "severe": (0.377, 3.49),
}

# harmonic 权重：1× 独大，2×/3× 快速衰减。实测 GEN-EC-001 的
# 2×/1× = 0.023、3×/1× = 0.019，故谐波只做微扰而不是等幅叠加。
_HARMONIC_WEIGHTS = (1.0, 0.024, 0.019, 0.012, 0.008)


def profile(subtype: str) -> dict:
    """取子模式默认画像（未知子模式抛错，不静默兜底）。"""
    if subtype not in EC_PROFILES:
        raise ValueError(f"未知 EC 子模式 {subtype!r}，可用 {list(EC_PROFILES)}")
    return dict(EC_PROFILES[subtype])


def severity_params(band: str, subtype: str = "electrical") -> tuple[float, float]:
    """严重度档 → (dominance, bias_ratio)，按子模式只取它关心的那一个轴。

    switch 型没有转频分量，dominance 恒 0；它的严重度完全由 bias_ratio 表达。
    electrical/comm 型偏置恒 0，严重度由 dominance 表达。
    """
    if band not in EC_SEVERITY:
        raise ValueError(f"未知严重度档 {band!r}，可用 {list(EC_SEVERITY)}")
    dom, bias = EC_SEVERITY[band]
    if subtype == "switch":
        return 0.0, bias
    return dom, 0.0


def _unit_rms_tone(f: float, fs: float, n: int, harmonics: int,
                   phase: np.ndarray) -> tuple[np.ndarray, float]:
    """谐波叠加成单位 RMS，返回 (波形, c1) —— c1 用于 dominance 反解。"""
    t = np.arange(n, dtype=np.float64) / float(fs)
    w = _HARMONIC_WEIGHTS[:max(1, min(harmonics, len(_HARMONIC_WEIGHTS)))]
    x = np.zeros(n, dtype=np.float64)
    for k, ck in enumerate(w, start=1):
        x += ck * np.cos(2.0 * np.pi * k * f * t + phase[k - 1])
    rms = float(np.sqrt(np.mean(x ** 2)))
    if rms <= 0.0:
        return np.zeros(n, dtype=np.float64), 1.0
    return x / rms, float(w[0]) / rms


def dominance_to_gain(dominance: float, c1: float) -> float:
    """把「1× 幅值 / 总 RMS」换算成「信号 RMS / 背景 RMS」。

    d = c1·g / √(g²+1)  →  g = d / √(c1² − d²)，要求 d < c1。
    d → c1 时 g → ∞（纯正弦，噪声可忽略），因此上界取 0.995·c1。
    """
    d = float(np.clip(dominance, 0.0, 0.995 * c1))
    if d <= 0.0:
        return 0.0
    denom = float(np.sqrt(max(c1 * c1 - d * d, 1e-12)))
    return d / denom


def synth_ec_waveform(*, subtype: str, f_rot_hz: float, fs: float,
                      n_samples: int, seed: int, dominance: float,
                      harmonics: int = 3, beat_hz: float = 0.0,
                      beat_index: float = 0.0) -> np.ndarray:
    """确定性分量（单位 RMS，不含直流与噪声）。

    electrical: x = cos 族(1×..) · [1 + m·cos(2π·f_beat·t)]   —— 拍把包络拉开，
                crest 抬到 ≈2；实测 GEN-EC-001 的 crest 4.23 里超出部分来自
                200–1000 Hz 的宽带随机成分，本模型未覆盖（闸门不查 crest）。
    switch:     无转频分量 → 返回全零；异常全部由 bias_ratio 表达。
    comm:       由 apply_comm_hold 在整条波形上后处理，这里只给底噪级谐波。
    """
    if subtype == "switch" or f_rot_hz <= 0.0:
        return np.zeros(int(n_samples), dtype=np.float64)

    rng = np.random.RandomState(seed)
    phase = rng.uniform(0.0, 2.0 * np.pi, size=len(_HARMONIC_WEIGHTS))
    x, _c1 = _unit_rms_tone(f_rot_hz, fs, n_samples, harmonics, phase)

    if beat_hz > 0.0 and beat_index > 0.0:
        t = np.arange(n_samples, dtype=np.float64) / float(fs)
        m = float(np.clip(beat_index, 0.0, 0.95))
        x = x * (1.0 + m * np.cos(2.0 * np.pi * beat_hz * t))
        rms = float(np.sqrt(np.mean(x ** 2)))
        if rms > 0.0:
            x = x / rms
    return x


def apply_comm_hold(x: np.ndarray, fs: float, seed: int,
                    hold_frac: float = 0.35, n_segments: int = 4) -> np.ndarray:
    """控制通讯中断的零阶保持：把若干连续片段替换为段首值。

    真实机理：DP 通讯终端掉线后，CMS 侧继续按原采样率落盘，但值被冻结为
    最后一次有效读数 → 波形出现常值平台与阶跃。片段数按 n_segments 均分，
    随机挑选 hold_frac 比例的片段冻结。
    """
    y = np.asarray(x, dtype=np.float64).copy()
    n = y.size
    if n_segments < 2 or n < n_segments * 2:
        return y
    rng = np.random.RandomState(seed)
    edges = np.linspace(0, n, n_segments + 1).astype(int)
    segs = list(range(n_segments))
    k = max(1, int(round(len(segs) * float(np.clip(hold_frac, 0.0, 1.0)))))
    for i in rng.choice(segs, size=k, replace=False):
        lo, hi = edges[i], edges[i + 1]
        y[lo:hi] = y[lo]
    return y


def ec_signature(x: np.ndarray, fs: float, f_rot_hz: float) -> dict:
    """从波形反算 EC 判别量，供闸门与回检共用（与生成侧独立实现）。

    返回：
      dc_ratio    |DC| / std             —— 开关型异常的标尺
      dominance_1x A1 / rms_total         —— 电气型异常的标尺
      kurt / crest / em_ratio              —— 与 BD 的分离判据
    em_ratio = 45–105 Hz 能量 / 总能量    —— 实测 GEN-EC-001 仅 0.006
    """
    v = np.asarray(x, dtype=np.float64)
    if v.size < 8:
        return {"dc_ratio": 0.0, "dominance_1x": 0.0, "kurt": 0.0,
                "crest": 0.0, "em_ratio": 0.0}
    dc = float(v.mean())
    ac = v - dc
    sig = float(ac.std())
    rms = float(np.sqrt(np.mean(v ** 2)))
    if sig <= 0.0:
        return {"dc_ratio": 0.0, "dominance_1x": 0.0, "kurt": 0.0,
                "crest": 0.0, "em_ratio": 0.0}
    kurt = float(np.mean((ac / sig) ** 4))
    crest = float(np.max(np.abs(ac)) / sig)

    spec = np.abs(np.fft.rfft(ac * np.hanning(ac.size)))
    freqs = np.fft.rfftfreq(ac.size, 1.0 / float(fs))
    a1 = 0.0
    if f_rot_hz > 0.0:
        tol = max(0.02 * f_rot_hz, 2.0 * float(freqs[1]))
        band = np.abs(freqs - f_rot_hz) <= tol
        if band.any():
            # 单边谱幅值还原：|X|·2/N 再除以窗的相干增益 0.5
            a1 = float(spec[band].max()) * 4.0 / ac.size
    em = (freqs >= 45.0) & (freqs <= 105.0)
    em_ratio = float(np.sum(spec[em] ** 2) / np.sum(spec[1:] ** 2)) if spec.size > 1 else 0.0
    return {"dc_ratio": abs(dc) / sig, "dominance_1x": a1 / rms if rms else 0.0,
            "kurt": kurt, "crest": crest, "em_ratio": em_ratio}
