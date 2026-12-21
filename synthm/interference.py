# -*- coding: utf-8 -*-
"""G2 电磁/工频干扰层：多分量窄带生成 + 从真实数据反演。

为什么干扰不能跟着转速走
----------------------
工频干扰源自电网，与风轮转速无关。若把它写成 `f_c = k·fr(t)`，就会出现
「干扰跟着转速漂」的信号，而这种信号在真实设备上不存在。本模块的
`render()` 因此**不接收转速参数**——这是接口层面的强制约束，不是注释约定。

实测依据（华能 GBX-VX-003，基线文档线索 4）
------------------------------------------
- 干扰中心不在 100.00 Hz 而在 99.94–100.07 Hz 之间漂
- 同一文件内呈 3–4 个并列窄峰，间隔 0.017–0.07 Hz（2–9 个 bin）
- 64–110 Hz 频带占比逐通道、逐文件在 1.9%–78.4% 之间变化（0005-141 为 78.4%，
  **同一通道**在 0003 只有 1.9%）——同一干扰源经不同传递函数到达各测点，
  这是 G7 存在的直接证据

分辨力约束
----------
高低频通道的 df 相差 100 倍：fs=244.14 时 df=0.00745 Hz（能分辨 0.017 Hz
间隔的多峰），fs=24414 时 df=0.745 Hz（完全无法分辨 ±0.1 Hz 的结构）。
因此本模块 `infer()` 在 df > 0.1 Hz 时退化为单宽带分量，不假装能分解。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.signal
from pydantic import BaseModel, Field

# 分辨多分量的最低频率分辨率（Hz）。df 大于此值时只能给宽带近似。
RESOLVE_DF_MAX = 0.1
# 带内能量占比低于此值视为无显著干扰，不注入。
MIN_RATIO = 0.01
# 峰值相对带内中位谱的比例。白噪声的 max/median 约 8–12（指数分布），
# 而窄带干扰远高于此；阈值 50 把两者分开。
MIN_PEAK_MEDIAN = 50.0
# 档 2 的宽带判据：带内 RMS 至少是「同带宽白噪声理论 RMS」的倍数。
MIN_WHITE_RATIO = 2.5


class InterferenceComponent(BaseModel):
    """一个窄带分量。

    amplitude_rms 用绝对工程值（与波形同量纲），因为它是从真实数据
    直接反演出来的，不是无量纲比值。
    """

    center_hz: float = Field(gt=0.0)
    bandwidth_hz: float = Field(default=0.20, gt=0.0)
    amplitude_rms: float = Field(gt=0.0)
    phase_walk_hz: float = Field(default=0.05, ge=0.0)


class InterferenceSpec(BaseModel):
    enabled: bool = False
    components: list[InterferenceComponent] = Field(default_factory=list)

    def total_rms(self) -> float:
        """各分量正交叠加后的总 RMS（不同中心频率近似正交）。"""
        return float(np.sqrt(sum(c.amplitude_rms ** 2 for c in self.components)))

    def describe(self) -> dict:
        return {
            "enabled": self.enabled,
            "n_components": len(self.components),
            "total_rms": float(f"{self.total_rms():.6g}"),
            "components": [
                {"center_hz": float(f"{c.center_hz:.6g}"),
                 "bandwidth_hz": float(f"{c.bandwidth_hz:.6g}"),
                 "amplitude_rms": float(f"{c.amplitude_rms:.6g}"),
                 "phase_walk_hz": float(f"{c.phase_walk_hz:.6g}")}
                for c in self.components
            ],
        }


# ---------------------------------------------------------------- 生成
def render(spec: InterferenceSpec, t: np.ndarray, fs: float,
           rng: np.random.Generator | None = None,
           *, scale: float = 1.0) -> np.ndarray:
    """按分量叠加生成干扰波形。

    不接收转速/阶次参数——干扰与机械转速解耦是物理事实，不是可选项。
    scale 用于把标定幅值整体缩放到目标能量占比。
    """
    n = int(np.asarray(t).size)
    out = np.zeros(n, dtype=np.float64)
    if not spec.enabled or not spec.components:
        return out
    g = rng if rng is not None else np.random.default_rng(0)
    for c in spec.components:
        amp = c.amplitude_rms * np.sqrt(2.0) * scale     # RMS → 峰值
        phase = 2.0 * np.pi * c.center_hz * t
        if c.phase_walk_hz > 0.0:
            # 布朗相位：增量方差 2π·B/fs，谱线展宽约 ±B
            inc = g.normal(0.0, np.sqrt(2.0 * np.pi * c.phase_walk_hz / fs), n)
            phase = phase + np.cumsum(inc)
        out += amp * np.cos(phase)
    return out


# ---------------------------------------------------------------- 频域工具
def band_energy_ratio(x: np.ndarray, fs: float, lo: float, hi: float) -> float:
    """[lo, hi) 频带占总能量（含 0 Hz 直流）的比例。"""
    a = np.asarray(x, dtype=np.float64)
    spec = np.abs(np.fft.rfft(a * np.hanning(a.size))) ** 2
    freqs = np.fft.rfftfreq(a.size, 1.0 / fs)
    total = float(spec.sum())
    if total <= 0.0:
        return 0.0
    m = (freqs >= lo) & (freqs < hi)
    return float(spec[m].sum() / total)


def band_rms(x: np.ndarray, fs: float, lo: float, hi: float,
             min_bins: float = 6.0) -> float:
    """频带 [lo, hi) 的时域 RMS（Parseval 频域积分，不用滤波器）。

    用 butter 带通会在极窄相对带宽下数值失稳——100 Hz 处 ±0.007 Hz 的
    带宽相对 Nyquist 只有 0.006%，4 阶 butter 直接返回 0。频域积分没有
    这个限制，且对纯正弦精确（A·cos → A/√2）。

    min_bins 控制最小统计带宽（以 bin 计）：不加窗时谱泄漏会扩散到主瓣
    附近，带宽窄于 6 bin 会漏掉能量，低估幅值。
    """
    a = np.asarray(x, dtype=np.float64)
    n = a.size
    if n < 16:
        return 0.0
    nyq = 0.5 * fs
    lo_n = max(lo, 0.0)
    hi_n = min(hi, nyq)
    df = fs / n
    if hi_n <= lo_n:
        return 0.0
    if hi_n - lo_n < min_bins * df:
        mid = 0.5 * (lo_n + hi_n)
        lo_n = max(mid - 0.5 * min_bins * df, 0.0)
        hi_n = min(mid + 0.5 * min_bins * df, nyq)

    spec = np.abs(np.fft.rfft(a)) ** 2 / (n * n) * 2.0
    spec[0] *= 0.5                      # DC 不翻倍
    if n % 2 == 0:
        spec[-1] *= 0.5                 # Nyquist 不翻倍
    freqs = np.fft.rfftfreq(n, 1.0 / fs)
    m = (freqs >= lo_n) & (freqs < hi_n)
    return float(np.sqrt(spec[m].sum()))


def _half_power_width(seg: np.ndarray, i_peak: int) -> int:
    """峰两侧降到半功率处的 bin 跨度（至少 2 个 bin）。"""
    peak = float(seg[i_peak])
    half = 0.5 * peak
    left = i_peak
    while left > 0 and seg[left] > half:
        left -= 1
    right = i_peak
    last = int(seg.size) - 1
    while right < last and seg[right] > half:
        right += 1
    return max(right - left, 2)


# ---------------------------------------------------------------- 反演
def infer(x: np.ndarray, fs: float, *, center_hint: float = 100.0,
          half_span: float = 8.0, max_components: int = 4,
          prominence_rel: float = 0.08) -> InterferenceSpec:
    """从真实波形反演工频干扰分量。

    分三档：
    1. 带内能量占比 < 1%  → 不注入（enabled=False）
    2. df > 0.1 Hz        → 分辨力不足，退化为单宽带分量
    3. 分辨力足够         → find_peaks 分解成若干窄带分量
    """
    a = np.asarray(x, dtype=np.float64)
    a = a[np.isfinite(a)]
    if a.size < 1024:
        return InterferenceSpec(enabled=False)

    fs = float(fs)
    n = a.size
    df = fs / n
    hi_edge = min(center_hint + half_span, 0.45 * fs)
    lo_edge = center_hint - half_span
    if hi_edge <= lo_edge:
        return InterferenceSpec(enabled=False)

    total_ratio = band_energy_ratio(a, fs, lo_edge, hi_edge)
    if total_ratio < MIN_RATIO:
        return InterferenceSpec(enabled=False)

    # 档 2：分辨力不足。判据必须用「同带宽白噪声理论 RMS」对比，
    # 否则纯噪声的带内占比也有 30%+，会把噪声误判成干扰。
    if df > RESOLVE_DF_MAX:
        amp = band_rms(a, fs, lo_edge, hi_edge)
        overall = float(np.sqrt(np.mean(a ** 2)))
        white = overall * float(np.sqrt((hi_edge - lo_edge) / (0.5 * fs)))
        if amp <= 0.0 or white <= 0.0 or amp / white < MIN_WHITE_RATIO:
            return InterferenceSpec(enabled=False)
        return InterferenceSpec(enabled=True, components=[
            InterferenceComponent(center_hz=center_hint,
                                  bandwidth_hz=max(half_span, 4.0 * df),
                                  amplitude_rms=amp,
                                  phase_walk_hz=0.5 * half_span)])

    # 档 3：分辨力足够
    spec = np.abs(np.fft.rfft(a * np.hanning(n))) ** 2
    freqs = np.fft.rfftfreq(n, 1.0 / fs)
    lo_i = int(np.searchsorted(freqs, lo_edge))
    hi_i = int(np.searchsorted(freqs, hi_edge))
    seg = spec[lo_i:hi_i]
    if seg.size < 5 or float(seg.max()) <= 0.0:
        return InterferenceSpec(enabled=False)

    med = float(np.median(seg))
    if med <= 0.0 or float(seg.max()) / med < MIN_PEAK_MEDIAN:
        return InterferenceSpec(enabled=False)

    pk, props = scipy.signal.find_peaks(
        seg, prominence=prominence_rel * float(seg.max()))
    if pk.size == 0:
        return InterferenceSpec(enabled=False)

    order = np.argsort(props["prominences"])[::-1][:max_components]
    comps: list[InterferenceComponent] = []
    for i in order:
        i = int(pk[i])
        fc = float(freqs[lo_i + i])
        n_bin = _half_power_width(seg, i)
        bw = max(n_bin * df, df)                    # -3dB 全宽
        amp = band_rms(a, fs, fc - 0.5 * bw, fc + 0.5 * bw)
        if amp <= 0.0:
            continue
        comps.append(InterferenceComponent(
            center_hz=fc,
            bandwidth_hz=bw,
            amplitude_rms=amp,
            # 相位游走取半宽的 1/4：让谱线宽度与实测 -3dB 宽度同量级
            phase_walk_hz=max(0.25 * bw, 0.01)))
    if not comps:
        return InterferenceSpec(enabled=False)
    return InterferenceSpec(enabled=True, components=comps)


def rescale_to_ratio(spec: InterferenceSpec, x: np.ndarray, fs: float,
                     lo: float, hi: float, target_ratio: float) -> InterferenceSpec:
    """把分量幅值整体缩放到「目标频带占总能量 target_ratio」。

    反演出的绝对幅值依赖原波形的总能量；换一个标定源后总能量变了，
    占比才是可迁移的量。因此注入前按占比重标定一次。
    """
    if not spec.enabled or not spec.components:
        return spec
    cur = band_energy_ratio(x, fs, lo, hi)
    if cur <= 0.0 or target_ratio <= 0.0:
        return spec
    k = float(np.sqrt(target_ratio / cur))
    comps = [InterferenceComponent(
        center_hz=c.center_hz, bandwidth_hz=c.bandwidth_hz,
        amplitude_rms=c.amplitude_rms * k, phase_walk_hz=c.phase_walk_hz)
        for c in spec.components]
    return InterferenceSpec(enabled=True, components=comps)


# ---------------------------------------------------------------- 案例级
@dataclass
class CaseInterference:
    """一个真实案例的逐通道干扰标定（只有分辨力足够的通道有分量）。"""

    by_channel: dict[int, InterferenceSpec] = field(default_factory=dict)
    ratios: dict[int, float] = field(default_factory=dict)

    @property
    def usable(self) -> list[int]:
        return sorted(p for p, s in self.by_channel.items() if s.enabled)

    def to_dict(self) -> dict:
        return {
            "usable_channels": self.usable,
            "channels": {
                str(pid): {"ratio": float(f"{self.ratios.get(pid, 0.0):.6g}"),
                           "spec": spec.describe()}
                for pid, spec in self.by_channel.items()
            },
        }


def infer_case(waveforms: dict[int, np.ndarray],
               fs_map: dict[int, float], *,
               center_hint: float = 100.0,
               band: tuple[float, float] = (64.0, 110.0)) -> CaseInterference:
    """逐通道反演；同时记录 64–110 Hz 带能量占比（G4 的判据量）。"""
    out = CaseInterference()
    for pid, x in waveforms.items():
        fs = fs_map[pid]
        out.by_channel[pid] = infer(x, fs, center_hint=center_hint)
        out.ratios[pid] = band_energy_ratio(x, fs, band[0], band[1])
    return out
