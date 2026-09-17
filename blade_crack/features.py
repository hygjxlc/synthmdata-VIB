"""特征频率推导与验收锚点：BPF（工况推导）+ 谱峰工具（抛物线插值）。"""
from __future__ import annotations

import numpy as np
import scipy.signal


def rotor_frequency(rotor_rpm: float) -> float:
    """转频（Hz）：rotor_rpm / 60。"""
    return rotor_rpm / 60.0


def bpf(blades: int, rotor_rpm: float) -> float:
    """叶片通过频率（Hz）：blades × 转频。"""
    return blades * rotor_frequency(rotor_rpm)


def bpf_harmonics(turbine, n_harmonics: int = 3) -> list[float]:
    """BPF 谐波族（合成注入与验证锚点）。"""
    f0 = bpf(turbine.blades, turbine.rotor_rpm)
    return [f0 * (h + 1) for h in range(n_harmonics)]


def _parabolic(freqs: np.ndarray, spec: np.ndarray, k: int) -> float:
    """三点抛物线插值：峰值频率细化到 bin 以下。"""
    if k <= 0 or k >= len(spec) - 1:
        return float(freqs[k])
    a, b, c = spec[k - 1], spec[k], spec[k + 1]
    denom = a - 2.0 * b + c
    if abs(denom) < 1e-12:
        return float(freqs[k])
    delta = float(np.clip(0.5 * (a - c) / denom, -1.0, 1.0))
    return float(freqs[k] + delta * (freqs[1] - freqs[0]))


def spectrum_peak(x: np.ndarray, fs: float,
                  band: tuple[float, float]) -> float:
    """带内 FFT 谱峰（抛物线插值细化）。"""
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    freqs = np.fft.rfftfreq(len(x), 1.0 / fs)
    lo = int(np.searchsorted(freqs, band[0]))
    hi = int(np.searchsorted(freqs, band[1]))
    k = lo + int(np.argmax(spec[lo:hi]))
    return _parabolic(freqs, spec, k)


def welch_spectrum_peak(x: np.ndarray, fs: float,
                        band: tuple[float, float] = (20.0, 500.0),
                        nperseg: int = 8192) -> float:
    """Welch PSD 带内峰（标定共振口径，复现真实声纹锚点）。

    真实开裂 75.4Hz / 结冰 172.3Hz 锚点均在此口径（8192/4096）下复现；
    全时长 FFT（spectrum_peak）会被周期冲击串的 11.4Hz 线谱谐波抬峰逃逸。
    """
    freqs, psd = scipy.signal.welch(x, fs, nperseg=nperseg,
                                    noverlap=nperseg // 2)
    lo = int(np.searchsorted(freqs, band[0]))
    hi = int(np.searchsorted(freqs, band[1]))
    return float(freqs[lo + int(np.argmax(psd[lo:hi]))])


def envelope_spectrum_peak(x: np.ndarray, fs: float) -> float:
    """包络谱峰值频率（抛物线插值）；低于 1Hz 剔除（直流漂移）。"""
    env = np.abs(scipy.signal.hilbert(x))
    env = env - env.mean()
    spec = np.abs(np.fft.rfft(env * np.hanning(len(env))))
    freqs = np.fft.rfftfreq(len(x), 1.0 / fs)
    lo = int(np.searchsorted(freqs, 1.0))
    k = lo + int(np.argmax(spec[lo:]))
    return _parabolic(freqs, spec, k)


def verify_freq(measured_hz: float, expected_hz: float,
                tol_frac: float = 0.005, tol_abs_hz: float = 0.05) -> bool:
    """容差 = max(相对 0.5%, 绝对 0.05Hz)（BPF 低频段用绝对容差兜底）。"""
    return abs(measured_hz - expected_hz) <= max(
        tol_frac * expected_hz, tol_abs_hz)
