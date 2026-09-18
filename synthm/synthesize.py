"""生成：校准参数 + 故障参数 → 合成波形（B 族冲击响应模型）。

synth_fn(config, calib) -> waveform 是算法可替换接口（方案 §5.1 原则 3）：
换 GAN / 扩散等算法时五步流程、留痕、约束全部不动。
"""
from __future__ import annotations

import numpy as np
import scipy.signal

from .calibrate import CalibParams
from .models.bearing import characteristic_frequencies, synth_fault_waveform
from .task import TaskConfig


def fault_frequency(task: TaskConfig) -> float:
    """按故障位置取特征频率；ball 用球缺陷冲击重复率 2×BSF。"""
    f = characteristic_frequencies(
        task.bearing.n_balls, task.bearing.ball_diameter_mm,
        task.bearing.pitch_diameter_mm, task.bearing.contact_angle_deg,
        task.operating.shaft_rpm)
    if task.fault.location == "outer_race":
        return f["bpfo"]
    if task.fault.location == "inner_race":
        return f["bpfi"]
    return 2.0 * f["bsf"]


def synth_fn(task: TaskConfig, calib: CalibParams) -> np.ndarray:
    """合成：冲击序列（标定共振带）+ 背景注入（标定背景 sigma 直接注入，
    信号按 snr_db 相对背景缩放）→ 总 RMS 对齐标定 overall_rms →
    int16 安全护栏（峰值 ≤ 满量程 9.994 的 90%，防写回饱和削波）。

    注：不能做「峰值对齐标定 amp_range」——noisecheck VIB_LOW_RMS 按
    归一化满量程判 RMS（rms_floor=0.01 ≈ 物理 0.1），峰值对齐会压缩背景。
    标定 amp_range 仅作物理参考，分布匹配由 dist_alignment 负责。
    """
    fs = task.operating.sample_rate_hz
    n = int(fs * task.operating.duration_s)
    s = task.synthesis
    signal = synth_fault_waveform(fault_frequency(task), calib.resonance_hz,
                                  fs, n, seed=s.seed, jitter_pct=s.jitter_pct,
                                  harmonics=s.harmonics)
    rng = np.random.RandomState(s.seed + 1)
    noise = rng.normal(0.0, calib.background_sigma, n)
    noise_rms = float(np.sqrt(np.mean(noise ** 2)))
    sig_rms = float(np.sqrt(np.mean(signal ** 2)))
    # 背景保持标定水平（物理闸门 VIB_LOW_RMS 底线），信号相对背景按 SNR 缩放
    signal *= noise_rms * (10.0 ** (s.snr_db / 20.0)) / (sig_rms + 1e-12)
    waveform = signal + noise
    # 总能量对齐标定（真实 X118 rms=0.139 → noisecheck 语义 0.0139 > 0.01）
    waveform *= calib.overall_rms / (float(np.sqrt(np.mean(waveform ** 2))) + 1e-12)
    # int16 满量程物理值 = 32767 * 0.000305 ≈ 9.994；护栏 90% 防削波
    peak = float(np.max(np.abs(waveform)))
    if peak > 9.0:
        waveform *= 9.0 / peak
    return waveform


def envelope_spectrum_peak(x: np.ndarray, fs: float) -> float:
    """Hilbert 包络谱峰值频率（Hz）；低于 1Hz 部分视为直流漂移剔除。"""
    env = np.abs(scipy.signal.hilbert(x))
    env = env - env.mean()
    spec = np.abs(np.fft.rfft(env * np.hanning(len(env))))
    freqs = np.fft.rfftfreq(len(x), 1.0 / fs)
    lo = int(np.searchsorted(freqs, 1.0))
    return float(freqs[lo + int(np.argmax(spec[lo:]))])


def envelope_spectrum_peaks(x: np.ndarray, fs: float,
                            top_n: int = 10) -> list[float]:
    """包络谱前 top_n 个显著峰（按 prominence 降序）；低于 1Hz 剔除。

    用于特征频率族对照（验收 2）：真实数据包络谱能量常由转频主导，
    特征频率（BPFO 及其谐波）只需在显著峰集合内即可认定机理成立。
    """
    env = np.abs(scipy.signal.hilbert(x))
    env = env - env.mean()
    spec = np.abs(np.fft.rfft(env * np.hanning(len(env))))
    freqs = np.fft.rfftfreq(len(x), 1.0 / fs)
    lo = int(np.searchsorted(freqs, 1.0))
    peaks, props = scipy.signal.find_peaks(
        spec[lo:], prominence=0.05 * float(np.max(spec[lo:])))
    order = np.argsort(props["prominences"])[::-1][:top_n]
    return [float(freqs[lo + i]) for i in peaks[order]]


def verify_envelope_peak(x: np.ndarray, fs: float, expected_hz: float,
                         tol: float = 0.005) -> tuple[bool, float]:
    """回检：包络谱峰值与理论特征频率偏差 ≤ tol（验收标准 1）。"""
    peak = envelope_spectrum_peak(x, fs)
    return abs(peak - expected_hz) / expected_hz <= tol, peak
