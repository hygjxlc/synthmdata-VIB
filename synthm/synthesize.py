"""生成：校准参数 + 故障参数 → 合成波形（B 族冲击响应模型）。

synth_fn(config, calib) -> waveform 是算法可替换接口（方案 §5.1 原则 3）：
换 GAN / 扩散等算法时五步流程、留痕、约束全部不动。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.signal

from .acquisition import resolve_quantizer

from .calibrate import CalibParams
from .interference import render as render_interference
from .models.bearing import (characteristic_frequencies, default_modulation,
                             modulation_frequency, synth_fault_waveform)
from .models.electrical import (apply_comm_hold, dominance_to_gain,
                                ec_signature, profile as ec_profile,
                                severity_params as ec_severity,
                                synth_ec_waveform)
from .models.machinery import (apply_channel_fault, line_dominance,
                               mode_primary_hz, mode_signature,
                               severity_params as mode_severity,
                               synth_mode_waveform)
from .task import TaskConfig

# 严重度分档 → 信噪比。锚点取自 MBR-BD-002 的 480 条实测峭度分布，
# 并用「同一标定源 + 同一 seed」扫 snr→峭度曲线逐档校对：
#   snr=-18 → 峭度 3.07   snr=-12 → 4.14   snr=-9 → 7.08
#   snr=-3  → 39.42      snr=0   → 84.69  snr=12 → 293.14（已接近饱和）
# 实测分位：P50=3.25 / P75=5.39 / P90=39.11 / P100=1755.50
SEVERITY_SNR_DB = {
    "healthy": -17.0,   # 对应峭度 ≈ 3.1（实测 P50=3.25）
    "light": -11.0,     # 对应峭度 ≈ 4.9（实测 P75=5.39）
    "moderate": -3.0,   # 对应峭度 ≈ 39.4（实测 P90=39.11）
    "severe": 12.0,     # 对应峭度 ≈ 293（实测极值 1755 不可达，见下）
}

# 同上分档 → 目标峭度（供闸门校验合成物是否落在该档）。
# severe 档保留实测目标 800：本模型的峭度在 snr≥9 后饱和于 ≈325，因为每个
# 周期都无条件产生一个冲击。实测 1755 的成因是「间歇性冲击」（只在部分转数
# 进入载荷区时撞击），当前模型未实现，闸门会如实报 warn 而不掩盖。
SEVERITY_KURT = {
    "healthy": 3.25,
    "light": 5.39,
    "moderate": 39.11,
    "severe": 800.0,
}


def fault_frequency(task: TaskConfig) -> float:
    """按故障位置取特征频率；ball 用球缺陷冲击重复率 2×BSF。

    `fault.characteristic_order` 给定时直接乘转频：单方程
    (n/2)(1−d/D)=order 无法分离 n 与 d/D，但合成只需要频率，不需要分离值。
    EC 族没有轴承特征频率，这里的「特征频率」就是 1× 转频（载波）。
    """
    if is_mode(task):
        ms = task.mode
        return mode_primary_hz(
            ms.mode, float(task.operating.shaft_rpm) / 60.0,
            gear_teeth=ms.gear_teeth, blade_count=ms.blade_count,
            whirl_order=ms.whirl_order)
    if is_ec(task):
        return ec_rotation_hz(task)
    fo = task.fault.characteristic_order
    if fo is not None:
        return float(fo) * task.operating.shaft_rpm / 60.0
    f = characteristic_frequencies(
        task.bearing.n_balls, task.bearing.ball_diameter_mm,
        task.bearing.pitch_diameter_mm, task.bearing.contact_angle_deg,
        task.operating.shaft_rpm)
    if task.fault.location == "outer_race":
        return f["bpfo"]
    if task.fault.location == "inner_race":
        return f["bpfi"]
    return 2.0 * f["bsf"]


@dataclass
class Mechanism:
    """本次生成采用的机理参数（生成、闸门、留痕三方共用同一份）。"""

    fault_hz: float
    modulation_index: float
    modulation_freq_hz: float
    snr_db: float
    kurt_target: float | None = None
    # EC 族（2026-12）：与 B 族共用同一份 Mechanism，只多几个字段，
    # 保证闸门/归档的下游代码无需分支。
    algorithm: str = "bearing_impact_response"
    ec_subtype: str | None = None
    dominance_1x: float | None = None
    bias_ratio: float | None = None
    beat_hz: float = 0.0
    hold_frac: float = 0.0
    rotation_hz: float = 0.0
    # 多故障模态族（2026-12）：与 B/EC 族共用同一份 Mechanism，只多几个字段
    fault_mode: str | None = None
    gear_teeth: int | None = None
    blade_count: int | None = None
    channel_fault: str | None = None
    target_dominance: float | None = None
    anomaly_target: float | None = None
    whirl_order: float = 0.45
    sideband_order: float = 1.0

    def to_dict(self) -> dict:
        d = {
            "fault_hz": float(f"{self.fault_hz:.6g}"),
            "modulation_index": self.modulation_index,
            "modulation_freq_hz": float(f"{self.modulation_freq_hz:.6g}"),
            "snr_db": self.snr_db,
            "kurt_target": self.kurt_target,
        }
        # EC 字段只在 EC 任务上出现：BD 的 run.json 保持逐字节不变
        if self.ec_subtype is not None:
            d.update({
                "algorithm": self.algorithm,
                "ec_subtype": self.ec_subtype,
                "dominance_1x": self.dominance_1x,
                "bias_ratio": self.bias_ratio,
                "beat_hz": self.beat_hz,
                "hold_frac": self.hold_frac,
                "rotation_hz": float(f"{self.rotation_hz:.6g}"),
            })
        # 多模态字段只在模态任务上出现：BD/EC 的 run.json 保持逐字节不变
        if self.fault_mode is not None:
            d.update({
                "algorithm": self.algorithm,
                "fault_mode": self.fault_mode,
                "gear_teeth": self.gear_teeth,
                "blade_count": self.blade_count,
                "channel_fault": self.channel_fault,
                "target_dominance": self.target_dominance,
                "anomaly_target": self.anomaly_target,
                "sideband_order": self.sideband_order,
                "whirl_order": self.whirl_order,
            })
        return d


def is_ec(task: TaskConfig) -> bool:
    return task.algorithm == "ec_electrical_control"


def is_mode(task: TaskConfig) -> bool:
    return task.algorithm == "rotating_machinery_fault"


def ec_rotation_hz(task: TaskConfig) -> float:
    """EC 的载波频率。switch 型可以是 0（停机态），electrical 型取实测转速。"""
    ec = task.ec
    rpm = ec.rotation_rpm if ec and ec.rotation_rpm is not None \
        else task.operating.shaft_rpm
    return float(max(rpm, 0.0)) / 60.0


def _resolve_ec_mechanism(task: TaskConfig) -> Mechanism:
    """EC 族的机理归结：子模式画像 + 严重度档 + 任务级覆盖。"""
    ec = task.ec
    assert ec is not None
    prof = ec_profile(ec.subtype)
    band = task.fault.severity_band
    dom_band, bias_band = ec_severity(band or "healthy", ec.subtype)
    dominance = ec.dominance if ec.dominance is not None else dom_band
    bias_ratio = ec.bias_ratio if ec.bias_ratio is not None else bias_band
    beat_hz = ec.beat_hz if ec.beat_hz is not None else prof["beat_hz"]
    hold_frac = ec.hold_frac if ec.hold_frac is not None else prof["hold_frac"]
    f_rot = ec_rotation_hz(task)
    return Mechanism(
        fault_hz=f_rot,
        modulation_index=0.0,
        modulation_freq_hz=beat_hz,
        snr_db=task.synthesis.snr_db,
        kurt_target=None,
        algorithm="ec_electrical_control",
        ec_subtype=ec.subtype,
        dominance_1x=float(dominance),
        bias_ratio=float(bias_ratio),
        beat_hz=float(beat_hz),
        hold_frac=float(hold_frac),
        rotation_hz=f_rot,
    )


def _resolve_mode_mechanism(task: TaskConfig, guards=None) -> Mechanism:
    """多模态族的机理归结：模态严重度表 + 任务级/守卫覆盖。"""
    ms = task.mode
    assert ms is not None
    fr = float(task.operating.shaft_rpm) / 60.0
    chn = ms.channel_fault or "dc_offset"
    band = task.fault.severity_band or "healthy"
    sev = mode_severity(band, ms.mode, chn)
    if guards is not None:
        target_obj = float(guards.target)
        mod = float(guards.modulation_index)
        snr = float(guards.snr_db)
    else:
        if ms.mode == "VS":
            target_obj = (float(ms.anomaly_target)
                          if ms.anomaly_target is not None
                          else float(sev.get("anomaly", 0.0)))
        else:
            target_obj = (float(ms.target_dominance)
                          if ms.target_dominance is not None
                          else float(sev.get("dominance", 0.0)))
        mod = (float(ms.modulation_index)
               if ms.modulation_index is not None
               else float(sev.get("modulation_index", 0.0)))
        snr = float(task.synthesis.snr_db)
    fault_hz = mode_primary_hz(ms.mode, fr, gear_teeth=ms.gear_teeth,
                               blade_count=ms.blade_count,
                               whirl_order=ms.whirl_order)
    mod_freq = fr * ms.sideband_order if ms.mode in ("GD", "FP") else 0.0
    return Mechanism(
        fault_hz=float(fault_hz),
        modulation_index=float(mod),
        modulation_freq_hz=float(mod_freq),
        snr_db=float(snr),
        kurt_target=None,
        algorithm="rotating_machinery_fault",
        fault_mode=ms.mode,
        gear_teeth=ms.gear_teeth,
        blade_count=ms.blade_count,
        channel_fault=(chn if ms.mode == "VS" else None),
        target_dominance=(0.0 if ms.mode == "VS" else target_obj),
        anomaly_target=(target_obj if ms.mode == "VS" else 0.0),
        whirl_order=float(ms.whirl_order),
        sideband_order=float(ms.sideband_order),
    )


def resolve_mechanism(task: TaskConfig, guards=None) -> Mechanism:
    """把 task 上的位置/模态/严重度/阶次归结为一组可直接使用的机理参数。"""
    if is_mode(task):
        return _resolve_mode_mechanism(task, guards=guards)
    if is_ec(task):
        return _resolve_ec_mechanism(task)
    geo = characteristic_frequencies(
        task.bearing.n_balls, task.bearing.ball_diameter_mm,
        task.bearing.pitch_diameter_mm, task.bearing.contact_angle_deg,
        task.operating.shaft_rpm)
    band = task.fault.severity_band
    return Mechanism(
        fault_hz=fault_frequency(task),
        modulation_index=default_modulation(task.fault.location,
                                           task.fault.modulation_index),
        modulation_freq_hz=modulation_frequency(
            task.fault.location, task.operating.shaft_rpm, geo),
        snr_db=SEVERITY_SNR_DB.get(band, task.synthesis.snr_db) if band
        else task.synthesis.snr_db,
        kurt_target=SEVERITY_KURT.get(band) if band else None,
    )


def _synth_ec(task: TaskConfig, calib: CalibParams, mech: Mechanism,
              n: int, fs: float) -> np.ndarray:
    """EC 族合成：谐波载波（按 dominance 定信噪比）+ 直流偏置
    + 通讯保持（仅 comm）+ 背景噪声 → 总量对齐标定 → int16 护栏。

    与 B 族的关键区别：没有冲击、没有共振带、没有 jitter。EC 的异常是
    「结构性的」（多了 1×、多了偏置），不是「能量性的」（冲击多强），
    因此能量对齐照旧、但陡度（峭度）不会被抬高。
    """
    s = task.synthesis
    rng = np.random.RandomState(s.seed + 1)
    noise = rng.normal(0.0, calib.background_sigma, n)
    noise_rms = float(np.sqrt(np.mean(noise ** 2)))

    prof = ec_profile(mech.ec_subtype or "electrical")
    unit = synth_ec_waveform(
        subtype=mech.ec_subtype or "electrical",
        f_rot_hz=mech.rotation_hz, fs=fs, n_samples=n, seed=s.seed,
        dominance=mech.dominance_1x or 0.0,
        harmonics=s.harmonics, beat_hz=mech.beat_hz,
        beat_index=prof["beat_index"])
    c1 = _ec_c1(s.harmonics)
    gain = dominance_to_gain(mech.dominance_1x or 0.0, c1)
    waveform = unit * (noise_rms * gain) + noise
    # 直流偏置：开关型异常的全部内容（实测 MBR-EC-002 = 3.49σ）
    waveform = waveform + float(mech.bias_ratio or 0.0) * noise_rms

    if task.interference.enabled:
        t = np.arange(n, dtype=np.float64) / fs
        waveform = waveform + render_interference(
            task.interference, t, fs, rng=np.random.default_rng(s.seed + 3))

    if (mech.hold_frac or 0.0) > 0.0:
        waveform = apply_comm_hold(waveform, fs, seed=s.seed + 4,
                                   hold_frac=float(mech.hold_frac))

    waveform *= calib.overall_rms / (float(np.sqrt(np.mean(waveform ** 2))) + 1e-12)
    peak = float(np.max(np.abs(waveform)))
    if peak > 9.0:
        waveform *= 9.0 / peak
    if task.acquisition.enabled:
        q = resolve_quantizer(task.acquisition, calib.reference)
        waveform = q.quantize(waveform, rng=np.random.default_rng(s.seed + 2))
    return waveform


def _ec_c1(harmonics: int) -> float:
    """单位 RMS 归一化后的 1× 系数，与 electrical._unit_rms_tone 同口径。

    Σ c_k²/2 是归一化前的均方，所以 c1 = w[0] / √(Σc²/2)。
    """
    from .models.electrical import _HARMONIC_WEIGHTS
    w = _HARMONIC_WEIGHTS[:max(1, min(harmonics, len(_HARMONIC_WEIGHTS)))]
    ms = float(sum(ck * ck for ck in w) / 2.0)
    return float(w[0]) / float(np.sqrt(max(ms, 1e-12)))


def _synth_mode(task: TaskConfig, calib: CalibParams, mech: Mechanism,
                n: int, fs: float, guards=None) -> np.ndarray:
    """多模态族合成：单位 RMS 机理分量（按目标主导度反解增益）
    + 背景注入 + 干扰层 + （VS）通道故障后处理 → 总量对齐 → int16 护栏 → G1。

    与 EC 族同一链路：异常是结构性的（主谱线/边带/模态），能量对齐照旧；
    VS 的异常是通道故障，直接作用在已成形波形上，度量不受能量对齐影响。
    """
    s = task.synthesis
    rng = np.random.RandomState(s.seed + 1)
    noise = rng.normal(0.0, calib.background_sigma, n)
    noise_rms = float(np.sqrt(np.mean(noise ** 2)))
    fr = float(task.operating.shaft_rpm) / 60.0
    mode = mech.fault_mode
    if mode == "VS":
        waveform = noise.copy()
    else:
        unit = synth_mode_waveform(
            mode=mode, fr_hz=fr, fs=fs, n_samples=n, seed=s.seed,
            resonance_hz=calib.resonance_hz, gear_teeth=mech.gear_teeth,
            blade_count=mech.blade_count, sideband_order=mech.sideband_order,
            whirl_order=mech.whirl_order,
            modulation_index=mech.modulation_index)
        c1 = line_dominance(unit, fs, mech.fault_hz)
        c1 = c1 if c1 > 1e-6 else 1.0
        gain = dominance_to_gain(float(mech.target_dominance or 0.0), c1)
        waveform = unit * (noise_rms * gain) + noise

    if task.interference.enabled:
        t = np.arange(n, dtype=np.float64) / fs
        waveform = waveform + render_interference(
            task.interference, t, fs, rng=np.random.default_rng(s.seed + 3))

    if mode == "VS":
        waveform = apply_channel_fault(
            waveform, fs, s.seed + 4, mech.channel_fault or "dc_offset",
            float(mech.anomaly_target or 0.0))

    waveform *= calib.overall_rms / (float(np.sqrt(np.mean(waveform ** 2))) + 1e-12)
    peak = float(np.max(np.abs(waveform)))
    if peak > 9.0:
        waveform *= 9.0 / peak
    if task.acquisition.enabled:
        q = resolve_quantizer(task.acquisition, calib.reference)
        waveform = q.quantize(waveform, rng=np.random.default_rng(s.seed + 2))
    return waveform


def verify_mode_signature(x: np.ndarray, fs: float, task: TaskConfig,
                          mech: Mechanism, tol: float = 0.35) -> tuple[bool, str]:
    """模态签名回检：合成物的主导度/异常度量是否命中声明目标（±tol）。"""
    fr = float(task.operating.shaft_rpm) / 60.0
    sig = mode_signature(
        x, fs, mode=mech.fault_mode or "UB", fr_hz=fr,
        gear_teeth=mech.gear_teeth, blade_count=mech.blade_count,
        sideband_order=mech.sideband_order, whirl_order=mech.whirl_order,
        channel_fault=mech.channel_fault)
    if mech.fault_mode == "VS":
        got = float(sig["anomaly"])
        want = float(mech.anomaly_target or 0.0)
        ok = want <= 0.0 or abs(got - want) / want <= tol
        return ok, f"{mech.channel_fault} anomaly={got:.3g} vs {want:.3g}"
    got = float(sig["dominance_primary"])
    want = float(mech.target_dominance or 0.0)
    ok = want <= 0.0 or abs(got - want) / want <= tol
    detail = f"primary={got:.3f} vs {want:.3f}"
    if mech.fault_mode in ("GD", "FP"):
        detail += f", sideband={sig['sideband_ratio']:.3f}"
    return ok, detail


def synth_fn(task: TaskConfig, calib: CalibParams, guards=None) -> np.ndarray:
    """合成：冲击序列（标定共振带）+ 背景注入（标定背景 sigma 直接注入，
    信号按 snr_db 相对背景缩放）+ G2 干扰层 → 总 RMS 对齐标定 overall_rms
    → int16 安全护栏（峰值 ≤ 满量程 9.994 的 90%）→ G1 采集链路量化。

    注：不能做「峰值对齐标定 amp_range」——noisecheck VIB_LOW_RMS 按
    归一化满量程判 RMS（rms_floor=0.01 ≈ 物理 0.1），峰值对齐会压缩背景。
    标定 amp_range 仅作物理参考，分布匹配由 dist_alignment 负责。

    量化必须放在最后一步：任何后续加减都会抹平量化台阶，G1 判别性失效。
    """
    fs = task.operating.sample_rate_hz
    n = int(fs * task.operating.duration_s)
    s = task.synthesis
    mech = resolve_mechanism(task, guards=guards)
    if is_mode(task):
        return _synth_mode(task, calib, mech, n, float(fs), guards=guards)
    if is_ec(task):
        return _synth_ec(task, calib, mech, n, float(fs))
    signal = synth_fault_waveform(mech.fault_hz, calib.resonance_hz,
                                  fs, n, seed=s.seed, jitter_pct=s.jitter_pct,
                                  harmonics=s.harmonics,
                                  modulation_index=mech.modulation_index,
                                  modulation_freq_hz=mech.modulation_freq_hz)
    rng = np.random.RandomState(s.seed + 1)
    noise = rng.normal(0.0, calib.background_sigma, n)
    noise_rms = float(np.sqrt(np.mean(noise ** 2)))
    sig_rms = float(np.sqrt(np.mean(signal ** 2)))
    # 背景保持标定水平（物理闸门 VIB_LOW_RMS 底线），信号相对背景按 SNR 缩放
    signal *= noise_rms * (10.0 ** (mech.snr_db / 20.0)) / (sig_rms + 1e-12)
    waveform = signal + noise
    # G2：工频干扰层。不读转速、不读阶次——电磁干扰与机械转速解耦是
    # 物理事实，若让它跟着转速漂，就会造出真实设备上不存在的信号。
    if task.interference.enabled:
        t = np.arange(n, dtype=np.float64) / fs
        waveform = waveform + render_interference(
            task.interference, t, fs, rng=np.random.default_rng(s.seed + 3))
    # 总能量对齐标定（真实 X118 rms=0.139 → noisecheck 语义 0.0139 > 0.01）
    waveform *= calib.overall_rms / (float(np.sqrt(np.mean(waveform ** 2))) + 1e-12)
    # int16 满量程物理值 = 32767 * 0.000305 ≈ 9.994；护栏 90% 防削波
    peak = float(np.max(np.abs(waveform)))
    if peak > 9.0:
        waveform *= 9.0 / peak
    # G1：采集链路量化。在工程值层形成 2^bits 个电平，落盘仍是 int16——
    # 唯一值数与最小步长这些判别特征已形成，而 noisecheck 的归一化语义不变。
    if task.acquisition.enabled:
        q = resolve_quantizer(task.acquisition, calib.reference)
        waveform = q.quantize(waveform, rng=np.random.default_rng(s.seed + 2))
    return waveform


def resolve_task_quantizer(task: TaskConfig, calib: CalibParams):
    """按任务规格解析出本次生成实际使用的量化器（供闸门与留痕复用）。"""
    return resolve_quantizer(task.acquisition, calib.reference)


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
                         tol: float = 0.005,
                         rel_min: float = 0.5) -> tuple[bool, float]:
    """回检：包络谱在理论特征频率处是否为**显著峰**。

    不要求它是全局最强峰。周期冲击串的理想包络谱各次谐波等幅，实测
    MBR-BD-002 测点 21 的 1×/2× = 0.850/1.000（2× 反而更强）；若强制
    要求 argmax 落在 f0，会把正确的合成物判为失败。

    判据改为两条：① f0 邻域局部最大值 ≥ rel_min × 全局最大；
    ② f0 邻域确实存在局部极大点（防止凹陷处被误认为峰）。
    """
    env = np.abs(scipy.signal.hilbert(np.asarray(x, dtype=np.float64)))
    env = env - env.mean()
    spec = np.abs(np.fft.rfft(env * np.hanning(len(env))))
    freqs = np.fft.rfftfreq(len(x), 1.0 / fs)
    lo = int(np.searchsorted(freqs, 1.0))
    seg = spec[lo:]
    if seg.size < 4 or not np.any(seg > 0):
        return False, 0.0
    gmax = float(seg.max())

    band = np.abs(freqs - expected_hz) <= tol * expected_hz
    band[:lo] = False
    if not band.any():
        return False, 0.0
    idx = np.flatnonzero(band)
    j = idx[int(np.argmax(spec[idx]))]
    peak = float(freqs[j])

    if spec[j] < rel_min * gmax:
        return False, peak
    is_local_max = ((j == 0 or spec[j] >= spec[j - 1])
                    and (j == spec.size - 1 or spec[j] >= spec[j + 1]))
    return bool(is_local_max), peak
