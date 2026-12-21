# -*- coding: utf-8 -*-
"""G0–G4 闸门：合成产物的分层验证。

与 noisecheck 的分工
------------------
noisecheck 的 6 项 VIB 检查只回答「不是垃圾数据」：非空、头部合法、
非全零、不削波、RMS 不太低、不漂移。它没有一项回答「像不像这台机器的
故障信号」。本模块补的就是这一层，且**逐通道**检查——noisecheck 只取
第一个通道（`vib.py` L93 `arr[:, 0]`），10 个测点里其余 9 个不受检。

分级
----
block  物理不可能或结构损坏，必须拒绝
warn   统计偏离容差带，打分不拒绝
info   仅记录，供人工判读

G0/G1 由 P1 提供；G2/G3/G4 由 P2 提供。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.signal

from .acquisition import Quantizer, fs_is_legal, infer_quantizer
from .interference import band_energy_ratio
from .models.electrical import ec_signature
from .models.machinery import (VS_FAULTS, line_dominance, mode_signature)
from .vib_source import ChannelBaseline

BLOCK, WARN, INFO = "block", "warn", "info"


@dataclass
class GateItem:
    code: str
    level: str
    passed: bool
    detail: str = ""
    metric: float | None = None
    threshold: float | None = None

    def to_dict(self) -> dict:
        d = {"code": self.code, "level": self.level, "passed": self.passed,
             "detail": self.detail}
        if self.metric is not None:
            d["metric"] = float(f"{self.metric:.6g}")
        if self.threshold is not None:
            d["threshold"] = float(f"{self.threshold:.6g}")
        return d


@dataclass
class GateResult:
    gate: str
    items: list[GateItem] = field(default_factory=list)

    @property
    def blocked(self) -> list[GateItem]:
        return [i for i in self.items if not i.passed and i.level == BLOCK]

    @property
    def warned(self) -> list[GateItem]:
        return [i for i in self.items if not i.passed and i.level == WARN]

    @property
    def passed(self) -> bool:
        """无 block 级失败即通过；warn 只记录。"""
        return not self.blocked

    def to_dict(self) -> dict:
        return {
            "gate": self.gate,
            "passed": self.passed,
            "n_items": len(self.items),
            "n_failed_block": len(self.blocked),
            "n_failed_warn": len(self.warned),
            "items": [i.to_dict() for i in self.items],
        }


def _ok(code: str, detail: str, level: str = INFO,
        metric: float | None = None, threshold: float | None = None) -> GateItem:
    return GateItem(code, level, True, detail, metric, threshold)


def _bad(code: str, detail: str, level: str = BLOCK,
         metric: float | None = None, threshold: float | None = None) -> GateItem:
    return GateItem(code, level, False, detail, metric, threshold)


# ================================================================ G0 结构
def gate_g0_structure(waves: dict[int, np.ndarray], fs_map: dict[int, float], *,
                      n_points: int | None = None,
                      ts_set: set[str] | None = None) -> GateResult:
    """编码与结构：通道存在、有限值、非全零、长度一致、采样率合法、ts 统一。"""
    g = GateResult("g0_structure")

    if not waves:
        g.items.append(_bad("G0_NO_CHANNEL", "没有任何通道"))
        return g
    g.items.append(_ok("G0_NO_CHANNEL", f"{len(waves)} 个通道"))

    for pid, x in waves.items():
        a = np.asarray(x, dtype=np.float64)
        if not np.all(np.isfinite(a)):
            n_bad = int((~np.isfinite(a)).sum())
            g.items.append(_bad(f"G0_NONFINITE[{pid}]", f"{n_bad} 个非有限值"))
        if a.size and float(np.max(np.abs(a))) == 0.0:
            g.items.append(_bad(f"G0_ZERO[{pid}]", "通道全零"))
        if a.size < 64:
            g.items.append(_bad(f"G0_TOO_SHORT[{pid}]", f"仅 {a.size} 点"))

    lens = {pid: int(np.asarray(x).size) for pid, x in waves.items()}
    distinct = sorted(set(lens.values()))
    if len(distinct) > 1:
        g.items.append(_bad("G0_LENGTH_MIXED",
                            f"各通道长度不一致：{sorted(set(lens.values()))}"))
    elif n_points is not None and distinct[0] != n_points:
        g.items.append(_bad("G0_LENGTH", f"{distinct[0]} 点，期望 {n_points}",
                            metric=float(distinct[0]), threshold=float(n_points)))
    else:
        g.items.append(_ok("G0_LENGTH", f"{distinct[0]} 点"))

    bad_fs = {pid: fs for pid, fs in fs_map.items()
              if not (np.isfinite(fs) and 0.0 < fs <= 1e6)}
    if bad_fs:
        g.items.append(_bad("G0_FS_ILLEGAL", f"采样率非法：{bad_fs}"))
    else:
        g.items.append(_ok("G0_FS_ILLEGAL", "全部采样率合法"))

    # 华能四档族只做 warn：CWRU 等外部标定源的 12 kHz / 48 kHz 不在四档内，
    # 这是「口径不同」而不是「数据错」，不应阻断
    off_family = {pid: fs for pid, fs in fs_map.items() if not fs_is_legal(fs)}
    if off_family:
        g.items.append(_bad("G0_FS_FAMILY",
                            f"不在华能四档内（外部口径）：{off_family}", WARN))
    else:
        g.items.append(_ok("G0_FS_FAMILY", "全部属于华能四档"))

    if ts_set is not None and len(ts_set) > 1:
        g.items.append(_bad("G0_TS_MIXED",
                            f"快照内 ts 不统一：{sorted(ts_set)}"))
    return g


# ================================================================ G1 采集链路
def gate_g1_acquisition(waves: dict[int, np.ndarray],
                        reference: dict[int, Quantizer], *,
                        tol_levels: float = 0.20,
                        max_bits_delta: int = 1,
                        clip_ratio_max: float = 0.01) -> GateResult:
    """逐通道反推量化器，与标定值比对。

    最关键的判别是 G1_NOT_QUANTIZED：若一段波形反推出的电平数接近样本数，
    说明它是连续浮点而不是 ADC 输出——真实数据不可能这样，直接 block。
    """
    g = GateResult("g1_acquisition")

    for pid, x in waves.items():
        a = np.asarray(x, dtype=np.float64)
        n = a.size
        if n < 2:
            continue
        q = infer_quantizer(a)

        # 1) 是否真的量化过：理想情况下 2^bits 远小于样本数
        if q.levels >= n:
            g.items.append(_bad(
                f"G1_NOT_QUANTIZED[{pid}]",
                f"反推 {q.levels} 电平 ≈ {n} 点，是连续浮点而非 ADC 输出",
                metric=float(q.levels), threshold=float(n)))
        else:
            g.items.append(_ok(f"G1_NOT_QUANTIZED[{pid}]",
                               f"{q.levels} 电平 / {n} 点"))

        ref = reference.get(pid)
        if ref is None:
            g.items.append(_ok(f"G1_NO_REF[{pid}]", "无标定参考，跳过比对", WARN))
            continue

        # 2) 位宽偏差：±1 bit 内可接受（反推本身有 ±0.5 bit 的取整误差）
        d = abs(q.bits - ref.bits)
        if d > max_bits_delta:
            g.items.append(_bad(
                f"G1_BITS[{pid}]", f"反推 {q.bits} bit，标定 {ref.bits} bit",
                metric=float(q.bits), threshold=float(ref.bits)))
        else:
            g.items.append(_ok(f"G1_BITS[{pid}]", f"{q.bits} bit ≈ 标定 {ref.bits} bit"))

        # 3) 电平数与台阶：相对误差超容差只 warn（反推受极端值影响）
        for name, got, want in (("G1_LEVELS", q.levels, ref.levels),
                                ("G1_STEP", q.step_v, ref.step_v)):
            if want <= 0:
                continue
            err = abs(got - want) / want
            if err > tol_levels:
                g.items.append(_bad(
                    f"{name}[{pid}]", f"{got:.6g} vs 标定 {want:.6g}（偏差 {err:.1%}）",
                    WARN, metric=float(got), threshold=float(want)))
            else:
                g.items.append(_ok(f"{name}[{pid}]", f"偏差 {err:.1%}"))

        # 4) 削波：落在满量程端点一个 LSB 内的样本占比。
        #    阈值不能用 0.1%：满量程若取 ±3σ，正态样本天然有 0.27% 在端点外，
        #    真正的 ADC 饱和表现为 5%–50%，两者相差一个数量级。
        step = q.step_v
        at_lo = np.isclose(a, q.lo_v, atol=0.5 * step, rtol=0.0)
        at_hi = np.isclose(a, q.hi_v, atol=0.5 * step, rtol=0.0)
        ratio = float((at_lo | at_hi).mean())
        if ratio > clip_ratio_max:
            g.items.append(_bad(
                f"G1_CLIP[{pid}]", f"端点饱和 {ratio:.2%}",
                metric=ratio, threshold=clip_ratio_max))
    return g


# ================================================================ G2 物理自洽
@dataclass
class PhysicsSpec:
    """G2 闸门需要的全部物理参数（与 TaskConfig 解耦，便于单测）。"""

    fs_hz: float
    shaft_rpm: float | None = None
    bearing: dict | None = None                 # n_balls/ball_d/pitch_d/contact_angle
    orders: dict[str, float] = field(default_factory=dict)   # 名称 → 阶次
    teeth: list[int] = field(default_factory=list)           # 各级齿数
    interference_hz: list[float] = field(default_factory=list)
    max_freq_hz: float | None = None            # 关心的最高频率
    # 机理层（2026-12）：位置决定调制结构，实测阶次与几何做交叉验证
    fault_location: str | None = None
    fault_hz: float | None = None               # 特征频率（已按阶次或几何解出）
    characteristic_order: float | None = None
    modulation_index: float = 0.0
    modulation_freq_hz: float = 0.0
    kurt_target: float | None = None
    # EC 族（2026-12）：与 B 族共用同一份 spec，只多几个字段。B 族任务上
    # 这些字段保持默认值，闸门走原来的分支，输出逐项不变。
    algorithm: str = "bearing_impact_response"
    ec_subtype: str | None = None
    dominance_1x: float | None = None
    bias_ratio: float = 0.0
    # 多模态族（2026-12）：与 B/EC 族共用同一份 spec，只多几个字段。
    fault_mode: str | None = None
    target_dominance: float | None = None
    gear_teeth: int | None = None
    blade_count: int | None = None
    sideband_order: float = 1.0
    whirl_order: float = 0.45
    channel_fault: str | None = None
    anomaly_target: float | None = None
    severity_tol: float = 0.35

    @classmethod
    def from_task(cls, task) -> "PhysicsSpec":
        op = getattr(task, "operating", None)
        br = getattr(task, "bearing", None)
        fa = getattr(task, "fault", None)
        ec = getattr(task, "ec", None)
        md = getattr(task, "mode", None)
        gd = getattr(task, "guards", None)
        bearing = None
        if br is not None:
            bearing = {
                "n_balls": br.n_balls,
                "ball_d": br.ball_diameter_mm,
                "pitch_d": br.pitch_diameter_mm,
                "contact_angle": br.contact_angle_deg,
            }
        return cls(
            fs_hz=float(op.sample_rate_hz) if op else 0.0,
            shaft_rpm=float(op.shaft_rpm) if op else None,
            bearing=bearing,
            fault_location=getattr(fa, "location", None) if fa else None,
            characteristic_order=(getattr(fa, "characteristic_order", None)
                                  if fa else None),
            algorithm=getattr(task, "algorithm", "bearing_impact_response"),
            ec_subtype=getattr(ec, "subtype", None) if ec else None,
            fault_mode=getattr(md, "mode", None) if md else None,
            target_dominance=(getattr(md, "target_dominance", None)
                              if md else None),
            gear_teeth=getattr(md, "gear_teeth", None) if md else None,
            blade_count=getattr(md, "blade_count", None) if md else None,
            sideband_order=float(getattr(md, "sideband_order", 1.0))
            if md else 1.0,
            whirl_order=float(getattr(md, "whirl_order", 0.45))
            if md else 0.45,
            channel_fault=getattr(md, "channel_fault", None) if md else None,
            anomaly_target=(getattr(md, "anomaly_target", None)
                            if md else None),
            severity_tol=float(getattr(gd, "tolerance", None) or 0.35)
            if gd is not None else 0.35,
        )


def _bearing_freqs(b: dict, rpm: float) -> dict[str, float]:
    """与 models/bearing.py 同口径的闭式解（此处独立实现，避免闸门依赖生成侧）。"""
    fr = rpm / 60.0
    n = float(b["n_balls"])
    r = (float(b["ball_d"]) / float(b["pitch_d"])) * np.cos(
        np.deg2rad(float(b["contact_angle"])))
    return {
        "bpfo": (n / 2.0) * fr * (1.0 - r),
        "bpfi": (n / 2.0) * fr * (1.0 + r),
        "bsf": (float(b["pitch_d"]) / (2.0 * float(b["ball_d"]))) * fr * (1.0 - r * r),
        "ftf": (fr / 2.0) * (1.0 - r),
    }


def gate_g2_selfconsistent(ps: PhysicsSpec) -> GateResult:
    """物理自洽：轴承闭式恒等式、齿数整数性、奈奎斯特覆盖、干扰解耦。

    这道闸不需要波形——纯参数校验，最便宜，应在生成前跑一遍。
    """
    g = GateResult("g2_selfconsistent")

    # 1) 轴承内部恒等：BPFO = n·FTF，BPFI = n·(fr − FTF)，n 必须正整数。
    #    恒等式降为 INFO（2026-12）：单方程 (n/2)(1−d/D)=order 约束不住 n 与 d/D
    #    的分离值，真实工况下几何未知，这条只能作为算术自检记录。真正有效的
    #    校验是下面的 G2_ORDER_MATCH：用实测阶次反验几何假设。
    if ps.bearing and ps.shaft_rpm:
        f = _bearing_freqs(ps.bearing, ps.shaft_rpm)
        n = float(ps.bearing["n_balls"])
        e1 = abs(f["bpfo"] - n * f["ftf"]) / max(f["bpfo"], 1e-12)
        e2 = abs(f["bpfi"] - n * (ps.shaft_rpm / 60.0 - f["ftf"])) / max(f["bpfi"], 1e-12)
        for code, err in (("G2_BEARING_BPFO", e1), ("G2_BEARING_BPFI", e2)):
            g.items.append(_ok(
                code, f"算术恒等残差 {err:.2e}（INFO：几何未知，不做阻断）",
                INFO, metric=err))
        if abs(n - round(n)) > 1e-9 or n < 3:
            g.items.append(_bad("G2_BEARING_N", f"滚珠数 {n} 非 ≥3 的正整数",
                                metric=n))
        else:
            g.items.append(_ok("G2_BEARING_N", f"n = {int(n)}"))

        # 阶次交叉验证：几何推出的阶次 vs 实测反解的阶次
        if ps.characteristic_order:
            loc = ps.fault_location or "outer_race"
            fr = ps.shaft_rpm / 60.0
            if loc == "inner_race":
                implied = f["bpfi"] / fr
            elif loc == "ball":
                implied = 2.0 * f["bsf"] / fr
            else:
                implied = f["bpfo"] / fr
            err = abs(ps.characteristic_order - implied) / implied
            lv = WARN if err > 0.01 else INFO
            item = (_bad if err > 0.01 else _ok)(
                "G2_ORDER_MATCH",
                f"实测 {ps.characteristic_order:g} 阶 vs 几何 {implied:.3f} 阶"
                f"（偏差 {err:.2%}）",
                lv, metric=float(ps.characteristic_order),
                threshold=float(implied))
            g.items.append(item)
    else:
        g.items.append(_ok("G2_BEARING_BPFO", "无轴承参数，跳过", INFO))

    # 2) 齿数必须是正整数（传动比由此导出，非整数意味着阶次表本身错了）
    for i, z in enumerate(ps.teeth):
        zi = float(z)
        if abs(zi - round(zi)) > 1e-9 or zi < 5:
            g.items.append(_bad(f"G2_TEETH[{i}]", f"齿数 {z} 非法"))
        else:
            g.items.append(_ok(f"G2_TEETH[{i}]", f"{int(zi)} 齿"))

    # 2b) 多模态参数合法性（GD/FP/LB/VS 的模态特有约束）
    if ps.fault_mode:
        if ps.fault_mode == "GD":
            z = ps.gear_teeth
            bad = (z is None or float(z) < 5
                   or abs(float(z) - round(float(z))) > 1e-9)
            g.items.append((_bad if bad else _ok)(
                "G2_MODE_GEAR_TEETH",
                f"GD 齿数 {z} 非法（需 ≥5 正整数）" if bad else f"GD 齿数 {int(z)}"))
        elif ps.fault_mode == "FP":
            b = ps.blade_count
            bad = b is None or int(b) < 2
            g.items.append((_bad if bad else _ok)(
                "G2_MODE_BLADE_COUNT",
                f"FP 叶片数 {b} 非法（需 ≥2）" if bad else f"FP 叶片数 {int(b)}"))
        elif ps.fault_mode == "LB":
            w = float(ps.whirl_order)
            bad = not (0.0 < w < 0.5)
            g.items.append((_bad if bad else _ok)(
                "G2_MODE_WHIRL",
                f"LB 涡动阶次 {w} 非法（需 0<w<0.5）" if bad
                else f"LB 涡动阶次 {w:.2f}"))
        if ps.fault_mode == "VS":
            cf = ps.channel_fault or "dc_offset"
            bad = cf not in VS_FAULTS
            g.items.append((_bad if bad else _ok)(
                "G2_MODE_CHANNEL_FAULT",
                f"VS 子类 {cf} 非法" if bad else f"VS 子类 {cf}"))
        if ps.fault_hz and ps.fs_hz:
            limit = 0.45 * ps.fs_hz
            bad = ps.fault_hz > limit
            g.items.append((_bad if bad else _ok)(
                "G2_MODE_PRIMARY",
                f"主特征频率 {ps.fault_hz:.1f}Hz > 0.45·fs={limit:.1f}Hz"
                if bad else f"{ps.fault_hz:.1f}Hz 在 0.45·fs 内",
                BLOCK if bad else INFO,
                metric=float(ps.fault_hz), threshold=float(limit)))

    # 3) 奈奎斯特覆盖：关心的最高频率必须 < 0.45·fs（抗混叠过渡带内）
    if ps.max_freq_hz and ps.fs_hz:
        limit = 0.45 * ps.fs_hz
        if ps.max_freq_hz > limit:
            g.items.append(_bad(
                "G2_NYQUIST",
                f"最高关心频率 {ps.max_freq_hz:.1f} Hz > 0.45·fs = {limit:.1f} Hz",
                metric=float(ps.max_freq_hz), threshold=float(limit)))
        else:
            g.items.append(_ok("G2_NYQUIST",
                               f"{ps.max_freq_hz:.1f} Hz 在 0.45·fs 内"))

    # 4) 干扰层与机械源解耦：电磁干扰不得落在任一机械源 0.5% 内，
    #    否则「干扰跟着转速漂」的假象无法与真实机理区分
    if ps.interference_hz and ps.orders and ps.shaft_rpm:
        fr = ps.shaft_rpm / 60.0
        mech = [o * fr for o in ps.orders.values()]
        for fc in ps.interference_hz:
            near = [f for f in mech if f > 0 and abs(fc - f) / f < 0.005]
            if near:
                g.items.append(_bad(
                    "G2_INTERFERENCE_COUPLED",
                    f"干扰 {fc:.2f} Hz 与机械源 {near} 重合 <0.5%",
                    WARN, metric=float(fc)))
            else:
                g.items.append(_ok("G2_INTERFERENCE_COUPLED",
                                   f"{fc:.2f} Hz 与机械源解耦"))
    return g


# ================================================================ G2 EC 签名
# EC 与 B 族的分界线（全部来自 GEN-EC-001 / MBR-EC-002 实测）：
#   峭度 2.92 / 2.95（高斯附近）｜主峰 = 1× 转频｜包络谱无轴承族｜
#   电气型无直流｜开关型直流偏置达 3.49σ
# 因此 EC 不能套用 G3 的轴承边带判据，而要看下面这三条。
EC_KURT_MAX = 6.0          # 超过即说明混入冲击，产物会被当成 BD
EC_DOM_ABS_TOL = 0.08      # 开关型「无转频载波」的绝对容忍
EC_BIAS_ABS_TOL = 0.35     # 电气型「无直流偏置」的绝对容忍


def gate_g2_ec_signature(waves: dict[int, np.ndarray],
                         fs_map: dict[int, float], ps: PhysicsSpec, *,
                         dom_tol: float = 0.35,
                         bias_tol: float = 0.60) -> GateResult:
    """EC 族机理签名自洽：峭度 / 1× 主导度 / 直流偏置比。

    这是「自洽检验」：验的是合成物是否符合声明的 EC 子模式，不依赖另一份
    真实波形。容差给得宽（相对 35%）：dominance 与 bias 的量测受窗泄漏、
    背景噪声与拍调制影响，实测与模型本就同量级而非同值。

    峭度是唯一 block 项：EC 的异常是结构性的（多了 1×、多了偏置），不是
    能量性的（冲击多强）。峭度一旦跑到 6 以上，说明产物退化成了冲击型，
    下游会把它当成 BD，这是功能性错误。
    """
    g = GateResult("g2_ec_signature")
    if not waves or not ps.ec_subtype:
        g.items.append(_ok("G2E_SKIPPED", "非 EC 任务或无波形，跳过", INFO))
        return g

    f_rot = float(ps.fault_hz or 0.0)
    for pid, x in waves.items():
        sig = ec_signature(x, fs_map[pid], f_rot)

        # 1) 峭度：EC 必须在高斯附近
        k = float(sig["kurt"])
        item = (_bad if k > EC_KURT_MAX else _ok)(
            f"G2E_KURT[{pid}]",
            f"峭度 {k:.2f}" + (f" > {EC_KURT_MAX:.1f}：出现冲击成分"
                            if k > EC_KURT_MAX else "（高斯附近，非冲击）"),
            BLOCK if k > EC_KURT_MAX else INFO,
            metric=k, threshold=EC_KURT_MAX)
        g.items.append(item)

        # 2) 1× 主导度：电气型用它承载严重度，开关型必须 ≈0
        got_d = float(sig["dominance_1x"])
        want_d = float(ps.dominance_1x or 0.0)
        if want_d <= 0.0:
            bad = got_d > EC_DOM_ABS_TOL
            g.items.append((_bad if bad else _ok)(
                f"G2E_DOMINANCE_1X[{pid}]",
                f"{got_d:.3f} vs 期望 ≈0（{ps.ec_subtype} 无转频载波）",
                WARN if bad else INFO, metric=got_d,
                threshold=EC_DOM_ABS_TOL))
        else:
            err = abs(got_d - want_d) / want_d
            bad = err > dom_tol
            g.items.append((_bad if bad else _ok)(
                f"G2E_DOMINANCE_1X[{pid}]",
                f"{got_d:.3f} vs 声明 {want_d:.3f}（偏差 {err:.1%}）",
                WARN if bad else INFO, metric=got_d, threshold=want_d))

        # 3) 直流偏置比：开关型用它承载严重度，电气型必须 ≈0
        got_b = float(sig["dc_ratio"])
        want_b = float(ps.bias_ratio or 0.0)
        if want_b <= 0.0:
            bad = got_b > EC_BIAS_ABS_TOL
            g.items.append((_bad if bad else _ok)(
                f"G2E_DC_RATIO[{pid}]",
                f"{got_b:.3f} vs 期望 ≈0（无直流偏置）",
                WARN if bad else INFO, metric=got_b,
                threshold=EC_BIAS_ABS_TOL))
        else:
            err = abs(got_b - want_b) / want_b
            bad = err > bias_tol
            g.items.append((_bad if bad else _ok)(
                f"G2E_DC_RATIO[{pid}]",
                f"{got_b:.3f} vs 声明 {want_b:.3f}σ（偏差 {err:.1%}）",
                WARN if bad else INFO, metric=got_b, threshold=want_b))

        # 4) 电磁带（45–105 Hz）能量占比：仅留痕。实测 GEN-EC-001 只有 0.93%，
        #    与「电气故障在 2× 工频出峰」的教科书预期相反，不做判据。
        g.items.append(_ok(
            f"G2E_EM_BAND[{pid}]",
            f"45–105Hz 能量占比 {float(sig['em_ratio']):.3%}"
            f"（实测 GEN-EC-001 = 0.93%，仅留痕）",
            INFO, metric=float(sig["em_ratio"])))
    return g


# ================================================================ G2 多模态签名
MODE_ULTRA_KURT_MAX = 10.0     # UB/LB 应为低峭度正弦族；超此值说明混入冲击


def gate_g2_mode_signature(waves: dict[int, np.ndarray],
                           fs_map: dict[int, float], ps: PhysicsSpec, *,
                           tol_dom: float | None = None,
                           kurt_max: float = MODE_ULTRA_KURT_MAX) -> GateResult:
    """多模态族机理签名自洽：主谱线主导度 / 边带 / 异常度量 + 模态排他约束。

    自洽检验：验的是合成物是否符合声明的故障模态，不依赖另一份真实波形。
    容差默认 ±35%（与 EC 同口径），可由 task.guards.tolerance 覆盖。

    每类模态的硬约束（block）与软偏差（warn）：
      UB  1× 主导；2×/1× ≤ 0.8；峭度 ≤ 10
      AL  2× 必须主导（2× ≥ 0.8×1×）
      BL  0.5× 亚谐波主导度 ≥ 0.05 且 ≥ 0.3×目标
      LB  油膜涡动频率主导；峭度 ≤ 10
      GD  啮合频率主峰 + 转频调制边带（m≥0.1 时边带≥0.02）
      FP  叶片通过频率主峰 + 转频调制边带（m≥0.1 时边带≥0.02）
      VS  异常度量命中；不得携带 1× 机械载波（主导度 > 0.3 即 block）
    """
    g = GateResult("g2_mode_signature")
    if not waves or not ps.fault_mode:
        g.items.append(_ok("G2M_SKIPPED", "非多模态任务或无波形，跳过", INFO))
        return g
    tol = float(ps.severity_tol if tol_dom is None else tol_dom)
    fr = float(ps.shaft_rpm or 0.0) / 60.0
    mode = ps.fault_mode

    for pid, x in waves.items():
        fs = fs_map[pid]
        sig = mode_signature(
            x, fs, mode=mode, fr_hz=fr, gear_teeth=ps.gear_teeth,
            blade_count=ps.blade_count, sideband_order=ps.sideband_order,
            whirl_order=ps.whirl_order, channel_fault=ps.channel_fault)
        lines = sig.get("lines") or {}
        got = float(sig["dominance_primary"])
        want = float(ps.target_dominance or 0.0)
        g.items.append(_ok(
            f"G2M_MODE[{pid}]",
            f"{mode}: primary={got:.3f} (want {want:.3f}), "
            f"sideband={sig['sideband_ratio']:.3f}, "
            f"anomaly={sig['anomaly']:.3g}, kurt={sig['kurt']:.2f}",
            INFO, metric=got, threshold=want))

        if mode == "VS":
            got_a = float(sig["anomaly"])
            want_a = float(ps.anomaly_target or 0.0)
            if want_a > 0.0 and got_a < 0.25 * want_a:
                g.items.append(_bad(
                    f"G2M_ANOMALY[{pid}]",
                    f"异常度量 {got_a:.3g} < 0.25×目标 {want_a:.3g}",
                    metric=got_a, threshold=want_a))
            elif want_a > 0.0:
                err = abs(got_a - want_a) / want_a
                bad = err > tol
                g.items.append((_bad if bad else _ok)(
                    f"G2M_ANOMALY[{pid}]",
                    f"{got_a:.3g} vs 声明 {want_a:.3g}（偏差 {err:.1%}）",
                    WARN if bad else INFO, metric=got_a, threshold=want_a))
            else:
                g.items.append(_ok(f"G2M_ANOMALY[{pid}]", "目标为 0，跳过"))
            if fr > 0.0:
                d1 = line_dominance(x, fs, fr)
                bad = d1 > 0.3
                g.items.append((_bad if bad else _ok)(
                    f"G2M_VS_CARRIER[{pid}]",
                    f"VS 不得带机械 1× 载波，实测主导度 {d1:.3f}",
                    BLOCK if bad else INFO, metric=d1, threshold=0.3))
            continue

        # 非 VS：主谱线存在性 + 偏差
        if mode == "BL":
            weak = got < 0.05 or (want > 0.0 and got < 0.3 * want)
        else:
            weak = got < 0.02 or (want > 0.0 and got < 0.2 * want)
        g.items.append((_bad if weak else _ok)(
            f"G2M_PRIMARY[{pid}]",
            f"主谱线主导度 {got:.3f} 过低（目标 {want:.3f}）" if weak
            else f"主谱线主导度 {got:.3f}",
            BLOCK if weak else INFO, metric=got, threshold=want))
        if want > 0.0:
            err = abs(got - want) / want
            bad = err > tol
            g.items.append((_bad if bad else _ok)(
                f"G2M_DOMINANCE[{pid}]",
                f"{got:.3f} vs 声明 {want:.3f}（偏差 {err:.1%}）",
                WARN if bad else INFO, metric=got, threshold=want))

        if mode == "UB":
            k = float(sig["kurt"])
            bad_k = k > kurt_max
            g.items.append((_bad if bad_k else _ok)(
                f"G2M_KURT[{pid}]",
                f"峭度 {k:.2f}" + (f" > {kurt_max:g}：出现冲击成分"
                                  if bad_k else "（低峭度谐波族）"),
                BLOCK if bad_k else INFO, metric=k, threshold=kurt_max))
            l1 = float(lines.get("1x", 0.0))
            l2 = float(lines.get("2x", 0.0))
            ratio = l2 / l1 if l1 > 0.0 else 0.0
            bad_r = ratio > 0.8
            g.items.append((_bad if bad_r else _ok)(
                f"G2M_UB_2X[{pid}]",
                f"2×/1× = {ratio:.2f}" + (" > 0.8：2× 过强，不像不平衡"
                                         if bad_r else ""),
                BLOCK if bad_r else INFO, metric=ratio, threshold=0.8))
        elif mode == "AL":
            l1 = float(lines.get("1x", 0.0))
            l2 = float(lines.get("2x", 0.0))
            bad = l2 < 0.8 * l1
            g.items.append((_bad if bad else _ok)(
                f"G2M_AL_2X[{pid}]",
                f"2× {l2:.3f} vs 0.8×1× {0.8 * l1:.3f}"
                + ("：2× 非主导" if bad else ""),
                BLOCK if bad else INFO, metric=l2, threshold=0.8 * l1))
        elif mode == "LB":
            k = float(sig["kurt"])
            bad_k = k > kurt_max
            g.items.append((_bad if bad_k else _ok)(
                f"G2M_KURT[{pid}]",
                f"峭度 {k:.2f}" + (f" > {kurt_max:g}：出现冲击成分"
                                  if bad_k else "（低峭度涡动族）"),
                BLOCK if bad_k else INFO, metric=k, threshold=kurt_max))
        elif mode in ("GD", "FP"):
            m = float(ps.modulation_index or 0.0)
            sb = float(sig["sideband_ratio"])
            if m >= 0.05:
                exp = max(m / 2.0, 1e-9)
                err = abs(sb - exp) / exp
                if m >= 0.1 and sb < 0.02:
                    g.items.append(_bad(
                        f"G2M_SIDEBAND[{pid}]",
                        f"调制深度 {m:.2f} 但边带比 {sb:.3f} < 0.02",
                        metric=sb, threshold=0.02))
                elif err > tol:
                    g.items.append(_bad(
                        f"G2M_SIDEBAND[{pid}]",
                        f"边带比 {sb:.3f} vs m/2={exp:.3f}（偏差 {err:.1%}）",
                        WARN, metric=sb, threshold=exp))
                else:
                    g.items.append(_ok(
                        f"G2M_SIDEBAND[{pid}]",
                        f"边带比 {sb:.3f} ≈ m/2={exp:.3f}",
                        INFO, metric=sb, threshold=exp))
            else:
                g.items.append(_ok(
                    f"G2M_SIDEBAND[{pid}]",
                    f"调制深度 {m:.2f} < 0.05，跳过边带检查"))
        elif mode not in ("UB", "AL", "BL", "LB", "GD", "FP"):
            g.items.append(_bad(
                f"G2M_UNKNOWN[{pid}]", f"未知模态 {mode!r}"))
    return g


# ================================================================ G3 单通道统计
def gate_g3_channel_stats(waves: dict[int, np.ndarray], fs_map: dict[int, float],
                          baseline: dict[int, ChannelBaseline], *,
                          tol_rms: float = 0.50, tol_p2p: float = 0.50,
                          dk: float = 3.0, dneg: float = 1.5) -> GateResult:
    """逐通道时域统计比对。全部 warn 级——合成本就该与真实有差异，
    这道闸的用途是定位「哪个测点偏得最多」，而不是判真假。"""
    g = GateResult("g3_channel_stats")
    if not baseline:
        g.items.append(_ok("G3_SKIPPED", "无基线，跳过", INFO))
        return g

    for pid, x in waves.items():
        b = baseline.get(pid)
        if b is None:
            g.items.append(_ok(f"G3_NO_BASELINE[{pid}]", "该测点无基线", INFO))
            continue
        from .vib_source import channel_stat
        s = channel_stat(pid, x, fs_map[pid])

        for name, got, want, tol in (
            ("G3_RMS", s.rms, b.rms, tol_rms),
            ("G3_P2P", s.p2p, b.p2p, tol_p2p),
        ):
            if want <= 0:
                continue
            err = abs(got - want) / want
            lv = WARN if err > tol else INFO
            item = (_bad if err > tol else _ok)(
                f"{name}[{pid}]", f"{got:.6g} vs 基线 {want:.6g}（{err:+.1%}）",
                lv, metric=float(got), threshold=float(want))
            g.items.append(item)

        d_k = abs(s.kurtosis - b.kurtosis)
        item = (_bad if d_k > dk else _ok)(
            f"G3_KURTOSIS[{pid}]",
            f"{s.kurtosis:.2f} vs 基线 {b.kurtosis:.2f}（Δ{d_k:+.2f}）",
            WARN if d_k > dk else INFO, metric=float(s.kurtosis),
            threshold=float(b.kurtosis))
        g.items.append(item)

        # 负正幅值比只在基线明显不对称的通道上比对（>2 说明有单向冲击）
        if b.neg_pos > 2.0:
            d_n = abs(s.neg_pos - b.neg_pos)
            item = (_bad if d_n > dneg else _ok)(
                f"G3_NEG_POS[{pid}]",
                f"{s.neg_pos:.2f} vs 基线 {b.neg_pos:.2f}（Δ{d_n:+.2f}）",
                WARN if d_n > dneg else INFO, metric=float(s.neg_pos),
                threshold=float(b.neg_pos))
            g.items.append(item)
    return g


# ================================================================ G3 机理自洽
def _envelope_spectrum(x: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(x, dtype=np.float64)
    env = np.abs(scipy.signal.hilbert(a - a.mean()))
    env = env - env.mean()
    spec = np.abs(np.fft.rfft(env * np.hanning(a.size)))
    return np.fft.rfftfreq(a.size, 1.0 / fs), spec


def sideband_ratio(x: np.ndarray, fs: float, f0: float,
                   fm: float) -> float:
    """包络谱在 f0±fm 处的幅值与 f0 主峰幅值之比（两侧取均值）。

    `fm` 为 0 时返回 0：外圈故障无调制源，不存在边带。
    """
    if f0 <= 0.0 or fm <= 0.0:
        return 0.0
    freqs, spec = _envelope_spectrum(x, fs)
    bin_hz = float(freqs[1]) if freqs.size > 1 else float(fs)

    tol0 = max(0.02 * f0, 2.0 * bin_hz)
    band0 = (freqs > f0 - tol0) & (freqs < f0 + tol0)
    if not band0.any():
        return 0.0
    a0 = float(spec[band0].max())
    if a0 <= 0.0:
        return 0.0

    vals = []
    for sgn in (+1, -1):
        fq = f0 + sgn * fm
        if fq <= 0.0:
            continue
        tol = max(0.02 * fq, 2.0 * bin_hz)
        b = (freqs > fq - tol) & (freqs < fq + tol)
        if b.any():
            vals.append(float(spec[b].max()) / a0)
    return float(np.mean(vals)) if vals else 0.0


def gate_g3_mechanism(waves: dict[int, np.ndarray], fs_map: dict[int, float],
                      ps: PhysicsSpec, *, sb_min: float = 0.10,
                      sb_max: float = 0.25,
                      kurt_tol: float = 2.0) -> GateResult:
    """机理自洽：调制边带与峭度档位是否与声明的故障位置一致。

    这是「自洽检验」而不是「与实测比对」——验的是合成物是否符合该位置的
    物理规律（内圈有 ±fr 边带、外圈没有），不依赖另一份真实波形。

    边带阈值取 10%/25%：工程上内圈故障包络谱边带幅值约主峰的 30%–50%，
    取 10% 为下限是给传递路径衰减留余地；外圈允许 25% 以内是给残余调制
    （微弱不平衡、载荷波动）留余地。
    """
    g = GateResult("g3_mechanism")
    loc = ps.fault_location
    if not loc or not ps.fault_hz:
        g.items.append(_ok("G3M_SKIPPED", "无故障位置或特征频率，跳过", INFO))
        return g
    fault_hz = float(ps.fault_hz)
    for pid, x in waves.items():
        fs = fs_map[pid]
        if fault_hz and fault_hz > 0:
            sb = sideband_ratio(x, fs, fault_hz, ps.modulation_freq_hz)
            if ps.modulation_index >= 0.05:
                lv = WARN if sb < sb_min else INFO
                item = (_bad if sb < sb_min else _ok)(
                    f"G3M_SIDEBAND[{pid}]",
                    f"{loc} 应有 ±{ps.modulation_freq_hz:.3f}Hz 边带，"
                    f"实测边带比 {sb:.3f}",
                    lv, metric=sb, threshold=sb_min)
            else:
                lv = WARN if sb > sb_max else INFO
                item = (_bad if sb > sb_max else _ok)(
                    f"G3M_SIDEBAND[{pid}]",
                    f"{loc} 不应有调制边带，实测边带比 {sb:.3f}",
                    lv, metric=sb, threshold=sb_max)
            g.items.append(item)

        if ps.kurt_target:
            from .vib_source import channel_stat
            k = channel_stat(pid, x, fs).kurtosis
            lo, hi = ps.kurt_target / kurt_tol, ps.kurt_target * kurt_tol
            lv = WARN if (k < lo or k > hi) else INFO
            item = (_bad if (k < lo or k > hi) else _ok)(
                f"G3M_KURT[{pid}]",
                f"峭度 {k:.2f} vs 目标档 {ps.kurt_target:.1f}（容许 {lo:.1f}–{hi:.1f}）",
                lv, metric=float(k), threshold=float(ps.kurt_target))
            g.items.append(item)
    return g


# ================================================================ G4 跨通道
def _top_peaks(x: np.ndarray, fs: float, n: int = 8,
               min_hz: float = 1.0) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    spec = np.abs(np.fft.rfft(a * np.hanning(a.size)))
    freqs = np.fft.rfftfreq(a.size, 1.0 / fs)
    lo = int(np.searchsorted(freqs, min_hz))
    seg = spec[lo:]
    if seg.size < 8 or not np.any(seg > 0):
        return np.array([])
    pk, props = scipy.signal.find_peaks(
        seg, prominence=0.10 * float(np.max(seg)))
    if pk.size == 0:
        return np.array([])
    order = np.argsort(props["prominences"])[::-1][:n]
    return freqs[lo:][pk[order]]


def gate_g4_cross_channel(waves: dict[int, np.ndarray], fs_map: dict[int, float],
                          *, grid_lo: float = 64.0, grid_hi: float = 110.0,
                          share_tol: float = 0.005,
                          spread_max: float = 0.85,
                          spread_min: float = 0.002) -> GateResult:
    """跨通道结构：同源共享谱峰、干扰能量占比分布。

    依据基线文档线索 2：934.5–935.8 Hz 在 4 个通道上同时存在，是「同源」
    的直接证据；线索 4：64–110 Hz 能量占比跨通道实测跨度 0003=0.069、
    0005=0.764（v1.1 口径），是「同一干扰源经不同传递函数」的特征。
    缺这两条，多通道合成等于把同一段波形抄 10 份。

    spread_max 取 0.85 而非理论上的 1.0：一个通道占比接近 0、另一个接近 1
    时，已不像同一干扰源经线性传递，而像两个独立源。
    """
    g = GateResult("g4_cross_channel")
    if len(waves) < 2:
        g.items.append(_ok("G4_SKIPPED", "单通道，跳过", INFO))
        return g

    # 1) 同源共享谱峰：一个峰若出现在 ≥3 个通道的 ±0.5% 内，计一次共享
    peaks = {pid: _top_peaks(x, fs_map[pid]) for pid, x in waves.items()}
    all_f = np.unique(np.concatenate([p for p in peaks.values() if p.size])
                      if any(p.size for p in peaks.values()) else np.array([0.0]))
    n_shared = 0
    for f in all_f:
        if f <= 0:
            continue
        hit = sum(1 for p in peaks.values()
                  if p.size and np.any(np.abs(p - f) / f <= share_tol))
        if hit >= 3:
            n_shared += 1
    if n_shared == 0:
        g.items.append(_bad("G4_SHARED_PEAK",
                            "无跨 ≥3 通道共享的谱峰，通道间不存在同源结构",
                            WARN, metric=0.0, threshold=3.0))
    else:
        g.items.append(_ok("G4_SHARED_PEAK", f"{n_shared} 个共享峰"))

    # 2) 干扰能量占比跨通道跨度：同一干扰源在不同测点占比不同，
    #    但若所有通道占比完全相同（跨度≈0），说明没有传递函数差异
    ratios = {pid: band_energy_ratio(x, fs_map[pid], grid_lo, grid_hi)
              for pid, x in waves.items()}
    vals = list(ratios.values())
    spread = float(max(vals) - min(vals))
    if spread > spread_max:
        g.items.append(_bad(
            "G4_GRID_SPREAD",
            f"{grid_lo:.0f}–{grid_hi:.0f} Hz 占比跨度 {spread:.2f} > {spread_max}",
            WARN, metric=spread, threshold=spread_max))
    elif spread < spread_min:
        g.items.append(_bad(
            "G4_GRID_SPREAD",
            f"各通道干扰占比几乎相同（跨度 {spread:.4f}），缺传递函数差异",
            WARN, metric=spread, threshold=spread_min))
    else:
        g.items.append(_ok("G4_GRID_SPREAD", f"跨度 {spread:.2f}"))
    return g


# ================================================================ 编排
def run_gates(*, waves: dict[int, np.ndarray], fs_map: dict[int, float],
              physics: PhysicsSpec | None = None,
              reference_quant: dict[int, Quantizer] | None = None,
              baseline: dict[int, ChannelBaseline] | None = None,
              n_points: int | None = None,
              ts_set: set[str] | None = None) -> list[GateResult]:
    """按可用输入逐闸执行；缺输入的闸返回 INFO 跳过，不阻塞。"""
    results = [gate_g0_structure(waves, fs_map, n_points=n_points, ts_set=ts_set)]
    if reference_quant:
        results.append(gate_g1_acquisition(waves, reference_quant))
    else:
        r = GateResult("g1_acquisition")
        r.items.append(_ok("G1_SKIPPED", "无量化标定，跳过", INFO))
        results.append(r)

    if physics is not None:
        results.append(gate_g2_selfconsistent(physics))
        if physics.algorithm == "ec_electrical_control":
            # EC 族没有轴承特征频率与边带结构，G3 机理闸无意义；
            # 换成本族的签名闸（峭度 / 1× 主导度 / 直流偏置比）。
            results.append(gate_g2_ec_signature(waves, fs_map, physics))
        elif physics.algorithm == "rotating_machinery_fault":
            # 多模态族：按故障模态查主谱线 / 边带 / 异常度量
            results.append(gate_g2_mode_signature(waves, fs_map, physics))
        elif waves and physics.fault_location and physics.fault_hz:
            # 机理自洽需要波形；只有位置与特征频率都声明了才有意义
            results.append(gate_g3_mechanism(waves, fs_map, physics))
    if baseline:
        results.append(gate_g3_channel_stats(waves, fs_map, baseline))
        results.append(gate_g4_cross_channel(waves, fs_map))
    return results


def summarize(results: list[GateResult]) -> dict:
    """汇总为可写 run.json 的一层结构。"""
    return {
        "passed": all(r.passed for r in results),
        "blocked_codes": [i.code for r in results for i in r.blocked],
        "warned_codes": [i.code for r in results for i in r.warned],
        "gates": {r.gate: r.to_dict() for r in results},
    }
