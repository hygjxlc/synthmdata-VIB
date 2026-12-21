# -*- coding: utf-8 -*-
"""G1 采集链路模型：工程值域 ADC 量化器与反向辨识。

为什么量化放在工程值层而不是落盘层
--------------------------------
`writeback.encode_waveform` 把头部 bit_width 硬编码为 16、工程值换算
SCALE=0.000305 也是常量；`noisecheck.checks.vib._parse` 又按
2^(bit_width-1)-1 归一化。若把头部改成真实位宽（如 11），归一化分母会
变成 1023，与数据实际量级错位，反而引入误判。

因此本模块在 float 域把值压到 2^bits 个电平上，落盘仍是 int16：
唯一值数、最小非零步长这些判别特征已经形成，而下游解析语义不变。

标定依据（华能 GBX-VX-003 实测）
-------------------------------
61 / 111 通道为精确 2048 电平（11 bit），其余通道 11.5–13.2 bit。
真实 61 通道 p2p=0.4938、最小步长 2.41e-4，两者比值 2048.5，与 2^11 吻合。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

# 华能两套采集体制的合法采样率（实测）
#   CMS 抽取体制（GBX-VX-003，floats 恒 32768）
#   原始波形体制（MBR-BD-002，floats 恒 131072，三档对应低/中/高频测点）
LEGAL_FS = (244.140625, 2441.40625, 4882.8125, 24414.0625,
            2560.0, 12800.0, 25600.0)
_FS_TOL = 1e-3          # 采样率比对相对容差


@dataclass(frozen=True)
class Quantizer:
    """一个通道的 ADC 模型。

    bits            有效位宽（4–24）
    full_scale_v    峰峰值满量程（工程值，与 p2p 同量纲）
    offset_v        零点偏置（真实数据未必以 0 为中心）
    dither_lsb      抖动幅度，以 LSB 为单位；0 表示理想的舍入量化
    """

    bits: int
    full_scale_v: float
    offset_v: float = 0.0
    dither_lsb: float = 0.0

    def __post_init__(self) -> None:
        if not 4 <= int(self.bits) <= 24:
            raise ValueError(f"bits 须在 4–24，实际 {self.bits}")
        if not self.full_scale_v > 0.0:
            raise ValueError(f"full_scale_v 须为正，实际 {self.full_scale_v}")
        if self.dither_lsb < 0.0:
            raise ValueError(f"dither_lsb 不能为负，实际 {self.dither_lsb}")

    # ---------------------------------------------------------------- 属性
    @property
    def levels(self) -> int:
        """可表示电平数 = 2^bits。"""
        return 1 << int(self.bits)

    @property
    def step_v(self) -> float:
        """量化台阶（LSB）。"""
        return self.full_scale_v / self.levels

    @property
    def lo_v(self) -> float:
        return self.offset_v - 0.5 * self.full_scale_v

    @property
    def hi_v(self) -> float:
        return self.offset_v + 0.5 * self.full_scale_v

    # ---------------------------------------------------------------- 量化
    def quantize(self, x: np.ndarray, rng: np.random.Generator | None = None,
                 ) -> np.ndarray:
        """舍入量化到 2^bits 个电平；超满量程先削波。

        dither_lsb > 0 时在量化前叠加零均值高斯抖动（等效于过采样抖动），
        可让量化噪声白化——真实采集链路若有抖动，谱底不会出现规律性台阶。
        """
        step = self.step_v
        y = np.asarray(x, dtype=np.float64)
        if self.dither_lsb > 0.0:
            g = rng if rng is not None else np.random.default_rng(0)
            y = y + g.normal(0.0, self.dither_lsb * step, y.shape)
        y = np.clip(y, self.lo_v, self.hi_v)
        return np.round((y - self.offset_v) / step) * step + self.offset_v

    def describe(self) -> dict:
        """诊断用快照（落 run.json 的 quality 段）。"""
        return {
            "bits": int(self.bits),
            "levels": self.levels,
            "step_v": float(f"{self.step_v:.10g}"),
            "full_scale_v": float(f"{self.full_scale_v:.10g}"),
            "offset_v": float(f"{self.offset_v:.10g}"),
            "dither_lsb": float(self.dither_lsb),
        }


# ---------------------------------------------------------------- 反向辨识
def infer_quantizer(x: np.ndarray) -> Quantizer:
    """从一段真实波形反推 ADC 参数。

    原理：相邻样本差分的最小非零值 = 一个量化台阶；p2p/step ≈ 电平数，
    取 log2 得位宽。这是无参数辨识，不需要设备台账。

    退化情形（全部样本相同、无穷小步长、纯浮点）按 16 bit 兜底，
    调用方应结合 G1 闸门的 G1_NOT_QUANTIZED 项判断输入是否本就未量化。
    """
    a = np.asarray(x, dtype=np.float64)
    a = a[np.isfinite(a)]
    if a.size < 2:
        raise ValueError("样本不足，无法辨识量化器")

    p2p = float(a.max() - a.min())
    if p2p <= 0.0:
        return Quantizer(bits=16, full_scale_v=1e-6, offset_v=float(a[0]))

    d = np.abs(np.diff(a))
    d = d[d > 0.0]
    if d.size == 0:
        return Quantizer(bits=16, full_scale_v=p2p,
                         offset_v=0.5 * float(a.max() + a.min()))

    step = float(np.min(d))
    levels = p2p / step
    bits = int(round(math.log2(max(levels, 2.0))))
    bits = min(max(bits, 4), 24)
    return Quantizer(
        bits=bits,
        full_scale_v=step * (1 << bits),
        offset_v=0.5 * float(a.max() + a.min()),
    )


def resolve_quantizer(spec, reference: np.ndarray) -> Quantizer:
    """把 AcqSpec 与参考波形合成一个可用的 Quantizer。

    优先级：显式指定 > 从参考波形反演。两者可混用——例如只指定 bits、
    让 full_scale 从真实数据来。
    """
    q = infer_quantizer(reference)
    bits = getattr(spec, "bits", None)
    fs = getattr(spec, "full_scale_v", None)
    if bits is not None:
        q = replace(q, bits=int(bits),
                    full_scale_v=q.step_v * (1 << int(bits)))
    if fs is not None:
        q = replace(q, full_scale_v=float(fs))
    dith = float(getattr(spec, "dither_lsb", 0.0) or 0.0)
    if dith:
        q = replace(q, dither_lsb=dith)
    return q


# ---------------------------------------------------------------- 一致性
def fs_is_legal(fs: float, tol: float = _FS_TOL) -> bool:
    """采样率是否落在华能四档之内（相对容差）。"""
    return any(abs(fs - g) / g <= tol for g in LEGAL_FS)


def nearest_legal_fs(fs: float) -> float:
    """取最近的合法采样率档位。"""
    return min(LEGAL_FS, key=lambda g: abs(fs - g))
