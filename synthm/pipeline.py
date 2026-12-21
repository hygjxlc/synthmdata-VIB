"""五步编排：①规则注入→②标定+生成→③后验→④标志评分→⑤归档，失败即停。

失败策略（规格 §三.2）：任一环节不过 → 任务终止 + 拒样原因写 run.json；
波形已生成时归档 status=failed 留痕（丢弃+留痕，不做回流重生成）。
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from . import adequacy
from . import archive as arch
from . import gates as gate
from . import guards as guards_mod
from . import validate
from .calibrate import calibrate
from .models.electrical import ec_signature
from .synthesize import (fault_frequency, is_ec, is_mode,
                         resolve_task_quantizer, resolve_mechanism, synth_fn,
                         verify_envelope_peak, verify_mode_signature)
from .task import TaskConfig, load_task
from .writeback import VIB_FDL, roundtrip_check, write_bin

_ROOT = Path(__file__).resolve().parents[1]


class SynthmError(RuntimeError):
    """合成任务失败（失败即停 + 拒样留痕）。"""


def _anchor_ms(task: TaskConfig) -> int:
    """确定性时间戳：task_id 日期（yyyymmdd）UTC 零点 → ms。

    支撑验收 3（同 seed 两次运行产物逐字节一致）——.bin 头部的
    start_time_ms 必须确定，不能用墙钟。
    """
    ymd = task.task_id.split("-")[2]  # 20260916
    dt = datetime.strptime(ymd, "%Y%m%d").replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def _audit_dir(task: TaskConfig) -> Path:
    return _ROOT / task.output.root / task.task_id / "audit"


def _validation_dir(task: TaskConfig) -> Path:
    return _audit_dir(task) / "validation"


def _local_gates(task: TaskConfig, calib, waveform,
                 mech=None, guards=None) -> tuple[dict, str]:
    """G0 结构 + G1 采集链路 + G2 物理自洽 + G3 机理自洽；给了 baseline 则加 G3/G4。

    G3/G4 需要一组真实测点的统计与跨通道结构，单通道任务下 G4 会自动
    跳过（`G4_SKIPPED`），不会误判。
    """
    fs = float(task.operating.sample_rate_hz)
    physics = gate.PhysicsSpec.from_task(task)
    if guards is not None:
        physics.severity_tol = float(guards.tolerance)
    if is_mode(task) and mech is not None and mech.fault_mode is not None:
        # 多模态：关心的最高频率 = max(主谱线×1.05, 3×fr, 标定共振带)
        fr = float(task.operating.shaft_rpm) / 60.0
        physics.max_freq_hz = max(mech.fault_hz * 1.05, 3.0 * fr,
                                  float(calib.resonance_hz))
    else:
        # 关心的最高频率：3 阶特征频率与标定共振带取大者
        physics.max_freq_hz = max(3.0 * fault_frequency(task),
                                  float(calib.resonance_hz))
    if mech is not None:
        physics.fault_hz = mech.fault_hz
        physics.modulation_index = mech.modulation_index
        physics.modulation_freq_hz = mech.modulation_freq_hz
        physics.kurt_target = mech.kurt_target
        # EC 族：签名闸要靠声明的两个标尺比对，BD 上恒为 None/0 不参与
        physics.dominance_1x = mech.dominance_1x
        physics.bias_ratio = float(mech.bias_ratio or 0.0)
        # 多模态族：把守卫解析后的实际标尺写回 physics，避免 task.mode
        # 未显式声明 target_dominance/anomaly_target 时闸门跳过偏差校验
        if mech.fault_mode is not None:
            physics.target_dominance = mech.target_dominance
            physics.anomaly_target = mech.anomaly_target
            physics.sideband_order = mech.sideband_order
            physics.whirl_order = mech.whirl_order
    ref_q = {}
    if task.acquisition.enabled:
        ref_q = {0: resolve_task_quantizer(task, calib)}
    baseline = None
    if task.baseline is not None:
        from .vib_source import load_baseline
        baseline = load_baseline(_ROOT / task.baseline.features_json,
                                 task.baseline.stem)
    results = gate.run_gates(
        waves={0: waveform}, fs_map={0: fs}, physics=physics,
        reference_quant=ref_q, baseline=baseline,
        n_points=int(fs * task.operating.duration_s))
    summary = gate.summarize(results)
    if not summary["passed"]:
        raise SynthmError(f"闸门未过：{summary['blocked_codes']}")
    n_warn = len(summary["warned_codes"])
    return summary, (f"ok (warn={n_warn})" if n_warn else "ok")


def run(task_path: str | Path) -> dict:
    """执行一个 task.yaml：返回 {status, steps, reject_reason, artifacts}。

    失败即停：标定/包络谱回检/roundtrip/后验任一步不过 → 任务终止；
    波形已生成时归档拒样记录（status=failed + reject_reason）。
    """
    task = load_task(task_path)
    steps: dict[str, str] = {}
    waveform = None
    bin_path = None
    gate_summary = None
    report_path = _validation_dir(task) / "noisecheck_report.json"
    try:
        steps["rule_inject"] = "ok"
        calib = calibrate(_ROOT / task.calibration.source,
                          task.operating.sample_rate_hz,
                          position_id=task.calibration.position_id,
                          resonance_hz=task.calibration.resonance_hz)
        steps["calibrate"] = (f"ok ({calib.source_kind}"
                              + (f", pid={calib.source_position_id}"
                                 if calib.source_position_id else "")
                              + f", fn={calib.resonance_hz:.1f}Hz)")

        # gen_bt_sim 式前置层：标定源充分性预检 → 七类守卫解析与留痕
        src = _ROOT / task.calibration.source
        prof = guards_mod.profile(src, task.operating.sample_rate_hz,
                                  position_id=task.calibration.position_id)
        adq = adequacy.check(source=src, fs=task.operating.sample_rate_hz,
                             position_id=task.calibration.position_id,
                             cal=calib, prof=prof)
        steps["adequacy"] = adequacy.describe(adq, task.calibration.source)
        if not adq.ok:
            raise SynthmError("标定源充分性预检未过："
                              + "；".join(adq.problems))
        g = guards_mod.resolve(task, cal=calib, prof=prof)
        guards_mod.dump(_audit_dir(task) / f"{task.task_id}.guards.json", g)
        steps["guards"] = (
            "ok (task={task}, derived={derived}, default={default})".format(
                **g.report["summary"]))

        mech = resolve_mechanism(task, guards=g)
        waveform = synth_fn(task, calib, guards=g)
        gate_summary, steps["gate"] = _local_gates(task, calib, waveform,
                                                    mech, guards=g)
        if task.fault.severity_band == "healthy":
            # 健康参考本就不该有故障峰，强制回检会自相矛盾
            steps["synthesize"] = "ok (healthy reference, no fault peak required)"
        elif is_ec(task):
            # EC 无轴承特征频率，包络谱峰回检不适用；换成同族的签名回检
            sig = ec_signature(waveform, task.operating.sample_rate_hz,
                               mech.rotation_hz)
            steps["synthesize"] = (
                f"ok (1x_dom={sig['dominance_1x']:.3f}, "
                f"dc_ratio={sig['dc_ratio']:.2f}, kurt={sig['kurt']:.2f})")
        elif is_mode(task):
            # 多模态族：模态签名回检（主谱线主导度 / VS 异常度量命中声明）
            ok, detail = verify_mode_signature(
                waveform, task.operating.sample_rate_hz, task, mech,
                tol=g.tolerance)
            if not ok:
                raise SynthmError(f"模态签名回检失败：{detail}")
            steps["synthesize"] = f"ok ({detail})"
        else:
            expected = mech.fault_hz
            ok, peak = verify_envelope_peak(
                waveform, task.operating.sample_rate_hz, expected)
            if not ok:
                raise SynthmError(
                    f"包络谱回检失败：峰值 {peak:.2f}Hz vs 理论 {expected:.2f}Hz")
            steps["synthesize"] = f"ok (peak={peak:.2f}Hz)"

        bin_path = write_bin(
            waveform, task.operating.sample_rate_hz,
            _validation_dir(task) / f"{task.task_id}.bin",
            start_time_ms=_anchor_ms(task))
        ok_rt, diff = roundtrip_check(bin_path, _ROOT / VIB_FDL, waveform)
        if not ok_rt:
            raise SynthmError(f"写回 roundtrip 失败：最大偏差 {diff:.6f}")
        steps["writeback"] = "ok"

        validate.run_noisecheck(task, _validation_dir(task), report_path)
        verdict, _doc = validate.parse_verdict(report_path)
        steps["posterior"] = verdict

        alignment = arch.dist_alignment(calib.reference, waveform,
                                        task.operating.sample_rate_hz)
        steps["scoring"] = "ok"

        if verdict == "pass":
            status, reason = "success", None
        else:
            status, reason = "rejected", f"noisecheck verdict={verdict}"
        artifacts = arch.archive(task, bin_path, verdict, alignment,
                                 status, reason, report_path, gate_summary,
                                 mechanism=mech.to_dict())
        steps["archive"] = "ok"
        return {"status": status, "reject_reason": reason,
                "steps": steps, "artifacts": artifacts,
                "gates": gate_summary}
    except SynthmError as e:
        return _fail(task, steps, bin_path, waveform, report_path, str(e),
                     gate_summary)
    except Exception as e:
        # 环境性错误（FDL 缺失 / 路径错误等）同样走留痕路径
        return _fail(task, steps, bin_path, waveform, report_path,
                     f"{type(e).__name__}: {e}", gate_summary)


def _fail(task: TaskConfig, steps: dict, bin_path, waveform, report_path,
          reason: str, gate_summary: dict | None = None) -> dict:
    """失败留痕：波形已生成 → 归档 status=failed + reject_reason；
    归档本身失败不掩盖原始错误。"""
    steps["_failed"] = reason
    if waveform is not None and bin_path is not None:
        try:
            arch.archive(task, bin_path, "n/a", {}, "failed", reason,
                         report_path, gate_summary)
            steps["_reject_archived"] = "ok"
        except Exception:
            pass
    return {"status": "failed", "reject_reason": reason,
            "steps": steps, "artifacts": None, "gates": gate_summary}
