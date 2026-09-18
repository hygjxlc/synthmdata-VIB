"""五步编排：①规则注入→②标定+生成→③后验→④标志评分→⑤归档，失败即停。

失败策略（规格 §三.2）：任一环节不过 → 任务终止 + 拒样原因写 run.json；
波形已生成时归档 status=failed 留痕（丢弃+留痕，不做回流重生成）。
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from . import archive as arch
from . import validate
from .calibrate import calibrate
from .synthesize import fault_frequency, synth_fn, verify_envelope_peak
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


def _validation_dir(task: TaskConfig) -> Path:
    return _ROOT / task.output.root / task.task_id / "audit" / "validation"


def run(task_path: str | Path) -> dict:
    """执行一个 task.yaml：返回 {status, steps, reject_reason, artifacts}。

    失败即停：标定/包络谱回检/roundtrip/后验任一步不过 → 任务终止；
    波形已生成时归档拒样记录（status=failed + reject_reason）。
    """
    task = load_task(task_path)
    steps: dict[str, str] = {}
    waveform = None
    bin_path = None
    report_path = _validation_dir(task) / "noisecheck_report.json"
    try:
        steps["rule_inject"] = "ok"
        calib = calibrate(_ROOT / task.calibration.source,
                          task.operating.sample_rate_hz)
        steps["calibrate"] = "ok"

        waveform = synth_fn(task, calib)
        expected = fault_frequency(task)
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
                                 status, reason, report_path)
        steps["archive"] = "ok"
        return {"status": status, "reject_reason": reason,
                "steps": steps, "artifacts": artifacts}
    except SynthmError as e:
        return _fail(task, steps, bin_path, waveform, report_path, str(e))
    except Exception as e:
        # 环境性错误（FDL 缺失 / 路径错误等）同样走留痕路径
        return _fail(task, steps, bin_path, waveform, report_path,
                     f"{type(e).__name__}: {e}")


def _fail(task: TaskConfig, steps: dict, bin_path, waveform, report_path,
          reason: str) -> dict:
    """失败留痕：波形已生成 → 归档 status=failed + reject_reason；
    归档本身失败不掩盖原始错误。"""
    steps["_failed"] = reason
    if waveform is not None and bin_path is not None:
        try:
            arch.archive(task, bin_path, "n/a", {}, "failed", reason,
                         report_path)
            steps["_reject_archived"] = "ok"
        except Exception:
            pass
    return {"status": "failed", "reject_reason": reason,
            "steps": steps, "artifacts": None}
