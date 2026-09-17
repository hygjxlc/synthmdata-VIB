"""五步编排：①规则注入→②标定+生成→③后验→④标志评分→⑤归档，失败即停。

失败策略（blade_crack 同构）：任一环节不过 → 任务终止 + 拒样留痕。
声纹结冰版差异：合成侧锚点回检为 BPF 低频谱峰 + 主谐波谱峰
（无周期冲击，不做包络谱回检）。
"""
from __future__ import annotations

from pathlib import Path

from . import archive as arch
from . import validate
from .calibrate import calibrate
from .features import bpf, spectrum_peak, verify_freq
from .synthesize import synth_fn
from .task import TaskConfig, load_task
from .writeback import roundtrip_check, write_wav

_ROOT = Path(__file__).resolve().parents[1]


class BladeIceError(RuntimeError):
    """合成任务失败（失败即停 + 拒样留痕）。"""


def _validation_dir(task: TaskConfig) -> Path:
    return _ROOT / task.output.root / task.task_id / "audit" / "validation"


def run(task_path: str | Path) -> dict:
    """执行一个 task.yaml：返回 {status, steps, reject_reason, artifacts}。"""
    task = load_task(task_path)
    steps: dict[str, str] = {}
    waveform = None
    wav_path = None
    report_path = _validation_dir(task) / "noisecheck_report.json"
    try:
        steps["rule_inject"] = "ok"
        calib = calibrate(_ROOT / task.calibration.source,
                          task.operating.sample_rate_hz)
        steps["calibrate"] = "ok"

        waveform = synth_fn(task, calib)
        fs = task.operating.sample_rate_hz
        # 合成侧 BPF 锚点（判据 2）：低频段谱峰命中 BPF 1.3Hz 理论值
        bpf_peak = spectrum_peak(waveform, fs, (0.5, 5.0))
        expected_bpf = bpf(task.turbine.blades, task.turbine.rotor_rpm)
        if not verify_freq(bpf_peak, expected_bpf):
            raise BladeIceError(
                f"BPF 谱峰回检失败：{bpf_peak:.3f}Hz vs 理论 {expected_bpf:.2f}Hz")
        # 主谐波锚点（判据 2）：FFT 带内谱峰命中标定主谐波
        main_peak = spectrum_peak(waveform, fs, (100.0, 250.0))
        if not verify_freq(main_peak, calib.feature_harmonics[0]):
            raise BladeIceError(
                f"主谐波回检失败：{main_peak:.2f}Hz "
                f"vs 标定 {calib.feature_harmonics[0]:.1f}Hz")
        steps["synthesize"] = f"ok (bpf={bpf_peak:.3f}Hz, main={main_peak:.1f}Hz)"

        wav_path = write_wav(waveform, fs,
                             _validation_dir(task) / f"{task.task_id}.wav")
        ok_rt, diff = roundtrip_check(wav_path, waveform)
        if not ok_rt:
            raise BladeIceError(f"写回 roundtrip 失败：最大偏差 {diff:.6f}")
        steps["writeback"] = "ok"

        validate.run_noisecheck(task, _validation_dir(task), report_path)
        verdict, _doc = validate.parse_verdict(report_path)
        steps["posterior"] = verdict

        alignment = arch.dist_alignment(calib.reference, waveform, fs)
        steps["scoring"] = "ok"

        if verdict == "pass":
            status, reason = "success", None
        else:
            status, reason = "rejected", f"noisecheck verdict={verdict}"
        artifacts = arch.archive(task, wav_path, verdict, alignment,
                                 status, reason, report_path)
        steps["archive"] = "ok"
        return {"status": status, "reject_reason": reason,
                "steps": steps, "artifacts": artifacts}
    except BladeIceError as e:
        return _fail(task, steps, wav_path, waveform, report_path, str(e))
    except Exception as e:
        return _fail(task, steps, wav_path, waveform, report_path,
                     f"{type(e).__name__}: {e}")


def _fail(task: TaskConfig, steps: dict, wav_path, waveform, report_path,
          reason: str) -> dict:
    """失败留痕：波形已生成 → 归档 status=failed + reject_reason。"""
    steps["_failed"] = reason
    if waveform is not None and wav_path is not None:
        try:
            arch.archive(task, wav_path, "n/a", {}, "failed", reason,
                         report_path)
            steps["_reject_archived"] = "ok"
        except Exception:
            pass
    return {"status": "failed", "reject_reason": reason,
            "steps": steps, "artifacts": None}
