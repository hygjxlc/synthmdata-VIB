"""scada_sim.writeback：格式复刻（表头/时间/小数/GBK/CRLF）/ roundtrip / 确定性。

mini 探针来源 = conftest 的 mini_raw_csv（GBK / CRLF / 6 位小数 / 全字段无补零）。
"""
import dataclasses
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scada_sim.template import get_template  # noqa: E402
from scada_sim.writeback import (build_timestamps, encode_csv,  # noqa: E402
                                 read_csv_matrix, roundtrip_check, write_csv)


def _x(n=20, seed=3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 15000.0, size=(n, 6))
    x[:, 1::2] = rng.uniform(-0.5, 90.0, size=(n, 3))      # CG 列
    return np.round(x, 6)


def test_build_timestamps():
    ts = build_timestamps("2025-05-29 23:50:00", 3, 60)
    assert str(ts[0]) == "2025-05-29T23:50:00"
    assert str(ts[2]) == "2025-05-29T23:52:00"
    ts = build_timestamps("2024-01-01 00:00:00", 2, 30)
    assert str(ts[1]) == "2024-01-01T00:00:30"


def test_encode_rows_faithful(calib):
    tpl = get_template("oxidation_fan")
    n = 5
    ts = build_timestamps("2025-05-29 23:50:00", n, 60)
    raw = encode_csv(_x(n), ts, tpl, calib.probe)
    lines = raw.decode("gbk").split("\r\n")
    assert lines[0] == calib.probe.header_line
    assert lines[1].startswith("5/29/2025 23:50:0,0,")
    assert lines[2].startswith("5/29/2025 23:51:0,0,")
    assert len(lines[1].split(",")) == 8                   # 时间 + ID + 6 列
    for v in lines[1].split(",")[2:]:
        assert len(v.split(".")[1]) == 6                   # 6 位小数
    assert lines[-1] == ""                                 # 末尾 CRLF


def test_encode_lz_injection(calib):
    tpl = get_template("oxidation_fan")
    probe = dataclasses.replace(calib.probe, dt_fmt={
        "month_lz": True, "day_lz": True, "hour_lz": True,
        "minute_lz": True, "second_lz": True})
    ts = build_timestamps("2025-05-29 5:03:07", 1, 60)
    body = encode_csv(_x(1), ts, tpl, probe).decode("gbk").split("\r\n")[1]
    assert body.startswith("05/29/2025 05:03:07,0,")


def test_header_fallback_without_probe():
    tpl = get_template("oxidation_fan")
    from scada_sim.calibrate import CsvProbe
    p = CsvProbe(header_line="")                       # 探针缺失 → 回退模板列名
    ts = build_timestamps("2024-01-01 00:00:00", 1, 60)
    text = encode_csv(_x(1), ts, tpl, p).decode("gbk")
    assert text.startswith("$Timestamp,$SegmentID,60HTG11CF001-1.UNIT6@W6,")


def test_roundtrip_and_determinism(calib, tmp_path):
    tpl = get_template("oxidation_fan")
    x = _x(50)
    ts = build_timestamps("2024-01-01 00:00:00", 50, 60)
    p = write_csv(x, ts, tpl, calib.probe, tmp_path / "sub" / "dcs.csv")
    assert p.exists()
    ok, diff = roundtrip_check(p, x, calib.probe)
    assert ok and diff <= 0.5e-6
    assert np.allclose(read_csv_matrix(p, calib.probe), x, atol=0.5e-6)
    # 确定性（判据 6）：两次编码 / 落盘 / 再编码 字节一致
    assert encode_csv(x, ts, tpl, calib.probe) == encode_csv(x, ts, tpl, calib.probe)
    assert p.read_bytes() == encode_csv(x, ts, tpl, calib.probe)
