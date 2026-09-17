"""blade_crack validate：noisecheck 报告 verdict 解析（.wav 文件口径）。"""
import json

import pytest

from blade_crack.validate import parse_verdict


def _report(tmp_path, files):
    doc = {"directory": ".", "generated_at": "t", "checked": len(files),
           "files": files, "unsupported": [], "errors": []}
    p = tmp_path / "r.json"
    p.write_text(json.dumps(doc), encoding="utf-8")
    return p


def test_parse_verdict_picks_wav(tmp_path):
    p = _report(tmp_path, [
        {"file": "a.txt", "modality": "TXT", "verdict": "pass"},
        {"file": "SYN-AUD-20260916-001.wav", "modality": "AUD",
         "verdict": "pass", "items": []},
    ])
    verdict, doc = parse_verdict(p)
    assert verdict == "pass"
    assert len(doc["files"]) == 2


def test_parse_verdict_missing_wav_raises(tmp_path):
    p = _report(tmp_path, [
        {"file": "a.txt", "modality": "TXT", "verdict": "pass"},
    ])
    with pytest.raises(ValueError, match="未覆盖 .wav"):
        parse_verdict(p)
