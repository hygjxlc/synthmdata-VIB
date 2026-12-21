"""唯一入口：python -m gen_bt_sim run --task <task.yaml>。

薄入口（scada_sim.cli 同构）：参数解析 → pipeline.run → JSON 摘要输出；
退出码 0 = success，非 0 = rejected/failed。
"""
from __future__ import annotations

import argparse
import json
import sys

from .pipeline import run


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="gen_bt_sim")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_run = sub.add_parser("run", help="执行一个合成任务（task.yaml）")
    p_run.add_argument("--task", required=True, help="task.yaml 路径")
    args = parser.parse_args(argv)
    result = run(args.task)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["status"] == "success" else 1


if __name__ == "__main__":
    sys.exit(main())
