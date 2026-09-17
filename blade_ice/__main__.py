"""python -m blade_ice 入口（委托 cli.main）。"""
import sys

from .cli import main

sys.exit(main())
