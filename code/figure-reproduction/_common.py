"""Shared set-up for the figure-reproduction wrappers.

Imports code/scripts/make_figures.py as a module. Its default output directory is
code/figure-reproduction/generated/, so these wrappers never overwrite paper/.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "code"))
sys.path.insert(0, os.path.join(ROOT, "code", "scripts"))

import make_figures as MF  # noqa: E402

GENERATED = MF.OUT
