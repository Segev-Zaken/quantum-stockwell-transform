"""Reproduce Fig. 5 of the paper (gate counts against signal size).

Run from the repository root:  .venv/bin/python code/figure-reproduction/fig05_resources.py
Writes code/figure-reproduction/generated/figures/fig5_resources.pdf (and .png).
"""
from _common import MF

if __name__ == "__main__":
    MF.fig_resources()
