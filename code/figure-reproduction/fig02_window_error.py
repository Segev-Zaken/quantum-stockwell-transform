"""Reproduce Fig. 2 of the paper (window and state error).

Run from the repository root:  .venv/bin/python code/figure-reproduction/fig02_window_error.py
Writes code/figure-reproduction/generated/figures/fig2_window_error.pdf (and .png).
"""
from _common import MF

if __name__ == "__main__":
    MF.fig_window_error()
