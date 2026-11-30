"""Reproduce Fig. 4 of the paper (acceptance function and success probability).

Run from the repository root:  .venv/bin/python code/figure-reproduction/fig04_acceptance.py
Writes code/figure-reproduction/generated/figures/fig4_acceptance.pdf (and .png).
"""
from _common import MF

if __name__ == "__main__":
    MF.fig_acceptance()
