"""Grouped wrapper: regenerate every computed figure and the text numbers, then compare.

Run from the repository root:

    .venv/bin/python code/figure-reproduction/reproduce_all.py

It runs the same sequence as code/scripts/make_figures.py, writes everything to
code/figure-reproduction/generated/, and then compares generated/numbers.tex with
paper/numbers.tex (the macros quoted in the paper text). Exit status 1 means the
generated numbers differ from the paper. Runtime: about 10 s on a laptop.
"""
import filecmp
import os
import sys

from _common import MF, ROOT, GENERATED

PAPER_FIGURES = ["fig2_window_error", "fig3_planes", "fig4_acceptance", "fig5_resources"]

if __name__ == "__main__":
    MF.fig_planes()
    MF.fig_window_error()
    MF.fig_acceptance()
    MF.fig_acceptance_loglog()
    MF.fig_psucc()
    MF.fig_resources()
    MF.write_numbers()

    generated = os.path.join(GENERATED, "numbers.tex")
    paper = os.path.join(ROOT, "paper", "numbers.tex")
    same = filecmp.cmp(generated, paper, shallow=False)
    print()
    for name in PAPER_FIGURES:
        print(f"paper figure {name}: generated -> code/figure-reproduction/generated/figures/{name}.pdf")
    print("numbers.tex:", "IDENTICAL to paper/numbers.tex" if same else "DIFFERS from paper/numbers.tex")
    sys.exit(0 if same else 1)
