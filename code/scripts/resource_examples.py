"""Generate the certified T=1 example and its separate-decomposition counts.

Input: code/configs/resource_example.json. No circuit of exponential size is built.
The elementary counts use the explicit convention of the paper, Appendix B (subsection "Depth and a concrete gate-count estimate").
"""
import json
import math
from pathlib import Path

from qst import theory as T


def load_configuration(root):
    return json.loads((Path(root) / "code/configs/resource_example.json").read_text())


def resource_example(root, out_dir):
    config = load_configuration(root)
    ell = config["ell"]
    epsilon = config["output_error"]
    pmin = config["success_lower_bound"]
    if config["cutoff"] != 1 or ell < 2 or not 0 < epsilon < 1 or not 0 < pmin <= 1:
        raise ValueError("The worked example requires T=1, ell>=2 and tolerances in (0,1).")
    delta = epsilon * math.sqrt(pmin) / 2
    tail = math.exp(-2 * math.pi**2)
    if delta <= 3 * tail:
        raise ValueError("The equal-budget T=1 certificate requires delta > 3 exp(-2 pi^2).")

    def bound(p, d):
        return T.window_error_bound(p, (3200 / 7) * 1.7 ** (-(d - 1)))

    equal_p = math.ceil(math.log2(3 * T.TRUNC_CONST / delta))
    equal_d = 1 + math.ceil(math.log(4800 / (7 * delta)) / math.log(1.7))
    # Smallest p leaving positive room for interpolation, then a sufficient d.
    p = max(1, math.floor(math.log2(T.TRUNC_CONST / (delta - tail))) + 1)
    remaining = delta - tail - T.TRUNC_CONST * 2**(-p)
    d = max(p, 1 + math.ceil(math.log((1600 / 7) / remaining) / math.log(1.7)))
    baseline = T.gate_counts(ell, p, d)
    masked = dict(baseline)
    masked["cp"] += masked.pop("mcp2")
    masked["cx"] += 4 * (ell + p) * ell
    masked["ccx"] = 4 * (ell + p) * ell

    rotation_gates = rotation_cnots = 0
    for j in range(1, min(p, d) + 1):
        controls = j + 1
        if controls >= 6:
            gates, cnots = 36 * controls - 104, 12 * controls - 32
        else:
            if j > ell + 1:
                raise ValueError("Insufficient cleared D bits for the small-control decomposition.")
            gates, cnots = 30 * j + 4, 12 * j + 2
        rotation_gates += math.comb(p, j) * gates
        rotation_cnots += math.comb(p, j) * cnots
    # Four ell-controlled X gates: clean AND chain, target Toffoli, uncompute.
    mcx_toffolis = 4 * (2 * ell - 3)
    zero_control_x = 8 * ell + 2  # common negative f_s conjugated once per stage
    other_gates = (masked["h"] + 5 * masked["cp"] + 3 * masked["swap"]
                   + masked["cx"] + 15 * masked["ccx"] + masked["x"]
                   + 4 + 15 * mcx_toffolis + zero_control_x)
    other_cnots = (2 * masked["cp"] + 3 * masked["swap"] + masked["cx"]
                   + 6 * masked["ccx"] + 2 + 6 * mcx_toffolis)
    if not bound(p, d) <= delta or not bound(equal_p, equal_d) <= delta:
        raise ArithmeticError("Resource parameters failed their analytic certificate.")
    values = {
        "exampleEll": ell, "exampleError": epsilon, "examplePmin": pmin,
        "exampleDelta": delta, "exampleCutoff": config["cutoff"],
        "exampleEqualP": equal_p, "exampleEqualD": equal_d,
        "exampleEqualBound": bound(equal_p, equal_d),
        "exampleP": p, "exampleD": d, "exampleBound": bound(p, d),
        "exampleQubits": 7 * ell + p + 6,
        "exampleRotations": sum(math.comb(p, j) for j in range(1, min(p, d) + 1)),
        "exampleBaseGates": sum(baseline.values()),
        "exampleMaskOverhead": 8 * (ell + p) * ell,
        "exampleMaskedGates": sum(masked.values()),
        "exampleElementaryGates": rotation_gates + other_gates,
        "exampleCnotGates": rotation_cnots + other_cnots,
        "exampleH": masked["h"], "exampleCP": masked["cp"],
        "exampleSwap": masked["swap"], "exampleCX": masked["cx"],
        "exampleToffoli": masked["ccx"], "exampleX": masked["x"],
        "exampleRotationGates": rotation_gates, "exampleOtherGates": other_gates,
    }
    report = {"configuration": config, "values": values, "baseline": baseline,
              "masked": masked, "convention": "per U; exact arbitrary rotations; separate decompositions"}
    (Path(out_dir) / "resource_estimates.json").write_text(json.dumps(report, indent=2) + "\n")
    return values
