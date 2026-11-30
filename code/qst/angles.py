"""Stable classical compilation of the paper's polynomial ancilla rotations.

The interpolant is evaluated in the Chebyshev basis.  Its Boolean coefficients
are computed by finite differences on the quotient grid, without converting
through ill-conditioned floating-point power coefficients.  A sparse Decimal
expansion avoids enumerating the full grid when the degree is small.
"""

from decimal import Decimal, localcontext
from functools import lru_cache
from math import comb, frexp, isfinite
from numbers import Real

import numpy as np
from numpy.polynomial import Chebyshev


def target_rotation_angle(t):
    """2 arccos(exp(-2 pi^2 t^2)), evaluated accurately near zero."""
    t = np.asarray(t, dtype=float)
    return 4 * np.arcsin(np.sqrt(-np.expm1(-2 * np.pi**2 * t**2) / 2))


def cutoff_exponent(cutoff):
    """Validate the paper's T=2^r, r>=0, and return r."""
    if not isinstance(cutoff, Real) or not isfinite(cutoff) or cutoff < 1:
        raise ValueError("cutoff must be a finite power of two greater than or equal to 1")
    mantissa, exponent = frexp(cutoff)
    if mantissa != 0.5:
        raise ValueError("cutoff must be a power of two")
    return exponent - 1


@lru_cache(maxsize=64)
def angle_interpolant(degree, *, cutoff=1):
    """The degree-(d-1) Chebyshev interpolant of F(t)/t on [0, T]."""
    cutoff_exponent(cutoff)
    if degree < 1:
        raise ValueError("degree must be at least one")

    def divided(t):
        return np.divide(target_rotation_angle(t), t,
                         out=np.full_like(t, 4 * np.pi), where=t != 0)

    poly = Chebyshev.interpolate(divided, deg=degree - 1, domain=[0, cutoff])
    poly.coef.setflags(write=False)
    return poly


def evaluate_angle(t, degree, *, cutoff=1):
    """Evaluate P_d(t) = t phi_(d-1)(t) without a power-basis conversion."""
    t = np.asarray(t, dtype=float)
    return t * angle_interpolant(degree, cutoff=cutoff)(t)


def _sparse_monomials(degree, fractional_bits, retained_bits, cutoff):
    """Expand using guarded decimal arithmetic; cost follows subset count."""
    with localcontext() as ctx:
        ctx.prec = max(50, 2 * degree + 20)
        # Chebyshev recurrence in x = 2t/T - 1, with guarded coefficients.
        scale = Decimal(2) / Decimal.from_float(float(cutoff))
        previous, current = [Decimal(1)], [Decimal(-1), scale]
        power = [Decimal(0)] * degree
        for j, coefficient in enumerate(angle_interpolant(degree, cutoff=cutoff).coef):
            if j == 0:
                basis = previous
            elif j == 1:
                basis = current
            else:
                following = [Decimal(0)] * (len(current) + 1)
                for i, value in enumerate(current):
                    following[i] -= 2 * value
                    following[i + 1] += 2 * scale * value
                for i, value in enumerate(previous):
                    following[i] -= value
                previous, current = current, following
                basis = current
            coefficient = Decimal.from_float(float(coefficient))
            for i, value in enumerate(basis):
                power[i] += coefficient * value

        weights = [Decimal(2) ** (i - fractional_bits)
                   for i in range(retained_bits)]
        terms, result = {0: Decimal(1)}, {}
        # Multiplication by t supplies the leading zero coefficient of P_d.
        for coefficient in power:
            following = {}
            for mask, value in terms.items():
                for i, weight in enumerate(weights):
                    key = mask | (1 << i)
                    following[key] = following.get(key, Decimal(0)) + value * weight
            terms = following
            for mask, value in terms.items():
                result[mask] = result.get(mask, Decimal(0)) + coefficient * value
        return {mask: float(value) for mask, value in result.items() if value}


def angle_monomials(degree, fractional_bits, *, cutoff=1, quotient_bits=None):
    """Compile P_d(sum_i 2^(i-p) q_i) into the paper's subset rotations.

    Retain b=p+log2(T) controls, capped at quotient_bits when supplied. Their
    weights remain 2^(i-p), including the integer bits. No small nonzero
    coefficients are deliberately discarded. The dense path costs O(b 2^b);
    low-degree cases use a sparse expansion instead.
    """
    if fractional_bits < 1:
        raise ValueError("at least one fractional bit is required")
    retained_bits = fractional_bits + cutoff_exponent(cutoff)
    if quotient_bits is not None:
        if not isinstance(quotient_bits, (int, np.integer)) or quotient_bits < 1:
            raise ValueError("quotient_bits must be a positive integer")
        retained_bits = min(retained_bits, quotient_bits)
    angle_interpolant(degree, cutoff=cutoff)  # validate before sizing the grid
    count = sum(comb(retained_bits, j)
                for j in range(1, min(degree, retained_bits) + 1))
    size = 1 << retained_bits
    if size > max(4096, 4 * count):
        return _sparse_monomials(degree, fractional_bits, retained_bits, cutoff)

    values = evaluate_angle(np.arange(size) / 2.0**fractional_bits,
                            degree, cutoff=cutoff)
    coefficients = values.copy()
    # Mobius transform on subsets: f(q) = sum_(S subset q) alpha_S.
    for i in range(retained_bits):
        blocks = coefficients.reshape(-1, 2, 1 << i)
        blocks[:, 1, :] -= blocks[:, 0, :]
    if degree < retained_bits:
        orders = np.zeros(size, dtype=np.uint32)
        for i in range(retained_bits):
            orders[1 << i:1 << (i + 1)] = orders[:1 << i] + 1
        coefficients[orders > degree] = 0
    return {int(mask): float(coefficients[mask])
            for mask in np.flatnonzero(coefficients) if mask}
