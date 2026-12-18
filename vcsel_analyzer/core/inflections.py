"""Numerical inflections of the fitted sum, in spatial order."""

import numpy as np
from scipy.optimize import brentq

from .thickness import edges_from_params


def edge_inflections(parameters, fit_range):
    """Match the nearest slope extremum of the correct polarity per edge.

    Search only inside the fitted interval and between adjacent midpoints.
    Midpoint ties and coincident centers have no unique assignment.
    """
    positions, indices, amplitudes, widths = edges_from_params(parameters)
    lo, hi = sorted(map(float, fit_range))
    c, a, w = map(lambda v: np.asarray(v, dtype=float),
                  (positions, amplitudes, widths))
    mid = (c[:-1] + c[1:]) / 2
    rows = []
    for i, center in enumerate(c):
        row = dict(parameter=f"k{indices[i]+1}", center_nm=float(center),
                   inflection_nm=None, shift_nm=None)
        rows.append(row)
        if not (lo < center < hi and a[i] and w[i]):
            continue
        if np.count_nonzero(c == center) > 1:
            continue
        left = max(lo, mid[i-1]) if i else lo
        right = min(hi, mid[i]) if i+1 < len(c) else hi

        # Work in offsets to retain shifts smaller than one ulp of center.
        # Resolve narrow transitions even in a very long scan.
        offsets = np.linspace(left-center, right-center, 257)
        local = np.linspace(-10, 10, 641) / abs(w[i])
        grid = np.unique(np.r_[offsets, local, 0.])
        grid = grid[(grid >= left-center) & (grid <= right-center)]
        polarity = np.sign(a[i] * w[i])

        def curvature(t):
            z = (center - c + np.asarray(t)[..., None]) * w
            return -polarity * np.sum(a * w**2 * z * np.exp(-z*z), axis=-1)

        values = curvature(grid)
        nz = np.flatnonzero(values)
        pairs = [(j, k) for j, k in zip(nz, nz[1:])
                 if values[j] > 0 > values[k] and k-j <= 2]
        for j, k in sorted(pairs, key=lambda p: min(abs(grid[p[0]]), abs(grid[p[1]]))):
            shift = brentq(curvature, grid[j], grid[k], xtol=1e-15)
            x = float(center + shift)
            z = (center - c + shift) * w
            slope = np.sum(a * w * np.exp(-z*z))
            if left < x < right and polarity * slope > 0:
                row.update(inflection_nm=x, shift_nm=float(shift))
                break
    return rows
