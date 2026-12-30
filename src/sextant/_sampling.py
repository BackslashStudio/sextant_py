"""Caller-thread sampling for AxisTransform.sample. No callbacks enter the graph."""

import operator

import numpy as np

from ._sextant import AxisTransform


def _log_grid(lo, hi, count):
    # Absolute logs can round to the same value for nearby endpoints.
    if hi - lo <= lo:
        offsets = np.linspace(0., np.log1p((hi - lo) / lo), count)
        return lo + lo * np.expm1(offsets)
    return np.geomspace(lo, hi, count)


def _grid(lo, hi, count, scale, base, linthresh, linscale):
    if scale == 'linear':
        if not np.isfinite(hi - lo):
            # Opposite signs: the endpoints fit, the difference need not.
            t = np.linspace(0., 1., count)
            return (1 - t) * lo + t * hi
        return np.linspace(lo, hi, count)
    if not np.isfinite(base) or base <= 1:
        raise ValueError('base must be finite and greater than one')
    if scale == 'log':
        if lo <= 0:
            raise ValueError('log domain must be positive')
        return _log_grid(lo, hi, count)

    # Match the native symlog scale, in units of linthresh.
    if not (np.isfinite(linthresh) and np.isfinite(linscale) and linthresh > 0 and linscale > 0):
        raise ValueError('linthresh and linscale must be finite and positive')
    if max(abs(lo), abs(hi)) <= linthresh:
        # Scaling by a huge threshold could collapse distinct points to zero.
        return _grid(lo, hi, count, 'linear', base, linthresh, linscale)
    if lo >= linthresh:
        return _log_grid(lo, hi, count)
    if hi <= -linthresh:
        return -_log_grid(-hi, -lo, count)[::-1]
    # Rescale both branches together so even an enormous linear core
    # leaves room for linspace to subtract opposite-sign endpoints.
    unit = max(1., linscale)
    adj = (linscale / unit) * (np.log(base) / (1 - 1 / base))
    # Across one knee, work relative to the knee on both sides. Adding a
    # small offset to either adj or log(linthresh) can merge nearby samples.
    if lo >= 0 or hi <= 0:
        start, end = (lo, hi) if lo >= 0 else (-hi, -lo)
        if start >= linthresh / 2 and end - linthresh <= linthresh:
            left = (start - linthresh) / linthresh * adj
            right = np.log1p((end - linthresh) / linthresh) / unit
            offsets = np.linspace(left, right, count)
            wing = offsets > 0
            offsets[wing] = np.expm1(offsets[wing] * unit)
            offsets[~wing] /= adj
            grid = linthresh + linthresh * offsets
            return grid if lo >= 0 else -grid[::-1]
    ends = np.array([lo, hi])
    outer = np.abs(ends) > linthresh
    core = np.sign(ends)
    core[~outer] = ends[~outer] / linthresh
    magnitude = np.abs(ends[outer])
    distance = np.log(magnitude / linthresh)
    huge = ~np.isfinite(distance)
    distance[huge] = np.log(magnitude[huge]) - np.log(linthresh)
    # Interpolate the two contributions separately. Opposite log wings
    # can cancel at a sample, leaving only a sub-ulp linear contribution.
    wings = np.zeros_like(ends)
    wings[outer] = np.sign(ends[outer]) * (distance / unit)
    i = np.arange(count, dtype=float)
    j = i[::-1]
    t = ((j * wings[0] + i * wings[1]) + (j * core[0] + i * core[1]) * adj) / (count - 1)
    outer = np.abs(t) > adj
    x = np.empty_like(t)
    x[~outer] = t[~outer] / adj * linthresh
    x[outer] = np.sign(t[outer]) * np.exp(np.log(linthresh) + (np.abs(t[outer]) - adj) * unit)
    return x


def _evaluate(func, values, name):
    # An in-place conversion must not overwrite the input column of the table.
    result = func(values.copy())
    if np.ma.is_masked(result):
        raise ValueError(f'{name} must not return masked samples')
    result = np.asarray(result)
    if (result.shape != values.shape or np.iscomplexobj(result)
            or (result.dtype.hasobject and any(np.iscomplexobj(v) for v in result))):
        raise ValueError(f'{name} must return a real vector of shape {values.shape}')
    result = np.array(result, dtype=np.float64, copy=True)
    if not np.isfinite(result).all():
        raise ValueError(f'{name} must return finite values')
    return result


def sample(forward, inverse, lo, hi, count, scale, base, linthresh, linscale):
    if not callable(forward) or not callable(inverse):
        raise TypeError('forward and inverse must be callable')
    count = operator.index(count)
    if count < 2:
        raise ValueError('count must be at least two')
    if not (np.isfinite(lo) and np.isfinite(hi)) or lo == hi:
        raise ValueError('domain needs two distinct finite endpoints')
    lo, hi = sorted((lo, hi))
    with np.errstate(over='ignore', invalid='ignore'):
        x = _grid(lo, hi, count, scale, base, linthresh, linscale)
    x[0], x[-1] = lo, hi  # keep the closed domain exact after scale inversion
    if not np.isfinite(x).all() or not (x[1:] > x[:-1]).all():
        raise ValueError('domain must yield distinct finite samples')
    y = _evaluate(forward, x, 'forward')
    table = AxisTransform.table(x, y)
    restored = _evaluate(inverse, y, 'inverse')
    # A large offset or a tiny domain must not let a wrong inverse pass just
    # because the entire span lies within a fixed relative/absolute tolerance.
    span = hi - lo
    # An absolute floor would hide orders of magnitude at the small end
    # of a log axis. For symlog confine it to the linear core's scale.
    floor = 0. if scale == 'log' else 1e-12 * min(1., span, linthresh if scale == 'symlog' else 1.)
    tolerance = floor + 1e-9 * np.minimum(np.abs(x), span)
    tolerance += 8 * np.finfo(float).eps * np.abs(x)
    with np.errstate(over='ignore'):
        # At a large offset even a few ulps can be a substantial fraction
        # of the domain. Require an exact return if that budget is sub-ulp.
        tolerance = np.minimum(tolerance, span * 1e-8)
        # Roundoff must never make an adjacent sample an acceptable inverse.
        spacing = np.diff(x)
        tolerance[1:] = np.minimum(tolerance[1:], spacing / 4)
        tolerance[:-1] = np.minimum(tolerance[:-1], spacing / 4)
        consistent = (np.abs(restored - x) <= tolerance).all()
    if not (restored[1:] > restored[:-1]).all() or not consistent:
        raise ValueError('inverse is inconsistent with forward on the sampled domain')
    return table
