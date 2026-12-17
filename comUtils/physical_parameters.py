"""Validated scalar/range parameters and reproducible target properties."""

import numpy as np


def parameter_bounds(value, name):
    values = np.asarray(value, dtype=float)
    if values.ndim == 0:
        values = np.repeat(values, 2)
    if (values.shape != (2,) or not np.isfinite(values).all()
            or values[0] < 0 or values[0] > values[1]):
        raise ValueError(f"{name} must be a non-negative scalar or ordered [min,max] pair")
    return values


def target_properties(settings, count, seed):
    rcs = parameter_bounds(settings.get("target_rcs_sqm", 1.0), "target_rcs_sqm")
    modulation = parameter_bounds(settings.get("Km", 0.0), "Km")
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(2,)))
    return rng.uniform(*rcs, size=count), rng.uniform(*modulation, size=count)


def aperture_choices(value, name):
    values = np.atleast_1d(np.asarray(value, dtype=float))
    if values.ndim != 1 or not values.size or not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError(f"{name} must be a positive scalar or non-empty list of positive choices")
    return values
