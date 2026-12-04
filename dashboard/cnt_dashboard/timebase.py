"""One discrete integration clock for batch execution and progressive previews."""

import numpy as np


def integer_step_count(duration_ms, dt_ms):
    """Require a whole number of steps, allowing only floating-point roundoff.

    The tolerance is absolute in units of integration steps. A relative tolerance
    would accept increasingly large fractions of a step for longer simulations.
    """
    if not np.isfinite([duration_ms, dt_ms]).all() or duration_ms <= 0 or dt_ms <= 0:
        raise ValueError("Duration and dt must be finite and positive.")
    steps = duration_ms / dt_ms
    if not np.isfinite(steps):
        raise ValueError("Duration must be a multiple of dt.")
    nearest = round(steps)
    if nearest < 1 or not np.isclose(steps, nearest, rtol=0., atol=1e-8):
        raise ValueError("Duration must be a multiple of dt.")
    return nearest
