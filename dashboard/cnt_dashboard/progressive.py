"""Bounded previews of an integration in progress, independent of the web UI.

Preview arrays may be sampled for display. Completed-run exports always retain the
original recordings. Chunk boundaries lie on the simulator's integration clock.
"""

import numpy as np
from .timebase import integer_step_count


def integration_chunks(duration_ms, dt_ms, max_updates):
    """Return integer step counts with at most ``max_updates`` nonempty chunks."""
    if isinstance(max_updates, bool) or not isinstance(max_updates, (int, np.integer)) or not 1 <= max_updates <= 50:
        raise ValueError("Use between 1 and 50 progress updates.")
    total_steps = integer_step_count(duration_ms, dt_ms)
    count = min(max_updates, total_steps)
    quotient, remainder = divmod(total_steps, count)
    return [quotient + (index < remainder) for index in range(count)]


def preview_indices(length, limit=2000):
    """Keep both ends and a bounded, ordered set of display samples."""
    if length <= limit:
        return np.arange(length)
    return np.linspace(0, length - 1, limit, dtype=int)


def spike_preview(trains, limit=5000):
    """Return a sampled raster, retaining each event's population-local cell ID."""
    counts = [len(train) for train in trains]
    if not sum(counts):
        return {"time_ms": np.array([]), "cell_index": np.array([], dtype=int), "event_count": 0}
    times = np.concatenate(trains)
    cells = np.repeat(np.arange(len(trains)), counts)
    indices = preview_indices(len(times), limit)
    return {"time_ms": times[indices].copy(), "cell_index": cells[indices].copy(), "event_count": len(times)}
