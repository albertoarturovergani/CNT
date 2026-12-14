"""Shared filesystem locations for CNT notebooks and scripts.

Paths are anchored to this checkout, not to the directory used to launch Jupyter.
Importing this module does not change the working directory or create files.
"""
from pathlib import Path
import re


def find_repo_root(start=None):
    """Find the CNT checkout containing *start* (a directory or an existing file).

    With no argument, use this module's location. An unrelated directory raises
    FileNotFoundError instead of silently selecting a different checkout.
    """
    location = Path(__file__).resolve().parent if start is None else Path(start).resolve()
    if location.is_file():
        location = location.parent
    for candidate in (location, *location.parents):
        if ((candidate / 'notebooks').is_dir()
                and (candidate / 'dashboard').is_dir()
                and (candidate / 'README.md').is_file()):
            return candidate
    raise FileNotFoundError(
        f'Cannot find the CNT repository above {location}. '
        'Launch Jupyter from this checkout or one of its notebook folders.'
    )


REPO_ROOT = find_repo_root()
NOTEBOOKS_DIR = REPO_ROOT / 'notebooks'
INTRO_DIR = NOTEBOOKS_DIR / 'intro'
INTRO_UTILS_DIR = INTRO_DIR / 'utils'
NUMERICAL_DIR = NOTEBOOKS_DIR / 'numerical methods'
OUTPUTS_DIR = NOTEBOOKS_DIR / 'outputs'
EXTRA_DIR = REPO_ROOT / 'extra'


def output_dir(*parts):
    """Create and return a directory inside the ignored notebook output folder."""
    destination = OUTPUTS_DIR.joinpath(*parts).resolve()
    if not destination.is_relative_to(OUTPUTS_DIR.resolve()):
        raise ValueError('Output directories must stay inside notebooks/outputs.')
    destination.mkdir(parents=True, exist_ok=True)
    return destination


def output_prefix(name, tag=None):
    """Return a portable output filename prefix, keeping directory separators intact.

    Simulation labels may contain slashes, colons or other Windows-invalid
    characters. Sanitize only that leaf name, then join it to the output folder.
    Callers can append their format's extension to the returned prefix.
    """
    label = str(name) if tag is None else f'{name}_{tag}'
    leaf = re.sub(r'[<>:"/\\|?*\x00-\x1f]', '_', label).strip().rstrip('. ')
    if not leaf:
        raise ValueError('An output prefix needs a nonempty filename.')
    if leaf.split('.')[0].upper() in {
        'CON', 'PRN', 'AUX', 'NUL',
        *(f'COM{i}' for i in range(1, 10)),
        *(f'LPT{i}' for i in range(1, 10)),
    }:
        leaf = '_' + leaf
    return output_dir() / leaf
