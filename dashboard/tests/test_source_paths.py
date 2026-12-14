"""Check relocated source files and preserve pinned revision URLs without simulation."""
from pathlib import Path
from urllib.parse import unquote

from cnt_dashboard.cells import CELLS
from cnt_dashboard.notebook_catalogue import EXPERIMENTS, SOURCE_COMMIT
from cnt_dashboard.pynn_experiments import SINGLE_NOTEBOOK, NETWORK_NOTEBOOK
from cnt_dashboard.source_paths import github_url, historical_path


def test_current_catalogue_files_exist_in_the_checkout():
    repo = Path(__file__).resolve().parents[2]
    paths = [SINGLE_NOTEBOOK, NETWORK_NOTEBOOK]
    paths += [p for cell in CELLS.values() for p in cell.notebooks]
    paths += [spec[key] for spec in EXPERIMENTS.values()
              for key in ("notebook", "spinnaker_notebook", "script") if key in spec]
    for path in paths:
        assert (repo / path).is_file(), path
        assert unquote(github_url(path).split("/main/", 1)[1]) == path
        assert " " not in github_url(path)


def test_pinned_sources_keep_their_historical_paths():
    current = "notebooks/intro/eg_cell and networks/eg_single-cell.ipynb"
    original = "notebooks/intro/eg_single-cell.ipynb"
    assert historical_path(current) == original
    assert github_url(current, SOURCE_COMMIT, historical=True).endswith("/" + original)
    assert historical_path("notebooks/intro/utils/VA/VAbenchmarks.py") == "notebooks/intro/scripts/VA/VAbenchmarks.py"
    assert historical_path("notebooks/numerical methods/brian2/1952_HH.ipynb") == "notebooks/numerical-methods/brian2/1952_HH.ipynb"
    assert github_url("notebooks/numerical methods/brian2/", directory=True).endswith(
        "/tree/main/notebooks/numerical%20methods/brian2/")
