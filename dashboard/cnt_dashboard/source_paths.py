"""Current GitHub links and paths in the dashboard's pinned source revisions."""
from urllib.parse import quote


def historical_path(path):
    """Keep old source-commit links valid after the local topic-folder move."""
    for folder in ("eg_cell and networks", "Balance Network Theory", "PyNN Tutorial"):
        prefix = f"notebooks/intro/{folder}/"
        if path.startswith(prefix):
            return "notebooks/intro/" + path[len(prefix):]
    return (path.replace("notebooks/intro/utils/VA/", "notebooks/intro/scripts/VA/")
                .replace("notebooks/numerical methods/", "notebooks/numerical-methods/"))


def github_url(path, ref="main", *, historical=False, directory=False):
    """Encode folder spaces without changing the filesystem paths in metadata."""
    if historical:
        path = historical_path(path)
    kind = "tree" if directory else "blob"
    return (f"https://github.com/albertoarturovergani/CNT/{kind}/{quote(ref, safe='')}/"
            + quote(path, safe="/"))
