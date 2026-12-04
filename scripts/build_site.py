"""Copy the static portal into a Pages artifact and inject its public app URL."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
from urllib.parse import urlsplit


PUBLIC_SUFFIXES = {
    ".html", ".css", ".js", ".json", ".svg", ".png", ".jpg", ".jpeg",
    ".webp", ".ico", ".txt", ".woff", ".woff2",
}


def dashboard_url(value: str) -> str:
    """Accept an empty URL or an HTTPS app base URL, never credentials/code."""
    if not isinstance(value, str):
        raise ValueError("dashboard_url must be a string")
    value = value.strip()
    if not value:
        return ""
    parsed = urlsplit(value)
    # Accessing port also validates its syntax/range.
    _ = parsed.port
    if (parsed.scheme != "https" or not parsed.hostname or parsed.username
            or parsed.password or parsed.query or parsed.fragment
            or "\\" in value or any(character.isspace() for character in value)):
        raise ValueError("Dashboard URL must be an HTTPS URL without credentials, query or fragment")
    return value.rstrip("/")


def build(source: Path, destination: Path, override: str | None = None) -> None:
    source = source.resolve()
    destination = destination.resolve()
    if not source.is_dir() or not (source / "index.html").is_file():
        raise ValueError(f"No portal index.html in {source}")
    if destination == source or source in destination.parents:
        raise ValueError("Build output must be outside the source directory")
    if destination.exists() and any(destination.iterdir()):
        raise ValueError("Build output must be absent or empty; choose a fresh directory")
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("config.json must contain an object")
    config["dashboard_url"] = dashboard_url(
        override if override is not None else config.get("dashboard_url", "")
    )

    destination.mkdir(parents=True, exist_ok=True)
    for path in source.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"Portal artifacts cannot contain symbolic links: {path}")
        if path.is_file() and path.suffix.lower() in PUBLIC_SUFFIXES:
            relative = path.relative_to(source)
            if any(part.startswith(".") for part in relative.parts):
                continue
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
    (destination / "config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (destination / ".nojekyll").touch()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("site"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    # An unset/empty repository variable retains the committed configuration.
    override = os.environ.get("CNT_DASHBOARD_URL") or None
    build(args.source, args.output, override)
    print(f"Built portal: {args.output}")


if __name__ == "__main__":
    main()
