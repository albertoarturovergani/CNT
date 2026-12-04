"""Validate the static portal's JSON and relative local asset/link targets."""

from __future__ import annotations

import argparse
from html.parser import HTMLParser
import json
from pathlib import Path
from urllib.parse import unquote, urlsplit

from build_site import dashboard_url


class Links(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.targets: list[str] = []
        self.ids: set[str] = set()

    def handle_starttag(self, tag: str, attributes: list[tuple[str, str | None]]) -> None:
        attrs = dict(attributes)
        for key in ("href", "src"):
            if attrs.get(key):
                self.targets.append(attrs[key])
        if attrs.get("id"):
            if attrs["id"] in self.ids:
                raise ValueError(f"Duplicate HTML id: {attrs['id']}")
            self.ids.add(attrs["id"])


def check(root: Path) -> None:
    root = root.resolve()
    if not (root / "index.html").is_file():
        raise ValueError("Portal needs index.html")
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    dashboard_url(config.get("dashboard_url", ""))
    for path in root.rglob("*.json"):
        json.loads(path.read_text(encoding="utf-8"))
    documents: dict[Path, Links] = {}
    for path in root.rglob("*.html"):
        parser = Links()
        parser.feed(path.read_text(encoding="utf-8"))
        documents[path] = parser
    for path, parser in documents.items():
        for target in parser.targets:
            parsed = urlsplit(target)
            if parsed.scheme:
                if parsed.scheme not in {"https", "http", "mailto", "data", "tel"}:
                    raise ValueError(f"Unsupported URL in {path.name}: {target}")
                continue
            if parsed.netloc or parsed.path.startswith("/"):
                raise ValueError(f"Use a relative path for /CNT/ compatibility: {target}")
            resolved = (path.parent / unquote(parsed.path)).resolve() if parsed.path else path
            if root != resolved and root not in resolved.parents:
                raise ValueError(f"Local URL leaves the deployed site: {target}")
            if resolved.is_dir():
                resolved = resolved / "index.html"
            if not resolved.is_file():
                raise ValueError(f"Missing local target in {path.name}: {target}")
            if parsed.fragment and resolved in documents:
                if unquote(parsed.fragment) not in documents[resolved].ids:
                    raise ValueError(f"Missing anchor in {path.name}: {target}")
    print(f"Validated {len(documents)} HTML documents and portal JSON in {root}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=Path("site"))
    check(parser.parse_args().directory)
