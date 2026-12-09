#!/usr/bin/env python3
"""Validate local page references and machine-readable evidence."""
import json
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

SITE = Path(__file__).resolve().parent.parent / "docs" / "reading"


class Page(HTMLParser):
    def __init__(self, path):
        super().__init__()
        self.path = path
        self.ids = set()
        self.references = []
        self.errors = []
        self.feed(path.read_text(encoding="utf-8"))

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        anchor = attrs.get("id")
        if anchor:
            if anchor in self.ids:
                self.errors.append(f"Duplicate id {anchor!r}")
            self.ids.add(anchor)
        for name in ("href", "src"):
            if value := attrs.get(name):
                self.references.append(value)
        if tag == "img" and "alt" not in attrs:
            self.errors.append(f"Image has no alt attribute: {attrs.get('src')}")


def main():
    pages = {path: Page(path) for path in SITE.rglob("*.html")}
    errors = []
    for path, page in pages.items():
        for link in page.references:
            url = urlsplit(link)
            if url.scheme or url.netloc:
                continue
            target = path if not url.path else (path.parent / unquote(url.path)).resolve()
            if target.is_dir():
                target = target / "index.html"
            if not target.is_relative_to(SITE) or not target.is_file():
                page.errors.append(f"Broken local reference {link!r}")
            elif url.fragment and target in pages and unquote(url.fragment) not in pages[target].ids:
                page.errors.append(f"Broken local anchor {link!r}")
        errors.extend(f"{path.relative_to(SITE)}: {error}" for error in page.errors)

    evidence = list((SITE / "evidence").glob("*.json"))
    for path in evidence:
        try:
            json.loads(path.read_text(encoding="utf-8"))
        except (UnicodeError, ValueError) as error:
            errors.append(f"{path.relative_to(SITE)}: {error}")

    if errors:
        raise SystemExit("\n".join(errors))
    print(f"Verified {len(pages)} HTML pages and {len(evidence)} JSON evidence files")


if __name__ == "__main__":
    main()
