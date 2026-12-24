"""Lasting addresses for the sources of the research files.

Research tools often save a temporary Google search link instead of the page itself. Such a
link stops working after some weeks. This module asks Google once where each one leads and
keeps the answer beside the research files, which stay as they are.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from urllib.parse import urlsplit

import httpx

LINKS_FILE = "source_links.json"
PAUSE_SECONDS = 0.7
MAX_FAILURES_IN_A_ROW = 3
TIMEOUT = 20.0

_TEMPORARY = re.compile(
    r"^https://vertexaisearch\.cloud\.google\.com/grounding-api-redirect/", re.IGNORECASE
)


@dataclass
class LinkResult:
    """What one run found out."""

    found: int = 0
    gone: int = 0
    left: int = 0


def is_temporary(url: Optional[str]) -> bool:
    return bool(url and _TEMPORARY.match(url))


def load_links(research_dir: Path) -> dict[str, Optional[str]]:
    """Lasting address by temporary link; None where the link had already stopped working."""
    file = Path(research_dir) / LINKS_FILE
    if not file.exists():
        return {}
    data = json.loads(file.read_text(encoding="utf-8"))
    return {str(k): v if isinstance(v, str) else None for k, v in data.items()}


def _save(research_dir: Path, links: dict[str, Optional[str]]) -> None:
    file = Path(research_dir) / LINKS_FILE
    tmp = file.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(links, indent=1, sort_keys=True), encoding="utf-8")
    os.replace(tmp, file)


def temporary_links(research_dir: Path) -> list[str]:
    """Every temporary link in the research files, those of the newest files first."""
    seen: dict[str, None] = {}
    day = re.compile(r"_(\d{4}-\d{2}-\d{2})$")
    files = [p for p in Path(research_dir).glob("*.json") if day.search(p.stem)]
    for path in sorted(files, key=lambda p: p.stem[-10:], reverse=True):
        try:
            sources = json.loads(path.read_text(encoding="utf-8-sig")).get("sources") or []
        except (OSError, ValueError, AttributeError):
            continue
        for source in sources:
            url = source.get("url") if isinstance(source, dict) else None
            if is_temporary(url):
                seen.setdefault(str(url))
    return list(seen)


def lasting_url(url: Optional[str], links: dict[str, Optional[str]]) -> Optional[str]:
    """The address to show: the page itself, or None when nothing lasting is known."""
    return links.get(str(url)) if is_temporary(url) else url


def link_note(url: Optional[str], links: dict[str, Optional[str]]) -> str:
    """Why a source is shown without a link; empty when it has one or never had one."""
    if not is_temporary(url) or links.get(str(url)):
        return ""
    return "the link no longer works" if url in links else "temporary link, not looked up yet"


def _target(resp: httpx.Response) -> Optional[str]:
    place = resp.headers.get("location", "")
    parts = urlsplit(place)
    fine = resp.is_redirect and parts.scheme in ("http", "https") and parts.netloc
    return place if fine and not is_temporary(place) else None


def resolve_links(
    research_dir: Path,
    client: Optional[httpx.Client] = None,
    pause: float = PAUSE_SECONDS,
    limit: Optional[int] = None,
) -> LinkResult:
    """Ask Google where the unknown temporary links lead, one at a time.

    The pages behind them are not opened. After a few failures in a row the rest waits for
    the next run.
    """
    links = load_links(research_dir)
    todo = [url for url in temporary_links(research_dir) if url not in links]
    result = LinkResult(left=len(todo))
    own = client is None
    client = client or httpx.Client(timeout=TIMEOUT)
    failures = 0
    started = dt.datetime.now()
    try:
        for i, url in enumerate(todo[:limit]):
            if i:
                time.sleep(pause)
            try:
                resp = client.get(url, follow_redirects=False)
            except (httpx.HTTPError, httpx.InvalidURL):
                resp = None
            target = _target(resp) if resp is not None else None
            if target is None and (resp is None or resp.status_code not in (400, 404, 410)):
                failures += 1
                if failures >= MAX_FAILURES_IN_A_ROW:
                    break
                continue
            failures = 0
            links[url] = target
            result.left -= 1
            result.found += target is not None
            result.gone += target is None
            if (dt.datetime.now() - started).seconds >= 30:
                _save(research_dir, links)
                started = dt.datetime.now()
    finally:
        if own:
            client.close()
        if result.found or result.gone:
            _save(research_dir, links)
    return result
