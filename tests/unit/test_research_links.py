"""Temporary Google links in the research sources and the pages behind them."""

import json
from pathlib import Path

import httpx
import pytest

from psx_predictor.research import links
from psx_predictor.research.links import (
    lasting_url,
    link_note,
    load_links,
    resolve_links,
    temporary_links,
)
from psx_predictor.research.store import ResearchStore

BASE = "https://vertexaisearch.cloud.google.com/grounding-api-redirect/"
SAMPLE = Path(__file__).resolve().parents[1] / "fixtures" / "research" / "OGDC_2026-11-20.json"


def _write(folder: Path, day: str, *urls: str) -> Path:
    report = json.loads(SAMPLE.read_text(encoding="utf-8"))
    report |= {"research_date": day}
    report["sources"] = [
        {**report["sources"][0], "id": f"S{i}", "url": url} for i, url in enumerate(urls, 1)
    ]
    path = folder / f"OGDC_{day}.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    return path


def _client(answers: dict[str, httpx.Response], asked: list[str]) -> httpx.Client:
    def answer(request: httpx.Request) -> httpx.Response:
        asked.append(str(request.url).removeprefix(BASE))
        return answers.get(asked[-1], httpx.Response(503))

    return httpx.Client(transport=httpx.MockTransport(answer))


def _to(place: str) -> httpx.Response:
    return httpx.Response(302, headers={"location": place})


def test_links_are_looked_up_once_and_the_files_stay(tmp_path: Path) -> None:
    old = _write(tmp_path, "2026-11-20", BASE + "a", "https://www.dawn.com/news/1")
    _write(tmp_path, "2026-12-16", BASE + "b", BASE + "a")
    before = old.read_bytes()
    assert temporary_links(tmp_path) == [BASE + "b", BASE + "a"]

    asked: list[str] = []
    page = _to("https://www.brecorder.com/news/9")
    client = _client({"b": page, "a": httpx.Response(404)}, asked)
    result = resolve_links(tmp_path, client, pause=0)
    assert (result.found, result.gone, result.left) == (1, 1, 0)
    assert old.read_bytes() == before

    found = load_links(tmp_path)
    assert lasting_url(BASE + "b", found) == "https://www.brecorder.com/news/9"
    assert lasting_url(BASE + "a", found) is None
    assert lasting_url("https://www.dawn.com/news/1", found) == "https://www.dawn.com/news/1"
    assert link_note(BASE + "a", found) == "the link no longer works"
    assert link_note(BASE + "c", found) == "temporary link, not looked up yet"
    assert link_note(BASE + "b", found) == link_note(None, found) == ""

    assert resolve_links(tmp_path, client, pause=0).left == 0 and asked == ["b", "a"]
    # The list of links is not taken for a research file.
    assert len(ResearchStore(research_dir=tmp_path).scan()) == 2


@pytest.mark.parametrize("place", ["javascript:alert(1)", "/search", BASE + "again", ""])
def test_only_real_page_addresses_are_kept(tmp_path: Path, place: str) -> None:
    _write(tmp_path, "2026-12-16", BASE + "a")
    result = resolve_links(tmp_path, _client({"a": _to(place)}, []), pause=0)
    assert result.found == result.gone == 0 and result.left == 1
    assert not (tmp_path / links.LINKS_FILE).exists()


def test_it_stops_when_google_does_not_answer(tmp_path: Path) -> None:
    _write(tmp_path, "2026-12-16", *(BASE + str(i) for i in range(8)))
    asked: list[str] = []
    result = resolve_links(tmp_path, _client({"0": _to("https://a.pk/")}, asked), pause=0)
    assert asked == ["0", "1", "2", "3"] and (result.found, result.left) == (1, 7)


def test_validation_mentions_temporary_links(tmp_path: Path) -> None:
    path = _write(tmp_path, "2026-12-16", BASE + "a", "https://www.dawn.com/news/1")
    file = ResearchStore(research_dir=tmp_path).load_file(path)
    assert file.is_valid
    assert any("1 of 2 sources are temporary Google links" in w for w in file.warnings)
