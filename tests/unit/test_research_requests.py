"""Tests for research and video requests queued from the dashboard."""

import datetime
import os
import time
from pathlib import Path

import pytest
from typer.testing import CliRunner

from psx_predictor.research.requests import (
    RequestError,
    RequestQueue,
    build_prompt,
    normalize_symbols,
    prompt_body,
)


@pytest.fixture
def queue(tmp_path: Path) -> RequestQueue:
    return RequestQueue(tmp_path / "research")


def test_normalize_symbols() -> None:
    assert normalize_symbols("ogdc, ppl OGDC") == ["OGDC", "PPL"]
    with pytest.raises(RequestError):
        normalize_symbols([" "])
    with pytest.raises(RequestError):
        normalize_symbols(["OG/DC"])


def test_prompt_body_is_the_part_between_separators() -> None:
    body = prompt_body("research")
    assert body.startswith("## Task")
    assert "====" not in body
    assert "Copy everything between" not in body


def test_research_prompt_sets_symbols_and_note() -> None:
    text = build_prompt("research", ["LUCK", "PPL"], note="Look at the cement exports")
    assert "\nSYMBOLS: LUCK, PPL\n" in text
    assert "SYMBOLS: OGDC" not in text
    assert text.rstrip().splitlines()[-1].startswith("Follow these")
    assert "Look at the cement exports" in text


def test_video_prompt_settings() -> None:
    text = build_prompt("video", ["OGDC"], options={"language": "Urdu", "force": True})
    lines = {ln.split(":")[0]: ln for ln in text.splitlines() if ":" in ln}
    assert lines["SYMBOLS"].startswith("SYMBOLS: OGDC ") and "# ALL" in lines["SYMBOLS"]
    assert lines["ONLY_LATEST"].startswith("ONLY_LATEST: true")
    assert lines["FORCE"].startswith("FORCE: true")
    assert lines["LANGUAGE"].startswith("LANGUAGE: Urdu")
    assert "Extra instructions" not in text


def test_add_writes_request_and_prompt(queue: RequestQueue) -> None:
    req = queue.add("research", ["ogdc"], note="dividends")
    assert req.status == "pending" and req.symbols == ["OGDC"] and req.options == {}
    assert queue.get(req.id).note == "dividends"
    assert "SYMBOLS: OGDC" in queue.prompt(req.id)
    assert queue.prompt_path(req.id).exists()
    assert [r.id for r in queue.list()] == [req.id]


def test_one_open_request_per_kind_and_stock(queue: RequestQueue) -> None:
    queue.add("research", ["OGDC"])
    with pytest.raises(RequestError, match="already an open"):
        queue.add("research", ["PPL", "OGDC"])
    queue.add("video", ["OGDC"])  # a different kind is fine


def test_cancel_frees_the_stock(queue: RequestQueue) -> None:
    req = queue.add("research", ["OGDC"])
    queue.set_status(req.id, "cancelled")
    assert not queue.get(req.id).is_open
    queue.add("research", ["OGDC"])
    with pytest.raises(RequestError):
        queue.set_status(req.id, "lost")


def test_bad_inputs(queue: RequestQueue) -> None:
    with pytest.raises(RequestError):
        queue.add("podcast", ["OGDC"])
    with pytest.raises(RequestError):
        queue.add("video", ["OGDC"], options={"language": "French"})
    with pytest.raises(RequestError):
        queue.get("../../etc")


def test_research_request_closes_when_files_appear(queue: RequestQueue) -> None:
    req = queue.add("research", ["OGDC", "PPL"])
    today = req.created.date()
    old = today - datetime.timedelta(days=3)
    (queue.research_dir / f"OGDC_{old}.json").write_text("{}")
    (queue.research_dir / f"OGDC_{today}.json").write_text("{}")
    assert queue.list()[0].status == "pending"  # PPL still missing
    (queue.research_dir / f"PPL_{today}.json").write_text("{}")
    done = queue.list()[0]
    assert done.status == "done" and done.completed_at
    assert sorted(done.outputs) == [f"OGDC_{today}.json", f"PPL_{today}.json"]
    assert queue.get(req.id).status == "done"  # saved


def test_video_request_needs_a_new_video(queue: RequestQueue) -> None:
    videos = queue.research_dir / "videos"
    videos.mkdir(parents=True)
    stale = videos / "OGDC_2026-11-20.mp4"
    stale.write_bytes(b"x")
    past = time.time() - 86400
    os.utime(stale, (past, past))
    req = queue.add("video", ["OGDC"])
    assert queue.list()[0].status == "pending"
    stale.write_bytes(b"new")  # rebuilt after the request
    assert queue.get(req.id).status == "pending"
    assert queue.list()[0].status == "done"


def test_cli_request_commands(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from psx_predictor.cli.main import app

    monkeypatch.setenv("PSX_DATA_DIR", str(tmp_path))
    runner = CliRunner()
    res = runner.invoke(app, ["research", "request", "research", "OGDC"])
    assert res.exit_code == 0, res.output
    res = runner.invoke(app, ["research", "request", "research", "OGDC"])
    assert res.exit_code == 1
    queue = RequestQueue(tmp_path / "research")
    rid = queue.list()[0].id
    res = runner.invoke(app, ["research", "requests"])
    assert res.exit_code == 0 and "OGDC" in res.output
    res = runner.invoke(app, ["research", "request-prompt", rid])
    assert res.exit_code == 0 and "SYMBOLS: OGDC" in res.output
    res = runner.invoke(app, ["research", "request-status", rid, "in_progress"])
    assert res.exit_code == 0
    assert queue.get(rid).status == "in_progress"


def test_requests_page_sends_a_video_request_with_research(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Asking for a video of an unresearched stock also queues its research."""
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    from psx_predictor.dashboard import state
    from psx_predictor.dashboard.state import SYMBOL_KEY

    monkeypatch.setattr(state, "commands_allowed", lambda: True)
    dash = Path(__file__).resolve().parents[2] / "src" / "psx_predictor" / "dashboard"
    st.cache_data.clear()
    st.cache_resource.clear()
    monkeypatch.setenv("PSX_DATA_DIR", str(tmp_path))
    at = AppTest.from_file(str(dash / "app.py"), default_timeout=120)
    at.session_state[SYMBOL_KEY] = "OGDC"
    at.run()
    at.switch_page(str(dash / "views" / "requests.py"))
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    at.segmented_control(key="rq_kind").set_value("Research video").run()
    assert at.checkbox(key="rq_also_research").value is True
    at.text_area(key="rq_note").input("Short please").run()
    next(b for b in at.button if b.label == "Send request").click().run()
    assert not at.exception, [e.value for e in at.exception]
    reqs = RequestQueue(tmp_path / "research").list()
    assert sorted((r.kind, tuple(r.symbols), r.note) for r in reqs) == [
        ("research", ("OGDC",), "Short please"),
        ("video", ("OGDC",), "Short please"),
    ]
    assert any("requested for OGDC" in s.value for s in at.success)
