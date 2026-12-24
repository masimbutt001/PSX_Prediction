"""Requests for new stock research or research videos, queued from the dashboard.

Each request is one JSON file in data/research/requests/<id>.json, with the filled-in
prompt next to it as <id>.prompt.md. Whoever does the work (Claude through Remote
Control, or you in Antigravity) reads the queue with `psx research requests`, runs the
prompt, and the request is marked done on its own once the expected files appear:

- research: data/research/<SYMBOL>_<date>.json dated on or after the request day, for
  every requested symbol;
- video: data/research/videos/<SYMBOL>_<date>.mp4 written after the request was made, for
  every requested symbol.
"""

import datetime
import json
import os
import re
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional
from zoneinfo import ZoneInfo

from psx_predictor.research.store import FILE_NAME_PATTERN

Kind = Literal["research", "video"]
KINDS: tuple[str, ...] = ("research", "video")
STATUSES: tuple[str, ...] = ("pending", "in_progress", "done", "cancelled")
OPEN_STATUSES: frozenset[str] = frozenset({"pending", "in_progress"})
VIDEO_LANGUAGES: tuple[str, ...] = ("English", "Urdu")

PKT = ZoneInfo("Asia/Karachi")
DOCS_DIR = Path(__file__).resolve().parents[3] / "docs" / "research"
PROMPT_FILES = {
    "research": "antigravity_research_prompt.md",
    "video": "antigravity_video_prompt.md",
}
SEPARATOR = re.compile(r"^={20,}\s*$", re.MULTILINE)
SYMBOL_RE = re.compile(r"^[A-Z0-9]{1,12}$")
MAX_NOTE_CHARS = 2000


class RequestError(ValueError):
    """Raised for a request that cannot be queued or changed."""


@dataclass
class ResearchRequest:
    """One queued request for research or a video."""

    id: str
    kind: str
    symbols: list[str]
    created_at: str  # ISO time, Pakistan time
    status: str = "pending"
    note: str = ""
    options: dict[str, Any] = field(default_factory=dict)
    updated_at: Optional[str] = None
    completed_at: Optional[str] = None
    outputs: list[str] = field(default_factory=list)

    @property
    def is_open(self) -> bool:
        return self.status in OPEN_STATUSES

    @property
    def created(self) -> datetime.datetime:
        return datetime.datetime.fromisoformat(self.created_at)

    @property
    def label(self) -> str:
        return "Deep research" if self.kind == "research" else "Research video"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ResearchRequest":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})


def _now() -> datetime.datetime:
    return datetime.datetime.now(PKT).replace(microsecond=0)


def normalize_symbols(symbols: list[str] | str) -> list[str]:
    """Upper-case, de-duplicated symbols in the given order; raises on a bad symbol."""
    if isinstance(symbols, str):
        symbols = re.split(r"[,\s]+", symbols)
    out: list[str] = []
    for raw in symbols:
        sym = raw.strip().upper()
        if not sym:
            continue
        if not SYMBOL_RE.match(sym):
            raise RequestError(f"'{raw}' is not a stock symbol.")
        if sym not in out:
            out.append(sym)
    if not out:
        raise RequestError("Pick at least one stock.")
    return out


# ------------------------------------------------------------------ prompts


def prompt_body(kind: str, docs_dir: Path = DOCS_DIR) -> str:
    """The part of a prompt template between its two ==== lines (the text to paste)."""
    if kind not in PROMPT_FILES:
        raise RequestError(f"Unknown request type '{kind}'.")
    text = (Path(docs_dir) / PROMPT_FILES[kind]).read_text(encoding="utf-8")
    parts = SEPARATOR.split(text)
    return parts[1].strip() if len(parts) >= 3 else text.strip()


def _set_line(text: str, key: str, value: str) -> str:
    """Replace the value of the first `KEY: ...` line, keeping any trailing comment."""
    pattern = re.compile(rf"^({re.escape(key)}:[ \t]*)(\S[^#\n]*?)([ \t]+#[^\n]*)?$", re.M)
    if not pattern.search(text):
        raise RequestError(f"Prompt template has no '{key}:' line.")

    def repl(m: re.Match[str]) -> str:
        comment = m.group(3) or ""
        if not comment:
            return f"{m.group(1)}{value}"
        width = len(m.group(2)) + len(comment) - len(comment.lstrip())
        return f"{m.group(1)}{value.ljust(width - 1)} {comment.lstrip()}"

    return pattern.sub(repl, text, count=1)


def build_prompt(
    kind: str,
    symbols: list[str],
    note: str = "",
    options: Optional[dict[str, Any]] = None,
    docs_dir: Path = DOCS_DIR,
    numbers: str = "",
) -> str:
    """The ready-to-run prompt for a request, from the templates in docs/research/.

    `numbers` are the official figures of the stocks (`facts.official_numbers`).
    """
    opts = options or {}
    body = prompt_body(kind, docs_dir)
    syms = ", ".join(symbols)
    body = _set_line(body, "SYMBOLS", syms)
    if kind == "video":
        body = _set_line(body, "ONLY_LATEST", "true")
        body = _set_line(body, "FORCE", "true" if opts.get("force") else "false")
        language = str(opts.get("language") or "English")
        body = _set_line(body, "LANGUAGE", language)
    if kind == "research" and numbers:
        body += (
            "\n\n## Official numbers\n\nFrom PSX, collected by the app. Your numbers must "
            "agree with these (rule 11).\n\n" + numbers
        )
    if note.strip():
        body += (
            "\n\n## Extra instructions from the requester\n\n"
            + note.strip()
            + "\n\nFollow these on top of everything above; where they conflict with the "
            "file formats or schema, the formats and schema win."
        )
    return body + "\n"


# ------------------------------------------------------------------ queue


class RequestQueue:
    """Research and video requests stored in <research_dir>/requests/."""

    def __init__(self, research_dir: Path, docs_dir: Path = DOCS_DIR) -> None:
        self.research_dir = Path(research_dir)
        self.dir = self.research_dir / "requests"
        self.docs_dir = Path(docs_dir)

    def _path(self, request_id: str) -> Path:
        if not re.fullmatch(r"[A-Za-z0-9_-]{4,64}", request_id):
            raise RequestError(f"Bad request id '{request_id}'.")
        return self.dir / f"{request_id}.json"

    def prompt_path(self, request_id: str) -> Path:
        return self._path(request_id).with_suffix(".prompt.md")

    def _save(self, req: ResearchRequest) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        path = self._path(req.id)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(asdict(req), indent=2), encoding="utf-8")
        os.replace(tmp, path)

    def add(
        self,
        kind: str,
        symbols: list[str] | str,
        note: str = "",
        options: Optional[dict[str, Any]] = None,
        numbers: str = "",
    ) -> ResearchRequest:
        """Queue a request and write its prompt. One open request per kind and stock."""
        if kind not in KINDS:
            raise RequestError(f"Unknown request type '{kind}'.")
        syms = normalize_symbols(symbols)
        note = (note or "").strip()
        if len(note) > MAX_NOTE_CHARS:
            raise RequestError(f"Keep the note under {MAX_NOTE_CHARS} characters.")
        opts = dict(options or {})
        if kind == "video":
            lang = opts.get("language") or "English"
            if lang not in VIDEO_LANGUAGES:
                raise RequestError(f"Language must be one of {', '.join(VIDEO_LANGUAGES)}.")
            opts = {"language": lang, "force": bool(opts.get("force"))}
        else:
            opts = {}

        busy = {
            s for r in self.list(refresh=True) if r.is_open and r.kind == kind for s in r.symbols
        }
        dupes = [s for s in syms if s in busy]
        if dupes:
            raise RequestError(f"There is already an open {kind} request for {', '.join(dupes)}.")

        now = _now()
        req = ResearchRequest(
            id=f"{now:%Y%m%d-%H%M%S}-{kind}-{uuid.uuid4().hex[:6]}",
            kind=kind,
            symbols=syms,
            created_at=now.isoformat(),
            note=note,
            options=opts,
            updated_at=now.isoformat(),
        )
        prompt = build_prompt(kind, syms, note, opts, self.docs_dir, numbers)
        self._save(req)
        self.prompt_path(req.id).write_text(prompt, encoding="utf-8")
        return req

    def get(self, request_id: str) -> ResearchRequest:
        path = self._path(request_id)
        if not path.exists():
            raise RequestError(f"No request '{request_id}'.")
        return ResearchRequest.from_dict(json.loads(path.read_text(encoding="utf-8-sig")))

    def prompt(self, request_id: str) -> str:
        path = self.prompt_path(request_id)
        if path.exists():
            return path.read_text(encoding="utf-8")
        req = self.get(request_id)
        return build_prompt(req.kind, req.symbols, req.note, req.options, self.docs_dir)

    def list(self, refresh: bool = True) -> list[ResearchRequest]:
        """All requests, newest first. With refresh, open ones are checked against disk."""
        if not self.dir.exists():
            return []
        out = []
        for path in self.dir.glob("*.json"):
            try:
                req = ResearchRequest.from_dict(json.loads(path.read_text(encoding="utf-8-sig")))
            except (OSError, ValueError, TypeError):
                continue
            if refresh and req.is_open:
                req = self._refresh(req)
            out.append(req)
        out.sort(key=lambda r: r.created_at, reverse=True)
        return out

    def set_status(self, request_id: str, status: str) -> ResearchRequest:
        if status not in STATUSES:
            raise RequestError(f"Status must be one of {', '.join(STATUSES)}.")
        req = self.get(request_id)
        now = _now().isoformat()
        req.status = status
        req.updated_at = now
        req.completed_at = now if status == "done" else None
        self._save(req)
        return req

    # -------------------------------------------------------------- completion

    def outputs_for(self, req: ResearchRequest) -> dict[str, Optional[Path]]:
        """For each symbol, the newest file that satisfies the request, or None."""
        found: dict[str, Optional[Path]] = {s: None for s in req.symbols}
        created = req.created
        if req.kind == "research":
            for path in self.research_dir.glob("*.json"):
                m = FILE_NAME_PATTERN.match(path.stem)
                if not m or m.group("symbol") not in found:
                    continue
                try:
                    day = datetime.date.fromisoformat(m.group("date"))
                except ValueError:
                    continue
                if day >= created.date():
                    best = found[m.group("symbol")]
                    if best is None or path.name > best.name:
                        found[m.group("symbol")] = path
        else:
            videos = self.research_dir / "videos"
            cutoff = created.timestamp()
            for path in videos.glob("*.mp4") if videos.exists() else []:
                m = FILE_NAME_PATTERN.match(path.stem)
                if not m or m.group("symbol") not in found:
                    continue
                if path.stat().st_mtime >= cutoff:
                    best = found[m.group("symbol")]
                    if best is None or path.name > best.name:
                        found[m.group("symbol")] = path
        return found

    def _refresh(self, req: ResearchRequest) -> ResearchRequest:
        found = self.outputs_for(req)
        if all(p is not None for p in found.values()):
            now = _now().isoformat()
            req.status = "done"
            req.updated_at = now
            req.completed_at = now
            req.outputs = [p.name for p in found.values() if p is not None]
            self._save(req)
        return req
