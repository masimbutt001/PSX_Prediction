"""Requests: ask for deep research on a stock, or a research video, and track the queue."""

import pandas as pd
import streamlit as st

from psx_predictor.dashboard import state
from psx_predictor.dashboard.components.help import helped, inline_help, section_title
from psx_predictor.dashboard.components.ui import page_header
from psx_predictor.research.facts import official_numbers
from psx_predictor.research.requests import (
    VIDEO_LANGUAGES,
    RequestError,
    RequestQueue,
    ResearchRequest,
)
from psx_predictor.research.store import ResearchStore

STATUS_LABELS = {
    "pending": "Waiting",
    "in_progress": "In progress",
    "done": "Done",
    "cancelled": "Cancelled",
}

page_header(
    "Request research",
    "Ask for deep research on a stock or a narrated research video. Requests wait in "
    "data/research/requests/ until they are done.",
)

cfg = state.get_config()
paths = state.get_paths()
research_dir = paths["root"] / "research"
queue = RequestQueue(research_dir)
store = ResearchStore(research_dir=research_dir)
names = {s.symbol: s.name for s in cfg.stocks}
universe = [s.symbol for s in cfg.stocks]
researched = {f.symbol for f in store.scan() if f.is_valid}
allowed = state.commands_allowed()

FLASH_KEY = "_rq_flash"


def _numbers(stocks: list[str]) -> str:
    facts = state.stock_facts()
    return official_numbers(facts[s] for s in stocks if s in facts)


def _show_prompt(req: ResearchRequest, where: str) -> None:
    text = queue.prompt(req.id)
    st.caption(
        f"Saved as `{queue.prompt_path(req.id)}`. The copy button is at the top right of the box."
    )
    st.code(text, language="markdown", height=320)
    st.download_button(
        "Download prompt",
        text,
        file_name=f"{req.id}.md",
        mime="text/markdown",
        icon=":material/download:",
        key=f"dl_{where}_{req.id}",
    )


# ---- New request ----
section_title("New request", "rq_new", level=3)
if not allowed:
    st.warning("Requests can only be made from the dashboard on this computer.")

with st.container(border=True):
    kind_label = st.segmented_control(
        "What do you want?",
        ["Deep research", "Research video"],
        default="Deep research",
        key="rq_kind",
    )
    kind = "video" if kind_label == "Research video" else "research"
    current = state.selected_symbol()
    picked = st.multiselect(
        "Stocks",
        universe,
        default=[current] if current in universe else None,
        format_func=lambda s: f"{s} · {names.get(s, '')}",
        key="rq_symbols",
    )
    options: dict[str, object] = {}
    also_research: list[str] = []
    if kind == "video":
        c1, c2 = st.columns(2)
        options["language"] = c1.selectbox("Narration language", VIDEO_LANGUAGES, key="rq_lang")
        options["force"] = c2.checkbox(
            "Rebuild if a video already exists", value=False, key="rq_force"
        )
        missing = [s for s in picked if s not in researched]
        if missing:
            st.info(
                f"No research yet for {', '.join(missing)}. A video is made from a research "
                "file, so research has to be done first."
            )
            if st.checkbox(
                f"Also request deep research for {', '.join(missing)}",
                value=True,
                key="rq_also_research",
            ):
                also_research = missing
    note = st.text_area(
        "Anything to focus on? (optional)",
        placeholder="e.g. focus on the new refinery policy and the next dividend",
        max_chars=2000,
        key="rq_note",
    )
    if st.button(
        "Send request",
        type="primary",
        icon=":material/send:",
        disabled=not picked or not allowed,
    ):
        made: list[ResearchRequest] = []
        try:
            if also_research:
                open_research = {
                    s for r in queue.list() if r.is_open and r.kind == "research" for s in r.symbols
                }
                todo = [s for s in also_research if s not in open_research]
                if todo:
                    made.append(queue.add("research", todo, note, numbers=_numbers(todo)))
            numbers = _numbers(picked) if kind == "research" else ""
            made.append(queue.add(kind, picked, note, options, numbers))
        except RequestError as exc:
            st.error(str(exc))
        if made:
            st.session_state[FLASH_KEY] = [r.id for r in made]
            st.rerun()

flash = st.session_state.pop(FLASH_KEY, None)
if flash:
    for rid in flash:
        try:
            req = queue.get(rid)
        except RequestError:
            continue
        st.success(f"{req.label} requested for {', '.join(req.symbols)}.")
        with st.expander(f"Prompt for {req.label.lower()} · {', '.join(req.symbols)}"):
            _show_prompt(req, "new")

inline_help("How a request gets done", "rq_how")
st.markdown(
    '- **Ask Claude:** say *"do my research requests"* in the project chat. Claude reads '
    "this queue on your laptop, runs the prompt and saves the files to `data/research/`.\n"
    "- **Or do it yourself:** copy the prompt into Antigravity with this folder open.\n"
    "- **New on its own:** the daily run adds a request when a company publishes a result, when "
    "research is older than 60 days, and when a stock has none.\n"
    "- A request is marked **Done** on its own once the research file (or video) appears."
)

st.divider()

# ---- Queue ----
reqs = queue.list()
open_reqs = [r for r in reqs if r.is_open]
section_title(f"Requests ({len(open_reqs)} open)", "rq_queue", level=3)

if not reqs:
    st.info("No requests yet. Pick a stock above and send one.")
    st.stop()

show_closed = st.toggle("Show done and cancelled", value=False, key="rq_show_closed")
shown = reqs if show_closed else open_reqs
if not shown:
    st.caption("Nothing open. Turn on the toggle to see past requests.")
else:
    rows = [
        {
            "Requested": r.created.strftime("%d %b %Y %H:%M"),
            "Type": r.label,
            "Stocks": ", ".join(r.symbols),
            "Status": STATUS_LABELS.get(r.status, r.status),
            "Details": ", ".join(
                x
                for x in (
                    r.options.get("language") if r.kind == "video" else None,
                    "rebuild" if r.options.get("force") else None,
                    r.note,
                )
                if x
            ),
            "Files": ", ".join(r.outputs),
            "Id": r.id,
        }
        for r in shown
    ]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    ids = [r.id for r in shown]
    by_id = {r.id: r for r in shown}
    chosen = st.selectbox(
        "Open a request",
        ids,
        format_func=lambda i: (
            f"{by_id[i].label} · {', '.join(by_id[i].symbols)} · "
            f"{by_id[i].created:%d %b %H:%M} · {STATUS_LABELS.get(by_id[i].status)}"
        ),
        key="rq_open",
    )
    req = by_id[chosen]
    with helped("rq_detail"):
        if req.is_open:
            with st.container(horizontal=True, gap="small"):
                if req.status == "pending" and st.button(
                    "Mark in progress", icon=":material/play_arrow:", disabled=not allowed
                ):
                    queue.set_status(req.id, "in_progress")
                    st.rerun()
                if st.button("Mark done", icon=":material/check:", disabled=not allowed):
                    queue.set_status(req.id, "done")
                    st.rerun()
                if st.button("Cancel request", icon=":material/close:", disabled=not allowed):
                    queue.set_status(req.id, "cancelled")
                    st.rerun()
        elif req.status == "cancelled" and st.button(
            "Reopen", icon=":material/undo:", disabled=not allowed
        ):
            queue.set_status(req.id, "pending")
            st.rerun()
        if req.note:
            st.markdown(f"**Note:** {req.note}")
        _show_prompt(req, "open")
