"""Futures positioning from PSX market summary files, and insider filings."""

from __future__ import annotations

import datetime as dt
import gzip
import io
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from psx_predictor.flows import futures as fu
from psx_predictor.flows import insiders as ins
from psx_predictor.storage.paths import ensure_directories

SAMPLE = """01DEC2026|OGDC|0820|Oil & Gas Dev|308.01|309.99|308.01|308.78|771711|307.86|||
01DEC2026|OGDC-DECB|40|Oil & Gas Dev|311.56|312|310.2|311.17|50000|310.27|||
01DEC2026|OGDC-JAN|40|Oil & Gas Dev|313|314|312|313.5|5000|312|||
01DEC2026|OGDC-CJAN|40|Oil & Gas Dev|313|314|312|313.0|900000|312|||
01DEC2026|HUBC|0814|Hub Power|150|151|149|150.5|100000|149|||
01DEC2026|KEL|0814|K-Electric|5|5|5|5|1000|5|||
garbage line
"""


def _zip(text: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("closing11.lis", text)
    return buf.getvalue()


def test_decompress_zip_gzip_and_plain() -> None:
    assert fu.decompress(_zip("a|b")) == "a|b"
    assert fu.decompress(gzip.compress(b"a|b")) == "a|b"
    assert fu.decompress(b"a|b") == "a|b"


def test_parse_and_split_futures() -> None:
    summary = fu.parse_summary(SAMPLE)
    assert len(summary) == 6
    assert summary["date"].iloc[0] == dt.date(2026, 12, 1)
    rows = fu.split_futures(summary, underlyings=["OGDC", "HUBC"])
    # HUBC has no futures here, KEL is not wanted: OGDC spot + 3 contracts.
    assert set(rows["underlying"]) == {"OGDC"}
    assert rows["contract"].isna().sum() == 1
    assert rows.loc[rows["contract"] == "OGDC-CJAN", "cash_settled"].item()


def _rows(n: int = 60, spike_at: int = 55) -> pd.DataFrame:
    days = [d.date() for d in pd.bdate_range("2026-01-01", periods=n)]
    rng = np.random.default_rng(0)
    out = []
    spot = 100.0
    for i, d in enumerate(days):
        spot *= 1 + rng.normal(0, 0.01)
        basis = 0.01 + rng.normal(0, 0.001)
        fut_vol = 10_000.0
        if i == spike_at:
            spot *= 1.03
            basis = 0.03
            fut_vol = 60_000.0
        out.append([d, "AAA", None, False, spot, 100_000.0, spot])
        out.append([d, "AAA", "AAA-JAN", False, spot * (1 + basis), fut_vol, spot])
        out.append([d, "AAA", "AAA-CJAN", True, spot * 1.2, 1_000.0, spot])
    return pd.DataFrame(
        out, columns=["date", "underlying", "contract", "cash_settled", "close", "volume", "ldcp"]
    )


def test_positioning_flags_leveraged_buying() -> None:
    frame = fu.positioning(_rows(), "AAA")
    day = frame.iloc[55]
    # Basis uses the deliverable contract, not the cash-settled one.
    assert day["front_contract"] == "AAA-JAN"
    assert day["basis"] == pytest.approx(0.03, abs=1e-6)
    assert day["fut_share_rel"] > 1.5
    assert day["reading"] == "Leveraged buying"
    pos = fu.latest_positioning(frame)
    assert pos["leveraged_buying_10d"] == 1
    assert fu.positioning(_rows(), "NOPE").empty


def test_signal_test_has_periods_and_auc() -> None:
    frame = fu.positioning(_rows(200, spike_at=100), "AAA")
    res = fu.signal_test({"AAA": frame})
    assert {"Early", "Later", "All"} <= set(res["period"])
    auc = res[res["reading"] == "AUC basis_z"]["auc"].dropna()
    assert ((auc >= 0) & (auc <= 1)).all()


class _Resp:
    def __init__(self, status: int, content: bytes = b"") -> None:
        self.status_code = status
        self.content = content

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class _Client:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def get(self, url: str) -> Any:
        self.calls.append(url)
        day = url.rsplit("/", 1)[-1].removesuffix(".Z")
        if day == "2026-11-25":
            return _Resp(404)  # holiday
        stamp = dt.date.fromisoformat(day).strftime("%d%b%Y").upper()
        return _Resp(200, _zip(SAMPLE.replace("01DEC2026", stamp)))


def test_store_update_is_incremental(tmp_path: Path) -> None:
    paths = ensure_directories(tmp_path)
    client = _Client()
    store = fu.FuturesStore(paths, client=client, pause=0)
    res = store.update(
        since=dt.date(2026, 11, 24), until=dt.date(2026, 11, 26), underlyings=["OGDC"]
    )
    assert res["requested"] == 3 and res["stored"] == 2 and res["no_file"] == 1
    rows = store.load_rows()
    assert set(rows["date"]) == {dt.date(2026, 11, 24), dt.date(2026, 11, 26)}
    client.calls.clear()
    res = store.update(
        since=dt.date(2026, 11, 24),
        until=dt.date(2026, 11, 26),
        underlyings=["OGDC"],
        retry_missing_days=0,
    )
    assert client.calls == [] and res["requested"] == 0


def test_insider_classification_and_events() -> None:
    assert (
        ins.classify(
            "Disclosure of Interest by a Director CEO, or Executive of a Listed Company and "
            "their Spouses and the Substantial Shareholders u/c 5.6.1.(d)"
        )
        == "Insider filing"
    )
    assert ins.classify("Purchase (Buy-back) of the shares under Section 88") == "Buy-back"
    assert ins.classify("Financial Results for the Quarter") is None
    ann = pd.DataFrame(
        {
            "symbol": ["FFL", "FFL", "OGDC"],
            "title": ["Disclosure of Interest by a Director", "Board Meeting", "Buy-back"],
            "announcement_date": ["2026-11-24", "2026-11-20", "2026-10-01"],
            "document_url": ["https://x/doc.pdf", None, None],
        }
    )
    ev = ins.insider_events(ann)
    assert list(ev["symbol"]) == ["FFL", "OGDC"]
    assert list(ins.insider_events(ann, "ffl")["kind"]) == ["Insider filing"]
    s = ins.summary(ev, today=pd.Timestamp("2026-12-01"), days=30)
    assert s.set_index("symbol").loc["FFL", "insider_filings"] == 1
    assert s.set_index("symbol").loc["OGDC", "buyback_notices"] == 0


def test_company_page_keeps_scanned_image_links() -> None:
    from psx_predictor.news.dps_announcements import DPSAnnouncementsCollector

    html = """
    <div class="quote__name">Fauji Foods</div>
    <div id="announcements"><div class="tabs__panel" data-name="Company Announcement">
    <table><tr><td>Nov 24, 2026</td><td>Disclosure of Interest by a Director</td>
    <td><a href="#" data-images="288752-1.gif,288752-2.gif">View</a></td></tr></table>
    </div></div>
    """
    coll = DPSAnnouncementsCollector.__new__(DPSAnnouncementsCollector)
    items = coll.parse_company_page(html, "FFL")
    assert items and items[0].document_url == ("https://dps.psx.com.pk/download/image/288752-1.gif")


def test_store_saves_progress_and_reports_it(tmp_path: Path) -> None:
    paths = ensure_directories(tmp_path)
    seen: list[dt.date] = []
    store = fu.FuturesStore(paths, client=_Client(), pause=0)
    store.update(
        since=dt.date(2026, 11, 16),
        until=dt.date(2026, 11, 20),
        underlyings=["OGDC"],
        save_every=2,
        progress=lambda i, n, d: seen.append(d),
    )
    assert seen == sorted(seen, reverse=True) and len(seen) == 5
    assert len(store._load_state()["fetched"]) == 5
