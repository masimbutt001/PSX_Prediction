"""Charts for the Phase 3 quant studies: risk cone, volatility gauge, pair spread,
Oil Money lead-lag and rolling correlation."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from psx_predictor.dashboard.theme import MONO_FAMILY, Mode, palette, style_figure

if TYPE_CHECKING:
    from psx_predictor.quant.risk import RiskCone


def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def risk_cone_chart(
    history: pd.Series, cone: "RiskCone", sessions: int = 126, mode: Optional[Mode] = None
) -> go.Figure:
    """Recent adjusted closes, then the simulated 5-95% and 25-75% ranges and median."""
    p = palette(mode)
    fig = go.Figure()
    hist = history.tail(sessions)
    x_hist = pd.to_datetime(pd.Series(list(hist.index)))
    fig.add_trace(
        go.Scatter(x=x_hist, y=hist.to_numpy(), name="Price", line={"color": p.text, "width": 1.6})
    )
    x_fut = pd.to_datetime(pd.Series([cone.last_date, *cone.dates]))

    def band(pct: int) -> np.ndarray:
        return np.r_[cone.last_price, cone.bands[pct]]

    for lo, hi, alpha, label in ((5, 95, 0.12, "5-95% range"), (25, 75, 0.22, "25-75% range")):
        fig.add_trace(
            go.Scatter(x=x_fut, y=band(hi), line={"width": 0}, hoverinfo="skip", showlegend=False)
        )
        fig.add_trace(
            go.Scatter(
                x=x_fut,
                y=band(lo),
                name=label,
                line={"width": 0},
                fill="tonexty",
                fillcolor=_rgba(p.accent, alpha),
                hovertemplate=f"{label}: %{{y:,.2f}}<extra></extra>",
            )
        )
    fig.add_trace(
        go.Scatter(
            x=x_fut,
            y=band(50),
            name="Median path",
            line={"color": p.accent, "width": 2, "dash": "dot"},
        )
    )
    style_figure(fig, height=320, mode=mode)
    fig.update_layout(legend={"orientation": "h", "y": 1.08, "x": 0})
    fig.update_yaxes(tickformat=",.0f")
    return fig


def vol_gauge(percentile: float, vol_now: float, mode: Optional[Mode] = None) -> go.Figure:
    """Where today's volatility sits in its own 3-year range (0 = calmest)."""
    p = palette(mode)
    pct = float(np.clip(percentile * 100, 0, 100))
    fig = go.Figure(
        go.Indicator(
            mode="gauge",
            value=pct,
            gauge={
                "axis": {"range": [0, 100], "tickvals": [0, 25, 80, 100], "ticksuffix": ""},
                "bar": {"color": "rgba(0,0,0,0)", "thickness": 0},
                "threshold": {
                    "line": {"color": p.text, "width": 4},
                    "thickness": 1.0,
                    "value": pct,
                },
                "bgcolor": "rgba(0,0,0,0)",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 25], "color": p.up_soft},
                    {"range": [25, 80], "color": p.hold_soft},
                    {"range": [80, 100], "color": p.down_soft},
                ],
            },
        )
    )
    fig.add_annotation(
        text=f"<b>{vol_now:.0%}</b>",
        x=0.5,
        y=0.12,
        showarrow=False,
        font={"size": 22, "family": MONO_FAMILY, "color": p.text},
    )
    fig.add_annotation(
        text="volatility, annualised",
        x=0.5,
        y=-0.06,
        showarrow=False,
        font={"size": 11, "color": p.muted},
    )
    style_figure(fig, height=180, mode=mode)
    fig.update_layout(margin={"l": 18, "r": 18, "t": 10, "b": 10})
    return fig


def spread_chart(
    frame: pd.DataFrame,
    entry_z: float = 2.0,
    a: str = "A",
    b: str = "B",
    mode: Optional[Mode] = None,
) -> go.Figure:
    """Gap z-score between two stocks, with the entry bands and the leg held."""
    p = palette(mode)
    x = pd.to_datetime(pd.Series(list(frame.index)))
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x, y=frame["z"], name="Gap (sd from normal)", line={"color": p.accent, "width": 1.4}
        )
    )
    for level, color in ((entry_z, p.down), (-entry_z, p.up), (0.0, p.muted)):
        fig.add_hline(y=level, line={"color": color, "width": 1, "dash": "dot"})
    for col, name, color in (("pos_a", f"Holding {a}", p.up), ("pos_b", f"Holding {b}", p.sma50)):
        if col in frame and frame[col].sum() > 0:
            held = frame[col].to_numpy() > 0
            fig.add_trace(
                go.Scatter(
                    x=x[held],
                    y=frame["z"].to_numpy()[held],
                    mode="markers",
                    name=name,
                    marker={"color": color, "size": 4},
                )
            )
    style_figure(fig, height=280, mode=mode)
    fig.update_layout(legend={"orientation": "h", "y": 1.1, "x": 0})
    return fig


def lead_lag_chart(lead: pd.DataFrame, mode: Optional[Mode] = None) -> go.Figure:
    """Correlation of each stock with Brent shifted by `lag` sessions."""
    p = palette(mode)
    colors = [p.accent, p.sma20, p.sma50, p.up, p.down]
    fig = go.Figure()
    for i, (sym, g) in enumerate(lead.groupby("symbol", sort=True)):
        fig.add_trace(
            go.Bar(
                x=g["lag"],
                y=g["corr"],
                name=str(sym),
                marker_color=colors[i % len(colors)],
                hovertemplate=f"{sym} lag %{{x}}: %{{y:.2f}}<extra></extra>",
            )
        )
    style_figure(fig, height=260, mode=mode)
    fig.update_layout(barmode="group", hovermode="closest", legend={"orientation": "h", "y": 1.1})
    fig.update_xaxes(title_text="Sessions Brent moved earlier (negative: later)", dtick=1)
    return fig


def lines_chart(
    frame: pd.DataFrame, height: int = 260, percent: bool = False, mode: Optional[Mode] = None
) -> go.Figure:
    """One line per column (rolling correlations, or prices scaled to start at 100)."""
    p = palette(mode)
    colors = [p.accent, p.sma20, p.sma50, p.up, p.down, p.muted]
    fig = go.Figure()
    x = pd.to_datetime(pd.Series(list(frame.index)))
    for i, col in enumerate(frame.columns):
        fig.add_trace(
            go.Scatter(
                x=x,
                y=frame[col],
                name=str(col),
                line={"color": colors[i % len(colors)], "width": 1.6},
            )
        )
    style_figure(fig, height=height, mode=mode)
    fig.update_layout(legend={"orientation": "h", "y": 1.1, "x": 0})
    if percent:
        fig.update_yaxes(tickformat=".0%")
    return fig


def weights_chart(
    weights: pd.DataFrame, methods: list[str], names: dict[str, str], mode: Optional[Mode] = None
) -> go.Figure:
    """Horizontal grouped bars: each stock's weight under each scheme."""
    p = palette(mode)
    colors = [p.muted, p.accent, p.up, p.sma20, p.sma50]
    order = weights[methods[-1]].sort_values().index
    fig = go.Figure()
    for i, m in enumerate(methods):
        fig.add_trace(
            go.Bar(
                y=list(order),
                x=weights.loc[order, m],
                orientation="h",
                name=names.get(m, m),
                marker_color=colors[i % len(colors)],
                hovertemplate=f"%{{y}} {names.get(m, m)}: %{{x:.1%}}<extra></extra>",
            )
        )
    style_figure(fig, height=max(320, 22 * len(order)), mode=mode)
    fig.update_layout(barmode="group", hovermode="closest", legend={"orientation": "h", "y": 1.04})
    fig.update_xaxes(tickformat=".1%")
    fig.update_yaxes(gridcolor="rgba(0,0,0,0)", tickfont={"family": None})
    return fig


def network_chart(
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    size_by: Optional[pd.Series] = None,
    mode: Optional[Mode] = None,
) -> go.Figure:
    """Minimum spanning tree: stocks close together move together; colour is the group."""
    p = palette(mode)
    colors = [p.accent, p.sma20, p.sma50, p.up, p.down, p.muted, p.warn]
    fig = go.Figure()
    xs: list[Optional[float]] = []
    ys: list[Optional[float]] = []
    for _, e in edges.iterrows():
        xs += [float(nodes.loc[e["a"], "x"]), float(nodes.loc[e["b"], "x"]), None]
        ys += [float(nodes.loc[e["a"], "y"]), float(nodes.loc[e["b"], "y"]), None]
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=ys,
            mode="lines",
            line={"color": p.border, "width": 1.2},
            hoverinfo="skip",
            showlegend=False,
        )
    )
    sizes = (
        10 + 120 * size_by.reindex(nodes.index).fillna(0).to_numpy()
        if size_by is not None
        else np.full(len(nodes), 14.0)
    )
    fig.add_trace(
        go.Scatter(
            x=nodes["x"],
            y=nodes["y"],
            mode="markers+text",
            text=list(nodes.index),
            textposition="top center",
            textfont={"size": 10, "color": p.text},
            marker={
                "size": sizes,
                "color": [colors[(int(c) - 1) % len(colors)] for c in nodes["cluster"]],
                "line": {"color": p.surface, "width": 1},
            },
            customdata=np.c_[nodes["cluster"], nodes["degree"], nodes["avg_corr"]],
            hovertemplate=(
                "%{text}<br>group %{customdata[0]} · %{customdata[1]} links · "
                "avg corr %{customdata[2]:.2f}<extra></extra>"
            ),
            showlegend=False,
        )
    )
    style_figure(fig, height=420, mode=mode)
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, scaleanchor="x")
    return fig


def correlation_heatmap(
    corr: pd.DataFrame, order: list[str], mode: Optional[Mode] = None
) -> go.Figure:
    """Correlation matrix with stocks ordered by group."""
    p = palette(mode)
    c = corr.loc[order, order]
    fig = go.Figure(
        go.Heatmap(
            z=c.to_numpy(),
            x=order,
            y=order,
            zmin=-1,
            zmax=1,
            colorscale=[[0.0, p.down], [0.5, p.surface2], [1.0, p.accent]],
            hovertemplate="%{y} / %{x}: %{z:.2f}<extra></extra>",
            colorbar={"thickness": 10},
        )
    )
    style_figure(fig, height=520, mode=mode)
    fig.update_layout(hovermode="closest")
    fig.update_yaxes(autorange="reversed", tickfont={"size": 9})
    fig.update_xaxes(tickfont={"size": 9})
    return fig


def smart_money_chart(
    frame: pd.DataFrame, sessions: int = 126, mode: Optional[Mode] = None
) -> go.Figure:
    """Price with heavy-volume markers, the daily score, and the A/D line against OBV."""
    from plotly.subplots import make_subplots

    p = palette(mode)
    f = frame.tail(sessions)
    x = pd.to_datetime(pd.Series(list(f.index)))
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.5, 0.22, 0.28],
        vertical_spacing=0.04,
        specs=[[{}], [{}], [{"secondary_y": True}]],
    )
    fig.add_trace(
        go.Scatter(x=x, y=f["close"], name="Price", line={"color": p.text, "width": 1.5}),
        row=1,
        col=1,
    )
    markers = (
        ("spike_up", "Heavy buying", "triangle-up", p.up),
        ("spike_down", "Heavy selling", "triangle-down", p.down),
        ("absorption", "Absorption", "diamond", p.warn),
        ("bull_divergence", "Bullish divergence", "circle-open", p.up),
        ("bear_divergence", "Bearish divergence", "circle-open", p.down),
    )
    for col, name, symbol, color in markers:
        hit = f[col].to_numpy(dtype=bool)
        if not hit.any():
            continue
        # Divergences mark the first session of each run only, so the chart stays readable.
        if "divergence" in col:
            prev = np.r_[False, hit[:-1]]
            hit = hit & ~prev
        fig.add_trace(
            go.Scatter(
                x=x[hit],
                y=f["close"].to_numpy()[hit],
                mode="markers",
                name=name,
                marker={"symbol": symbol, "size": 9, "color": color, "line": {"width": 1.5}},
                customdata=f["rel_volume"].to_numpy()[hit],
                hovertemplate=f"{name}: %{{customdata:.1f}}x avg volume<extra></extra>",
            ),
            row=1,
            col=1,
        )
    score = f["score"]
    fig.add_trace(
        go.Bar(
            x=x,
            y=score,
            name="Score",
            marker={"color": [p.up if v >= 0 else p.down for v in score.fillna(0)]},
            hovertemplate="Score %{y:+.0f}<extra></extra>",
            showlegend=False,
        ),
        row=2,
        col=1,
    )
    for level in (40, 15, -15, -40):
        fig.add_hline(y=level, line={"color": p.muted, "width": 1, "dash": "dot"}, row=2, col=1)
    fig.add_trace(
        go.Scatter(x=x, y=f["ad_line"], name="A/D line", line={"color": p.accent, "width": 1.4}),
        row=3,
        col=1,
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=x, y=f["obv"], name="OBV", line={"color": p.sma50, "width": 1.2, "dash": "dot"}
        ),
        row=3,
        col=1,
        secondary_y=True,
    )
    style_figure(fig, height=520, mode=mode)
    fig.update_layout(legend={"orientation": "h", "y": 1.06, "x": 0}, bargap=0.1)
    fig.update_yaxes(tickformat=",.0f", row=1, col=1)
    fig.update_yaxes(range=[-100, 100], title_text="Score", row=2, col=1)
    fig.update_yaxes(showticklabels=False, row=3, col=1)
    fig.update_yaxes(showticklabels=False, row=3, col=1, secondary_y=True)
    return fig


def futures_chart(
    frame: pd.DataFrame, sessions: int = 126, mode: Optional[Mode] = None
) -> go.Figure:
    """Futures share of volume (bars) and the basis against the ready price (line)."""
    from plotly.subplots import make_subplots

    p = palette(mode)
    f = frame.tail(sessions)
    x = pd.to_datetime(pd.Series(list(f.index)))
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    colors = [
        p.up if r == "Leveraged buying" else p.down if r == "Leveraged selling" else p.accent_soft
        for r in f["reading"]
    ]
    fig.add_trace(
        go.Bar(
            x=x,
            y=f["fut_share"],
            name="Futures share of volume",
            marker={"color": colors},
            hovertemplate="Futures share %{y:.0%}<extra></extra>",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=f["basis"],
            name="Basis (futures over ready)",
            line={"color": p.text, "width": 1.5},
            hovertemplate="Basis %{y:+.2%}<extra></extra>",
        ),
        secondary_y=True,
    )
    style_figure(fig, height=280, mode=mode)
    fig.update_layout(legend={"orientation": "h", "y": 1.1, "x": 0}, bargap=0.1)
    fig.update_yaxes(tickformat=".0%", secondary_y=False)
    fig.update_yaxes(tickformat="+.1%", secondary_y=True, showgrid=False)
    return fig
