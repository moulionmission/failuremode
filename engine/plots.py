"""
engine/plots.py
All visualizations for FailureMode — competing risks dashboard.
"""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd

BLUE   = "#2A5C8B"
ORANGE = "#E07B39"
GREEN  = "#26A69A"
RED    = "#C0392B"
PURPLE = "#8E44AD"
GRAY   = "#95A5A6"
BG     = "#FAFAF8"
GRID   = "#E8E8E4"

def _base(title="", height=400):
    return dict(
        title=dict(text=title, font=dict(size=13, color="#1C1C1A"), x=0.01),
        paper_bgcolor=BG, plot_bgcolor="white",
        font=dict(family="Inter, sans-serif", size=11, color="#444"),
        margin=dict(l=55, r=25, t=50, b=50),
        height=height,
        xaxis=dict(showgrid=True, gridcolor=GRID, linecolor=GRID),
        yaxis=dict(showgrid=True, gridcolor=GRID, linecolor=GRID,
                   range=[0, 1], tickformat=".0%"),
        legend=dict(orientation="h", y=-0.18),
    )


def plot_km_vs_cif(km: dict, cif: dict,
                   cause_label: str, unit: str) -> go.Figure:
    """
    The key visualization — KM (biased) vs CIF (correct) side by side.
    The gap between them IS the competing risks bias.
    """
    fig = go.Figure()

    # KM — naive, biased
    fig.add_trace(go.Scatter(
        x=km["timeline"], y=km["cif"],
        mode="lines", name="Naïve KM (biased)",
        line=dict(color=RED, width=2.5, dash="dash"),
        hovertemplate="%{y:.1%} at %{x:.1f} " + unit + "<extra>Naïve KM</extra>",
    ))
    fig.add_trace(go.Scatter(
        x=np.concatenate([km["timeline"], km["timeline"][::-1]]),
        y=np.concatenate([km["ci_upper"], km["ci_lower"][::-1]]),
        fill="toself", fillcolor="rgba(192,57,43,0.08)",
        line=dict(color="rgba(0,0,0,0)"), showlegend=False, hoverinfo="skip",
    ))

    # CIF — correct
    fig.add_trace(go.Scatter(
        x=cif["timeline"], y=cif["cif"],
        mode="lines", name="Cumulative Incidence (correct)",
        line=dict(color=BLUE, width=2.5),
        hovertemplate="%{y:.1%} at %{x:.1f} " + unit + "<extra>CIF</extra>",
    ))
    fig.add_trace(go.Scatter(
        x=np.concatenate([cif["timeline"], cif["timeline"][::-1]]),
        y=np.concatenate([cif["ci_upper"], cif["ci_lower"][::-1]]),
        fill="toself", fillcolor="rgba(42,92,139,0.08)",
        line=dict(color="rgba(0,0,0,0)"), showlegend=False, hoverinfo="skip",
    ))

    layout = _base(f"Failure Probability — {cause_label}", height=420)
    layout["xaxis"]["title"] = f"Time ({unit})"
    layout["yaxis"]["title"] = "Cumulative Failure Probability"
    layout["annotations"] = [dict(
        x=0.5, y=1.07, xref="paper", yref="paper",
        text="Gap between lines = bias from ignoring competing failure modes",
        showarrow=False, font=dict(size=10, color=GRAY)
    )]
    fig.update_layout(**layout)
    return fig


def plot_bias_curve(bias: dict, unit: str) -> go.Figure:
    """
    Show the bias curve explicitly — how much KM overestimates at each timepoint.
    """
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=bias["timeline"], y=bias["bias_curve"],
        mode="lines", fill="tozeroy",
        fillcolor="rgba(192,57,43,0.12)",
        line=dict(color=RED, width=2),
        name="Overestimation bias",
        hovertemplate="Bias: +%{y:.1%} at %{x:.1f} " + unit + "<extra></extra>",
    ))

    # Mark max bias
    fig.add_trace(go.Scatter(
        x=[bias["max_bias_time"]], y=[bias["max_bias_val"]],
        mode="markers+text",
        marker=dict(size=10, color=RED, symbol="diamond"),
        text=[f"  Peak bias: +{bias['max_bias_val']:.1%}"],
        textposition="middle right",
        textfont=dict(size=10, color=RED),
        showlegend=False,
    ))

    fig.add_hline(y=0, line_color=GRAY, line_width=1)

    layout = _base("Bias Introduced by Ignoring Competing Risks", height=320)
    layout["xaxis"]["title"] = f"Time ({unit})"
    layout["yaxis"]["title"] = "KM − CIF (overestimation)"
    layout["yaxis"]["tickformat"] = ".1%"
    layout["yaxis"]["range"] = [0, max(bias["bias_curve"].max() * 1.3, 0.02)]
    fig.update_layout(**layout)
    return fig


def plot_all_causes(df: pd.DataFrame, failure_labels: dict,
                    unit: str) -> go.Figure:
    """
    CIF curves for all failure causes simultaneously.
    They should sum to ≤ 1 at any timepoint — a sanity check.
    """
    from lifelines import AalenJohansenFitter
    colors = [BLUE, ORANGE, GREEN, PURPLE, RED]

    fig = go.Figure()
    for i, (cause, label) in enumerate(failure_labels.items()):
        try:
            ajf = AalenJohansenFitter()
            ajf.fit(df["time"], df["event"], event_of_interest=cause)
            tl  = ajf.cumulative_density_.index.values
            cif = ajf.cumulative_density_.iloc[:, 0].values
            fig.add_trace(go.Scatter(
                x=tl, y=cif, mode="lines", name=label,
                line=dict(color=colors[i % len(colors)], width=2.2),
                hovertemplate=f"{label}: %{{y:.1%}}<extra></extra>",
            ))
        except Exception:
            pass

    layout = _base("Cumulative Incidence — All Failure Modes", height=380)
    layout["xaxis"]["title"] = f"Time ({unit})"
    layout["yaxis"]["title"] = "Cumulative Incidence"
    layout["annotations"] = [dict(
        x=0.5, y=1.07, xref="paper", yref="paper",
        text="All curves combined = total failure probability (always ≤ 100%)",
        showarrow=False, font=dict(size=10, color=GRAY)
    )]
    fig.update_layout(**layout)
    return fig


def plot_covariate_effects(fg_result: dict, cause_label: str) -> go.Figure:
    """Forest plot of Fine-Gray subdistribution hazard ratios."""
    if not fg_result.get("success") or "summary" not in fg_result:
        fig = go.Figure()
        fig.add_annotation(text="Fine-Gray model not available",
                           x=0.5, y=0.5, xref="paper", yref="paper",
                           showarrow=False, font=dict(size=12, color=GRAY))
        fig.update_layout(**_base())
        return fig

    summary = fg_result["summary"]
    covs    = summary.index.tolist()
    shrs    = summary["SHR"].values
    lo      = summary["ci_lower"].values
    hi      = summary["ci_upper"].values
    pvals   = summary["p_value"].values
    colors  = [BLUE if p < 0.05 else GRAY for p in pvals]

    fig = go.Figure()
    for i, (cov, shr, l, h, c) in enumerate(zip(covs, shrs, lo, hi, colors)):
        err_lo = abs(shr - np.exp(l)) if not np.isnan(l) else 0.1
        err_hi = abs(np.exp(h) - shr) if not np.isnan(h) else 0.1
        fig.add_trace(go.Scatter(
            x=[shr], y=[cov.replace("_", " ").title()],
            error_x=dict(type="data", symmetric=False,
                         array=[err_hi], arrayminus=[err_lo],
                         color=c, thickness=2, width=6),
            mode="markers",
            marker=dict(size=10, color=c, symbol="diamond"),
            showlegend=False,
            hovertemplate=f"SHR={shr:.3f}<extra>{cov}</extra>",
        ))

    fig.add_vline(x=1, line_dash="dash", line_color=RED, line_width=1)
    layout = _base(f"Fine-Gray SHRs — {cause_label}", height=300)
    layout["xaxis"]["title"] = "Subdistribution Hazard Ratio (SHR > 1 = ↑ risk)"
    layout["xaxis"]["tickformat"] = ".2f"
    layout["yaxis"]["autorange"] = "reversed"
    layout["yaxis"]["tickformat"] = ""
    fig.update_layout(**layout)
    return fig


def plot_event_breakdown(df: pd.DataFrame,
                         failure_labels: dict) -> go.Figure:
    """Pie/bar showing event distribution."""
    counts = []
    labels = []
    colors_list = [RED, ORANGE, GREEN, PURPLE]

    for cause, label in failure_labels.items():
        counts.append((df["event"] == cause).sum())
        labels.append(label)
    counts.append((df["event"] == 0).sum())
    labels.append("Still Running")
    colors_list.append(GRAY)

    fig = go.Figure(go.Bar(
        x=labels, y=counts,
        marker_color=colors_list[:len(labels)],
        text=counts, textposition="outside",
    ))
    layout = _base("Event Distribution", height=300)
    layout["yaxis"]["title"]     = "Count"
    layout["yaxis"]["tickformat"] = ""
    layout["yaxis"]["range"]     = None
    layout["xaxis"]["title"]     = ""
    fig.update_layout(**layout)
    return fig
