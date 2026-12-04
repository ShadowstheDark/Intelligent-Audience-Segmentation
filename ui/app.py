"""Demo UI for Intelligent Audience Segmentation. Talks only to the FastAPI service over HTTP.

    uvicorn api.main:app            (in one terminal)
    streamlit run ui/app.py         (in another, from the project folder so .streamlit/config.toml applies)

Set SEGMENTS_API_URL if the API is not on http://127.0.0.1:8000.
"""
from __future__ import annotations

import csv
import html
import io
import math
import os
import re
from datetime import date
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import altair as alt
import pandas as pd
import requests
import streamlit as st

# Not "localhost": on Windows it tries IPv6 first and uvicorn listens on IPv4 only, adding ~2 s per call.
API_URL = os.getenv("SEGMENTS_API_URL", "http://127.0.0.1:8000").rstrip("/")
TIMEOUT_S = 120

PAGE_OVERVIEW = "Overview"
PAGE_INSIGHTS = "Customer insights"
PAGE_LOOKALIKE = "Find lookalike customers"
PAGE_SCORE = "Score new customers"
PAGE_MODELS = "Model management"

SEGMENT_COLORS = ["#2DD4BF", "#818CF8", "#FBBF24", "#38BDF8", "#C084FC", "#34D399", "#F472B6", "#94A3B8"]
VALUE_COLORS = SEGMENT_COLORS + ["#A3E635", "#FB923C"]

# (label on screen, format of one average)
MEASURES = {
    "age": ("Age", "{:.0f} yrs"),
    "total_spend": ("Total spend", "${:,.0f}"),
    "customer_lifetime_value": ("Lifetime value", "${:,.0f}"),
    "total_purchases": ("Purchases", "{:.1f}"),
    "basket_size_avg": ("Basket size", "${:,.0f}"),
    "days_since_purchase": ("Days since last purchase", "{:.0f}"),
    "total_sessions": ("Website visits", "{:.0f}"),
    "engagement_score": ("Engagement", "{:.0f}"),
    "email_engagement_rate": ("Opens emails", "{:.0%}"),
    "promotion_response_rate": ("Uses promotions", "{:.0%}"),
    "cart_abandonment_rate": ("Abandons cart", "{:.0%}"),
    "brand_loyalty_score": ("Brand loyalty", "{:.0f}"),
    "churn_probability": ("Churn risk", "{:.0%}"),
}
CONSENTS = {"consent_marketing": "Marketing", "consent_email": "Email", "consent_sms": "Text messages"}
MIXES = {
    "device_preference": "Device",
    "preferred_channel": "Preferred channel",
    "income_level": "Income",
    "primary_interests": "Interests",
    "location": "Location",
    "person_gender": "Gender",
}


# --- API access ----------------------------------------------------------------------------------------


class ApiError(Exception):
    """A message that is safe and readable to show on screen."""


def _detail(resp: requests.Response) -> str:
    try:
        detail = resp.json().get("detail")
    except ValueError:
        return resp.text[:200]
    if isinstance(detail, list):
        return "; ".join(str(d.get("msg", d)) for d in detail)
    return str(detail)


def _request(method: str, path: str, **kwargs: Any) -> requests.Response:
    try:
        resp = requests.request(method, f"{API_URL}{path}", timeout=TIMEOUT_S, **kwargs)
    except requests.ConnectionError:
        raise ApiError(
            f"The segmentation service isn't reachable at {API_URL}. "
            "Start it with `uvicorn api.main:app` and refresh this page."
        )
    except requests.Timeout:
        raise ApiError("The segmentation service took too long to answer. Please try again.")
    if resp.status_code == 503:
        raise ApiError("The service is running, but it can't reach the customer database right now.")
    if resp.status_code == 404:
        raise ApiError(f"Nothing found: {_detail(resp)}")
    if resp.status_code == 409:
        raise ApiError(_detail(resp))
    if resp.status_code in (400, 422):
        raise ApiError(f"The request wasn't accepted: {_detail(resp)}")
    if resp.status_code >= 500:
        raise ApiError("Something went wrong inside the service. Check the API logs for details.")
    return resp


def call_api(method: str, path: str, **kwargs: Any) -> Any:
    return _request(method, path, **kwargs).json()


def call_api_bytes(method: str, path: str, **kwargs: Any) -> bytes:
    return _request(method, path, **kwargs).content


def _safe_slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", value).strip("_") or "export"


@st.cache_data(ttl=30, show_spinner=False)
def _fetch_routes(api_url: str) -> Set[str]:
    return set(requests.get(f"{api_url}/openapi.json", timeout=5).json()["paths"])


def available_routes() -> Optional[Set[str]]:
    """Paths the running API offers, or None if it can't be reached. Failures are not cached."""
    try:
        return _fetch_routes(API_URL)
    except (requests.RequestException, ValueError, KeyError):
        return None


# --- Formatting and chart helpers ----------------------------------------------------------------------


def money(v: Optional[float]) -> str:
    return "—" if v is None else f"${v:,.0f}"


def pct(v: Optional[float], digits: int = 0) -> str:
    return "—" if v is None else f"{v * 100:.{digits}f}%"


def when(ts: Optional[str]) -> str:
    return "unknown" if not ts else pd.Timestamp(ts).strftime("%d %b %Y, %H:%M")


# Side-by-side columns wrap onto a new row below ~320 px instead of squeezing their content, and the
# headline numbers / segment cards are CSS grids that fit as many per row as the width allows.
STYLES = """
<style>
[data-testid="stHorizontalBlock"] { flex-wrap: wrap; row-gap: 1rem; }
[data-testid="stColumn"] { min-width: min(100%, 320px); }
.kpi-grid, .seg-grid { display: grid; gap: .75rem; margin: .25rem 0 1rem; }
.kpi-grid { grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); }
.seg-grid { grid-template-columns: repeat(auto-fill, minmax(290px, 1fr)); }
.kpi, .seg-card { background: #131C31; border: 1px solid #22304D; border-radius: .7rem; padding: .85rem 1rem;
                  min-width: 0; }
.seg-card { border-top: 3px solid var(--accent); container-type: inline-size; }
.kpi-label { font-size: .85rem; color: #94A3B8; }
.kpi-value { font-size: clamp(1.35rem, 2.1vw, 2rem); font-weight: 600; color: #E2E8F0; line-height: 1.25;
             overflow-wrap: anywhere; }
.kpi-sub, .seg-note { font-size: .8rem; color: #94A3B8; margin-top: .2rem; }
.seg-title { font-size: 1.15rem; font-weight: 600; color: #E2E8F0; margin-bottom: .6rem; }
.seg-title .dot { display: inline-block; width: .7rem; height: .7rem; border-radius: 50%;
                  background: var(--accent); margin-right: .45rem; }
.seg-stats { display: grid; grid-template-columns: repeat(2, 1fr); gap: .6rem .9rem; }
@container (min-width: 460px) { .seg-stats { grid-template-columns: repeat(4, 1fr); } }
.seg-value { font-size: 1.3rem; font-weight: 600; color: #E2E8F0; overflow-wrap: anywhere; }
.seg-note { margin-top: .7rem; padding-top: .55rem; border-top: 1px solid #22304D; }
</style>
"""

# (label, value, small text under the value, hover help)
Kpi = Tuple[str, str, Optional[str], Optional[str]]


def kpi_grid(items: Sequence[Kpi]) -> None:
    cards = "".join(
        f'<div class="kpi" title="{html.escape(hint or "")}"><div class="kpi-label">{html.escape(label)}'
        f'{" ⓘ" if hint else ""}</div><div class="kpi-value">{html.escape(value)}</div>'
        + (f'<div class="kpi-sub">{html.escape(sub)}</div>' if sub else "")
        + "</div>"
        for label, value, sub, hint in items
    )
    st.markdown(f'<div class="kpi-grid">{cards}</div>', unsafe_allow_html=True)


def segment_cards(cards: Sequence[Dict[str, Any]]) -> None:
    """Each card: name, accent colour, stats [(label, value)], and an optional note."""
    out = []
    for c in cards:
        stats = "".join(
            f'<div><div class="kpi-label">{html.escape(k)}</div><div class="seg-value">{html.escape(v)}</div></div>'
            for k, v in c["stats"]
        )
        note = f'<div class="seg-note">{html.escape(c["note"])}</div>' if c.get("note") else ""
        out.append(
            f'<div class="seg-card" style="--accent:{c["color"]}"><div class="seg-title"><span class="dot"></span>'
            f'{html.escape(c["name"])}</div><div class="seg-stats">{stats}</div>{note}</div>'
        )
    st.markdown(f'<div class="seg-grid">{"".join(out)}</div>', unsafe_allow_html=True)


def segment_scale(names: List[str]) -> alt.Scale:
    """Same colour for the same segment on every chart."""
    domain = sorted(names)
    return alt.Scale(domain=domain, range=SEGMENT_COLORS[: len(domain)])


def segment_color(name: str, names: List[str]) -> str:
    return SEGMENT_COLORS[sorted(names).index(name) % len(SEGMENT_COLORS)]


def bottom_legend(columns: int = 2) -> alt.Legend:
    return alt.Legend(title=None, orient="bottom", columns=columns, symbolStrokeWidth=0, labelLimit=180)


def donut(df: pd.DataFrame, category: str, value: str, scale: Optional[alt.Scale] = None,
          height: int = 260) -> alt.Chart:
    scale = scale or alt.Scale(range=VALUE_COLORS)
    return (
        alt.Chart(df)
        .mark_arc(
            outerRadius=alt.expr("min(width, height) * 0.48"),
            innerRadius=alt.expr("min(width, height) * 0.27"),
            stroke="#0B1220", strokeWidth=2,
        )
        .encode(
            theta=alt.Theta(f"{value}:Q", stack=True),
            color=alt.Color(f"{category}:N", scale=scale, legend=bottom_legend()),
            order=alt.Order(f"{value}:Q", sort="descending"),
            tooltip=[alt.Tooltip(f"{category}:N"), alt.Tooltip(f"{value}:Q", format=",")],
        )
        .properties(height=height)
    )


def ranked_bars(df: pd.DataFrame, category: str, value: str, color: str, fmt: str = ",") -> alt.Chart:
    return (
        alt.Chart(df)
        .mark_bar(color=color, cornerRadiusEnd=3)
        .encode(
            x=alt.X(f"{value}:Q", title=None, axis=alt.Axis(format=fmt)),
            y=alt.Y(f"{category}:N", sort="-x", title=None),
            tooltip=[alt.Tooltip(f"{category}:N"), alt.Tooltip(f"{value}:Q", format=fmt)],
        )
        .properties(height=28 * len(df) + 20)
    )


def standouts(seg: Dict[str, Optional[float]], overall: Dict[str, Optional[float]], n: int = 2) -> List[str]:
    """The n behaviours where a segment differs most from the average customer."""
    skip = {"customer_lifetime_value", "churn_probability"}
    ratios = []
    for key, (label, _) in MEASURES.items():
        v, base = seg.get(key), overall.get(key)
        if key in skip or not v or not base:
            continue
        ratios.append((abs(math.log(v / base)), label, v / base))
    ratios.sort(reverse=True)
    return [f"{'▲' if r >= 1 else '▼'} {label} {r:.1f}× average" for _, label, r in ratios[:n]]


# --- Overview ------------------------------------------------------------------------------------------


def model_health_card(routes: Set[str]) -> None:
    """Render the confidence-based model health banner and baseline vs. current metrics."""
    route = "/models/health" if "/models/health" in routes else ("/model/health" if "/model/health" in routes else None)
    if not route:
        return

    try:
        health = call_api("GET", route)
    except ApiError as exc:
        st.info(f"Model health check unavailable: {exc}", title="Model health unavailable", icon=":material/info:")
        return

    status = health.get("status", "unknown")
    message = health.get("message", "")
    base_low = health.get("baseline_low_conf_share")
    curr_low = health.get("current_low_conf_share")
    base_avg = health.get("baseline_avg_conf")
    curr_avg = health.get("current_avg_conf")
    n_scored = health.get("n_scored") or 0
    last_scored_at = health.get("last_scored_at")

    with st.container(border=True):
        if status == "healthy":
            st.success(message, title="Model healthy", icon=":material/check_circle:")
        elif status == "warning":
            st.warning(message, title="Consider retraining", icon=":material/warning:")
        else:
            st.info(message, title="Model health unknown", icon=":material/help:")

        if curr_low is not None and curr_avg is not None:
            if base_low is not None:
                diff_low = round((curr_low - base_low) * 100, 1)
                delta_low: Any = 0 if diff_low == 0 else f"{diff_low:+.1f} pp"
                desc_low = f"vs. {base_low:.1%} training"
            else:
                delta_low, desc_low = None, None

            if base_avg is not None:
                diff_avg = round(curr_avg - base_avg, 2)
                delta_avg: Any = 0 if diff_avg == 0 else f"{diff_avg:+.2f}"
                desc_avg = f"vs. {base_avg:.2f} training"
            else:
                delta_avg, desc_avg = None, None

            with st.container(horizontal=True):
                st.metric(
                    "Low-confidence share",
                    pct(curr_low, 1),
                    delta=delta_low,
                    delta_color="inverse",
                    delta_description=desc_low,
                    border=True,
                    help="Share of scored customers sitting near a segment border (confidence < 0.2). Lower is better.",
                )
                st.metric(
                    "Average confidence",
                    f"{curr_avg:.2f}",
                    delta=delta_avg,
                    delta_color="normal",
                    delta_description=desc_avg,
                    border=True,
                    help="How clearly scored customers fit their assigned segment (0 to 1). Higher is better.",
                )
            st.caption(
                f"Latest scoring batch: **{n_scored:,}** customers scored on **{when(last_scored_at)}**."
            )
        elif base_low is not None and base_avg is not None:
            with st.container(horizontal=True):
                st.metric(
                    "Training low-confidence share",
                    pct(base_low, 1),
                    border=True,
                    help="Baseline share of training customers with confidence below 0.2.",
                )
                st.metric(
                    "Training average confidence",
                    f"{base_avg:.2f}",
                    border=True,
                    help="Baseline average confidence from training.",
                )


def page_overview(routes: Set[str]) -> None:
    data = call_api("GET", "/segments/latest")
    segments: List[Dict[str, Any]] = data["segments"]
    names = [s["segment_name"] for s in segments]
    profiles = call_api("GET", "/segments/latest/profile") if "/segments/latest/profile" in routes else None

    st.title("Customer segments")
    st.caption(f"Model version **{data['model_version']}** · last updated **{when(data['batch_timestamp'])}**")
    model_health_card(routes)

    total = data["total_customers"]
    avg_value = sum((s["avg_clv"] or 0) * s["customer_count"] for s in segments) / total
    avg_churn = sum((s["avg_churn_probability"] or 0) * s["customer_count"] for s in segments) / total
    at_risk = sum(s["customer_count"] for s in segments if (s["avg_churn_probability"] or 0) >= 0.5)
    kpi_grid([
        ("Customers", f"{total:,}", None, None),
        ("Segments", str(len(segments)), None, None),
        ("Avg. lifetime value", money(avg_value), None, None),
        ("Avg. churn risk", pct(avg_churn), None, None),
        ("In high-risk segments", f"{at_risk:,}", f"{at_risk / total:.0%} of customers",
         "Customers in segments whose average churn risk is 50% or more"),
    ])

    df = pd.DataFrame(segments).rename(columns={"segment_name": "Segment", "customer_count": "Customers"})
    df["Share"] = df["share"]
    df["Lifetime value"] = df["avg_clv"]
    df["Churn risk"] = df["avg_churn_probability"]
    scale = segment_scale(names)

    left, right = st.columns([2, 3])
    with left.container(border=True):
        st.subheader("Who makes up the customer base")
        st.altair_chart(donut(df, "Segment", "Customers", scale, height=320), width="stretch")
    with right.container(border=True):
        st.subheader("Value vs. churn risk")
        bubbles = alt.Chart(df).encode(
            x=alt.X("Lifetime value:Q", scale=alt.Scale(type="log"), axis=alt.Axis(format="$,.0f"),
                    title="Average lifetime value (log scale)"),
            y=alt.Y("Churn risk:Q", axis=alt.Axis(format="%"), title="Average churn risk"),
        )
        chart = bubbles.mark_circle(opacity=0.85, stroke="#0B1220").encode(
            size=alt.Size("Customers:Q", scale=alt.Scale(range=[300, 3000]), legend=None),
            color=alt.Color("Segment:N", scale=scale, legend=bottom_legend(2)),
            tooltip=["Segment", alt.Tooltip("Customers:Q", format=","), alt.Tooltip("Lifetime value:Q", format="$,.0f"),
                     alt.Tooltip("Churn risk:Q", format=".0%")],
        )
        st.altair_chart(chart.properties(height=340), width="stretch")
        st.caption("Bottom-right: valuable customers who are staying. Top-left: low value and likely to leave. "
                   "Bubble size = number of customers. Hover a bubble for details.")

    st.subheader("Segments at a glance")
    by_name = {p["segment_name"]: p for p in profiles["segments"]} if profiles else {}
    segment_cards([
        {
            "name": seg["segment_name"],
            "color": segment_color(seg["segment_name"], names),
            "stats": [
                ("Customers", f"{seg['customer_count']:,}"),
                ("Share", pct(seg["share"], 1)),
                ("Avg. value", money(seg["avg_clv"])),
                ("Churn risk", pct(seg["avg_churn_probability"])),
            ],
            "note": "  ·  ".join(standouts(by_name[seg["segment_name"]]["averages"], profiles["overall"]["averages"]))
            if seg["segment_name"] in by_name else None,
        }
        for seg in segments
    ])


# --- Customer insights ---------------------------------------------------------------------------------


def comparison_heatmap(profiles: Dict[str, Any]) -> alt.Chart:
    overall = profiles["overall"]["averages"]
    rows = []
    for seg in profiles["segments"]:
        for key, (label, fmt) in MEASURES.items():
            v, base = seg["averages"].get(key), overall.get(key)
            if v is None or not base:
                continue
            ratio = v / base
            rows.append({
                "Segment": seg["segment_name"], "Measure": label, "level": max(-2.0, min(2.0, math.log2(ratio))),
                "Compared with average": f"{ratio:.1f}×", "Segment average": fmt.format(v),
                "All customers": fmt.format(base),
            })
    df = pd.DataFrame(rows)
    # Measures as rows, segments as columns: stays readable on narrow screens (6 columns, not 13).
    base = alt.Chart(df).encode(
        x=alt.X("Segment:N", title=None,
                axis=alt.Axis(labelAngle=-25, orient="top", labelLimit=150, labelOverlap=False)),
        y=alt.Y("Measure:N", sort=[m[0] for m in MEASURES.values()], title=None,
                axis=alt.Axis(labelLimit=180)),
    )
    tooltip = ["Segment", "Measure", "Segment average", "All customers", "Compared with average"]
    cells = base.mark_rect(cornerRadius=3).encode(
        color=alt.Color("level:Q", scale=alt.Scale(scheme="purplegreen", domain=[-2, 2]), legend=None),
        tooltip=tooltip,
    )
    labels = base.mark_text(fontSize=12, fontWeight="bold").encode(
        text="Compared with average:N",
        color=alt.condition("abs(datum.level) > 1.1", alt.value("#FFFFFF"), alt.value("#0B1220")),
        tooltip=tooltip,
    )
    return (cells + labels).properties(height=34 * len(MEASURES) + 20)


def page_insights(routes: Set[str]) -> None:
    profiles = call_api("GET", "/segments/latest/profile")
    segments = profiles["segments"]
    names = [s["segment_name"] for s in segments]
    overall = profiles["overall"]
    mixes = pd.DataFrame(profiles["mixes"])

    st.title("Customer insights")
    st.caption(f"{overall['customer_count']:,} customers · model version **{profiles['model_version']}**")

    with st.container(border=True):
        st.subheader("How each segment compares with the average customer")
        st.caption("2.0× means twice the average, 0.5× means half. Green = higher than average, purple = lower "
                   "(higher isn't always better: look at churn risk). Hover a cell for the actual numbers.")
        st.altair_chart(comparison_heatmap(profiles), width="stretch")

    with st.container(border=True):
        st.subheader("What each segment is made of")
        attr_label = st.radio("Show", list(MIXES.values()), horizontal=True, label_visibility="collapsed")
        attr = next(k for k, v in MIXES.items() if v == attr_label)
        mix = mixes[mixes["attribute"] == attr]
        chart = alt.Chart(mix).mark_bar().encode(
            y=alt.Y("segment_name:N", title=None),
            x=alt.X("customer_count:Q", stack="normalize", axis=alt.Axis(format="%"), title="Share of segment"),
            color=alt.Color("value:N", scale=alt.Scale(range=VALUE_COLORS), legend=bottom_legend(3)),
            order=alt.Order("customer_count:Q", sort="descending"),
            tooltip=[alt.Tooltip("segment_name:N", title="Segment"), alt.Tooltip("value:N", title=attr_label),
                     alt.Tooltip("customer_count:Q", format=",", title="Customers")],
        ).properties(height=48 * len(segments) + 20)
        st.altair_chart(chart, width="stretch")

    st.subheader("Zoom into one segment")
    name = st.selectbox("Segment", names, label_visibility="collapsed")
    seg = next(s for s in segments if s["segment_name"] == name)
    avg = seg["averages"]
    color = segment_color(name, names)

    base = overall["averages"]
    kpi_grid([
        ("Customers", f"{seg['customer_count']:,}", f"{seg['customer_count'] / overall['customer_count']:.0%} of all",
         None),
        ("Average age", f"{avg['age']:.0f}", f"average {base['age']:.0f}", None),
        ("Total spend", money(avg["total_spend"]), f"{avg['total_spend'] / base['total_spend']:.1f}× average", None),
        ("Days since last purchase", f"{avg['days_since_purchase']:.0f}", f"average {base['days_since_purchase']:.0f}",
         None),
        ("Churn risk", pct(avg["churn_probability"]), f"average {pct(base['churn_probability'])}", None),
    ])

    seg_mix = mixes[mixes["segment_name"] == name]
    cols = st.columns(3)
    for col, attr in zip(cols, ["device_preference", "person_gender", "income_level"]):
        with col.container(border=True):
            st.markdown(f"**{MIXES[attr]}**")
            st.altair_chart(donut(seg_mix[seg_mix["attribute"] == attr], "value", "customer_count", height=220),
                            width="stretch")

    left, mid, right = st.columns(3)
    for col, attr in [(left, "primary_interests"), (mid, "location")]:
        with col.container(border=True):
            st.markdown(f"**Top {MIXES[attr].lower()}**")
            top = seg_mix[seg_mix["attribute"] == attr].nlargest(6, "customer_count")
            st.altair_chart(ranked_bars(top, "value", "customer_count", color), width="stretch")
    with right.container(border=True):
        st.markdown("**Who agreed to be contacted**")
        consent = pd.DataFrame(
            [{"Channel": label, "Who": who, "Share": src[key]}
             for key, label in CONSENTS.items()
             for who, src in [(name, avg), ("All customers", overall["averages"])]
             if src.get(key) is not None]
        )
        chart = alt.Chart(consent).mark_bar(cornerRadiusEnd=3).encode(
            y=alt.Y("Channel:N", title=None),
            yOffset=alt.YOffset("Who:N", sort=[name, "All customers"]),
            x=alt.X("Share:Q", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1]), title=None),
            color=alt.Color("Who:N", scale=alt.Scale(domain=[name, "All customers"], range=[color, "#475569"]),
                            legend=alt.Legend(title=None, orient="bottom")),
            tooltip=["Channel", "Who", alt.Tooltip("Share:Q", format=".0%")],
        ).properties(height=200)
        st.altair_chart(chart, width="stretch")

    if "/segments/{segment_id}/export" in routes:
        with st.container(border=True):
            st.markdown(f"**Export {name} for marketing (CSV)**")
            e1, e2 = st.columns([2, 2], vertical_alignment="bottom")
            min_conf = e1.slider(
                "Minimum confidence",
                0.0,
                1.0,
                0.0,
                step=0.05,
                key="export_min_conf",
                help="Raise this to export only customers who clearly fit this segment.",
            )
            consented_only = e2.checkbox(
                "Consented & active customers only",
                value=True,
                key="export_consented_only",
                help="Only includes Active accounts with marketing consent (GDPR-safe default).",
            )
            export_filename = (
                f"{_safe_slug(seg['segment_id'])}_{_safe_slug(profiles['model_version'])}_{date.today().isoformat()}.csv"
            )
            seg_id_for_export = seg["segment_id"]

            def _fetch_segment_csv(
                sid: str = seg_id_for_export,
                mc: float = min_conf,
                co: bool = consented_only,
            ) -> bytes:
                return call_api_bytes(
                    "GET",
                    f"/segments/{sid}/export",
                    params={"min_confidence": mc, "consented_only": co},
                )

            st.download_button(
                "Download segment (CSV)",
                data=_fetch_segment_csv,
                file_name=export_filename,
                mime="text/csv",
                icon=":material/download:",
                type="primary",
                on_click="ignore",
            )
            st.caption(
                "Exports customer IDs, segment, confidence, and scoring time only — no names, emails, or personal details."
            )

    with st.expander(f"Example customers in {name}"):
        page = call_api("GET", "/segments/latest/customers", params={"segment_id": seg["segment_id"], "limit": 25})
        rows = pd.DataFrame(page["rows"])
        if rows.empty:
            st.write("No customers to show.")
        else:
            table = pd.DataFrame({
                "Customer": rows["subject_id"],
                "Lifetime value": rows["customer_lifetime_value"],
                "Total spend": rows["total_spend"],
                "Days since last purchase": rows["days_since_last_purchase"],
                "Churn risk (%)": rows["churn_probability"].astype(float) * 100,
                "Fit to segment (%)": rows["confidence_score"].astype(float) * 100,
            })
            st.dataframe(
                table, hide_index=True, width="stretch",
                column_config={
                    "Lifetime value": st.column_config.NumberColumn(format="$%.0f"),
                    "Total spend": st.column_config.NumberColumn(format="$%.0f"),
                    "Churn risk (%)": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.0f%%"),
                    "Fit to segment (%)": st.column_config.ProgressColumn(
                        min_value=0, max_value=100, format="%.0f%%",
                        help="How clearly the customer belongs here rather than in the next-closest segment"),
                },
            )
            st.caption(f"Showing {len(rows)} of {page['total']:,} customers.")


# --- Lookalike -----------------------------------------------------------------------------------------

STATUSES = ["Active", "Inactive", "Suspended"]
GENDERS = ["Any", "Female", "Male", "Other"]
THRESHOLD_LEVELS = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
EXAMPLE_QUERY = (
    "SELECT c.subject_id FROM customers c JOIN customer_features f USING (subject_id)\n"
    "WHERE c.consent_marketing = true -- hard\n"
    "  AND c.customer_status = 'Active' -- hard\n"
    "  AND f.total_spend >= 5000 -- soft\n"
    "  AND f.days_since_purchase <= 60 -- soft"
)
RULE_GUIDE = """
**Format:** one condition per line after `WHERE`, each ending in `-- hard` or `-- soft`.

- **hard** = who may be in the audience at all (consent, status). Unlabelled lines count as hard.
- **soft** = what your best customers look like. Best customers = hard **and** soft.
- Use `c.` for the customer record and `f.` for behaviour. Wrap an `OR` in brackets so it stays one rule:
  `(f.location = 'Chicago' OR f.location = 'Houston') -- soft`
- Only `SELECT` over `customers` and `customer_features` is allowed; anything that could change data is rejected.

| Customer record (`c.`) | Behaviour (`f.`) |
|---|---|
| `consent_marketing`, `consent_email`, `consent_sms`, `consent_gdpr` | `total_spend`, `total_purchases`, `basket_size_avg` |
| `customer_status` ('Active', 'Inactive', 'Suspended') | `days_since_purchase`, `total_sessions`, `engagement_score` |
| `person_gender` ('Female', 'Male', 'Other') | `age`, `location`, `primary_interests`, `device_preference` |
| `customer_type` ('Individual', 'Business') | `churn_probability`, `customer_lifetime_value`, `income_level` |
"""


def build_rule_query(r: Dict[str, Any]) -> str:
    """Turn the form into the API's rule format: hard = who may be targeted, soft = who to copy."""
    hard: List[str] = [f"c.{flag} = true" for flag in r["consents"]]
    hard.append("c.customer_status IN (" + ", ".join(f"'{s}'" for s in r["statuses"]) + ")")
    soft: List[str] = []
    if r["min_spend"] > 0:
        soft.append(f"f.total_spend >= {int(r['min_spend'])}")
    if r["max_days"] < 365:
        soft.append(f"f.days_since_purchase <= {int(r['max_days'])}")
    if r["min_engagement"] > 0:
        soft.append(f"f.engagement_score >= {int(r['min_engagement'])}")
    if r["gender"] != "Any":
        soft.append(f"c.person_gender = '{r['gender']}'")

    lines = [f"{cond} -- hard" for cond in hard] + [f"{cond} -- soft" for cond in soft]
    where = "\n  AND ".join(lines)
    return f"SELECT c.subject_id FROM customers c JOIN customer_features f USING (subject_id)\nWHERE {where}"


def _build_lookalike_csv(result: Dict[str, Any], include_seeds: bool = True) -> bytes:
    """Build CSV of lookalike audience (seeds first if included, then lookalikes sorted by best match)."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["subject_id", "audience_role", "similarity_score"])
    if include_seeds:
        for sid in result.get("seed_subject_ids") or []:
            writer.writerow([sid, "seed", "1.0000"])
    look_ids = result.get("lookalike_subject_ids") or []
    look_scores = result.get("lookalike_scores") or []
    for idx, sid in enumerate(look_ids):
        score = f"{float(look_scores[idx]):.4f}" if idx < len(look_scores) else ""
        writer.writerow([sid, "lookalike", score])
    return buf.getvalue().encode("utf-8")


def run_lookalike(query: str, threshold: float, segment_id: Optional[str], model_version: str) -> None:
    base_body = {"query": query, "similarity_threshold": threshold, "segment_id": segment_id}
    try:
        with st.spinner("Searching…"):
            # Request IDs + similarity scores only on the main search, not on the 6 threshold-curve calls.
            result = call_api("POST", "/lookalike/segments", json={**base_body, "include_subject_ids": True})
            curve = [
                {"Match level": t, **{k: call_api("POST", "/lookalike/segments",
                                                   json={**base_body, "similarity_threshold": t})[k]
                                      for k in ("lookalike_count", "seed_plus_lookalike_count")}}
                for t in THRESHOLD_LEVELS
            ] if result["seed_count"] else []
    except ApiError as exc:
        st.session_state.pop("lookalike", None)
        st.error(str(exc))
        return
    st.session_state["lookalike"] = {
        "result": result,
        "curve": curve,
        "query": query,
        "threshold": threshold,
        "segment_id": segment_id,
        "model_version": model_version,
    }


def show_lookalike_result(saved: Dict[str, Any]) -> None:
    result = saved["result"]
    st.divider()
    kpi_grid([
        ("Best customers found", f"{result['seed_count']:,}", "match every rule", None),
        ("Lookalikes found", f"{result['lookalike_count']:,}", f"at match level {saved['threshold']:.2f}", None),
        ("Total audience", f"{result['seed_plus_lookalike_count']:,}", "best customers + lookalikes", None),
        ("Time taken", f"{result['elapsed_ms'] / 1000:.2f} s", None, None),
    ])
    if result.get("message"):
        st.info(result["message"])
    if not result["seed_count"]:
        return

    if result.get("seed_subject_ids") is not None or result.get("lookalike_subject_ids") is not None:
        with st.container(border=True):
            st.markdown("**Export audience for marketing (CSV)**")
            include_seeds = st.checkbox(
                "Include best customers (seed) alongside lookalikes",
                value=True,
                key="lookalike_export_include_seeds",
                help="Seeds appear first (score 1.0000), followed by lookalikes sorted from closest match down.",
            )
            scope = _safe_slug(saved.get("segment_id") or "all_customers")
            mv = _safe_slug(saved.get("model_version") or "latest")
            filename = f"lookalike_{scope}_{mv}_{date.today().isoformat()}.csv"
            export_count = (
                result["seed_plus_lookalike_count"] if include_seeds else result["lookalike_count"]
            )
            st.download_button(
                f"Download audience ({export_count:,} customers, CSV)",
                data=lambda res=result, inc=include_seeds: _build_lookalike_csv(res, include_seeds=inc),
                file_name=filename,
                mime="text/csv",
                icon=":material/download:",
                type="primary",
                disabled=export_count == 0,
                on_click="ignore",
            )
            st.caption(
                "Sorted by best match first so you can take the top N. Contains customer IDs, role, and similarity score only — no personal details."
            )

    left, right = st.columns([2, 3])
    with left.container(border=True):
        st.markdown("**Audience make-up**")
        parts = pd.DataFrame({"Group": ["Best customers", "Lookalikes"],
                              "Customers": [result["seed_count"], result["lookalike_count"]]})
        st.altair_chart(donut(parts, "Group", "Customers",
                              alt.Scale(domain=["Best customers", "Lookalikes"], range=["#2DD4BF", "#818CF8"])),
                        width="stretch")
    with right.container(border=True):
        st.markdown("**How the audience grows as you loosen the match**")
        curve = pd.DataFrame(saved["curve"])
        line = alt.Chart(curve).mark_area(
            line={"color": "#818CF8"}, color="#818CF8", opacity=0.25, point={"color": "#818CF8"}
        ).encode(
            x=alt.X("Match level:Q", scale=alt.Scale(domain=[0.5, 0.95]), axis=alt.Axis(format=".2f")),
            y=alt.Y("seed_plus_lookalike_count:Q", title="Total audience", axis=alt.Axis(format=",")),
            tooltip=[alt.Tooltip("Match level:Q", format=".2f"),
                     alt.Tooltip("seed_plus_lookalike_count:Q", title="Total audience", format=","),
                     alt.Tooltip("lookalike_count:Q", title="Lookalikes", format=",")],
        )
        rule = alt.Chart(pd.DataFrame({"x": [saved["threshold"]]})).mark_rule(
            color="#2DD4BF", strokeDash=[4, 4]).encode(x="x:Q")
        st.altair_chart((line + rule).properties(height=260), width="stretch")
        st.caption("Dashed line = the match level you chose.")
    with st.expander("Rules sent to the service"):
        st.code(saved["query"], language="sql")


def page_lookalike() -> None:
    st.title("Find lookalike customers")
    st.write("Describe your best customers. We find them, then find other customers who behave like them, "
             "while only including people you're allowed to contact.")

    segment_options: Dict[str, Optional[str]] = {"All customers": None}
    model_version = "latest"
    try:
        latest = call_api("GET", "/segments/latest")
        model_version = latest.get("model_version") or "latest"
        for s in latest["segments"]:
            segment_options[s["segment_name"]] = s["segment_id"]
    except ApiError:
        pass
    s1, s2 = st.columns([1, 2])
    segment_label = s1.selectbox("Search within", list(segment_options))
    threshold = s2.slider("How closely must lookalikes match your best customers?", 0.50, 0.95, 0.75, step=0.05,
                          help="Higher means fewer lookalikes, but closer matches.")
    segment_id = segment_options[segment_label]

    tab_build, tab_sql = st.tabs(["Build with controls", "Write your own rules (SQL)"])
    with tab_build:
        left, right = st.columns(2)
        with left.container(border=True):
            st.subheader("1. Who can we contact?")
            st.caption("Everyone in the audience must meet all of these.")
            consents = [
                flag
                for flag, label, default in [
                    ("consent_marketing", "Agreed to marketing", True),
                    ("consent_email", "Agreed to email", False),
                    ("consent_sms", "Agreed to text messages", False),
                ]
                if st.checkbox(label, value=default)
            ]
            statuses = st.multiselect("Account status", STATUSES, default=["Active"])
        with right.container(border=True):
            st.subheader("2. What do your best customers look like?")
            st.caption("Leave a control at its first/last position to ignore it.")
            min_spend = st.slider("Spent at least ($)", 0, 20_000, 5_000, step=500)
            max_days = st.slider("Bought something in the last … days", 7, 365, 60, help="365 = ignore")
            min_engagement = st.slider("Engagement score at least", 0, 100, 0, help="0 = ignore")
            gender = st.selectbox("Gender", GENDERS)

        form = dict(consents=consents, statuses=statuses, min_spend=min_spend, max_days=max_days,
                    min_engagement=min_engagement, gender=gender)
        builder_query = build_rule_query(form) if statuses else None
        if st.button("Find lookalikes", type="primary", key="run_builder"):
            if not statuses:
                st.warning("Pick at least one account status.")
            elif min_spend == 0 and max_days >= 365 and min_engagement == 0 and gender == "Any":
                st.warning("Describe at least one thing about your best customers in step 2.")
            else:
                run_lookalike(builder_query, threshold, segment_id, model_version)

    with tab_sql:
        st.session_state.setdefault("sql_text", EXAMPLE_QUERY)
        if st.button("Start from the rules built in the other tab", disabled=builder_query is None):
            st.session_state["sql_text"] = builder_query
        query = st.text_area("Rule query", key="sql_text", height=200)
        with st.expander("How to write rules"):
            st.markdown(RULE_GUIDE)
        if st.button("Run my rules", type="primary", key="run_sql"):
            run_lookalike(query, threshold, segment_id, model_version)

    if st.session_state.get("lookalike"):
        show_lookalike_result(st.session_state["lookalike"])


# --- Score ---------------------------------------------------------------------------------------------


def page_score(routes: Set[str]) -> None:
    st.title("Score new customers")
    st.write("Put customers who joined since the model was trained into the existing segments, without retraining.")

    with st.container(border=True):
        st.subheader("Assign new customers to segments")
        st.caption("Only customers without a segment from the chosen model are scored.")
        models = [
            m for m in call_api("GET", "/models")
            if m["can_score"] and m.get("status", "live") != "candidate"
        ]
        models.sort(key=lambda m: 0 if m.get("status", "live") == "live" else 1)
        if not models:
            st.warning("There is no saved live model to score with yet. Train one first with `python -m src.train`.")
            return
        labels = {
            f"{m['model_version_id']} ({m.get('status', 'live')})  ·  trained {when(m['training_timestamp'])}": m["model_version_id"]
            for m in models
        }
        version = labels[st.selectbox("Model version", list(labels), help="Live model first")]
        if st.button("Score new customers", type="primary"):
            with st.spinner("Scoring…"):
                st.session_state["score"] = call_api("POST", "/segments/score", json={"model_version": version})

    if "/customers/generate" in routes:
        with st.expander("Demo tools: add made-up customers to try this out"):
            st.caption("Creates realistic made-up customers in the database with no segment yet, "
                       "so the Score button has something to do.")
            n = st.number_input("How many new customers?", min_value=1, max_value=10_000, value=500, step=100)
            if st.button("Generate customers"):
                with st.spinner("Creating customers…"):
                    out = call_api("POST", "/customers/generate", json={"count": int(n)})
                st.success(f"Added {out['customers_added']:,} new customers "
                           f"({out['first_subject_id']} to {out['last_subject_id']}). "
                           f"You now have {out['total_customers']:,} customers.")

    result = st.session_state.get("score")
    if not result:
        return
    if result["customers_scored"] == 0:
        st.info("Everyone already has a segment from this model, so there was nothing to do.")
        return
    counts = pd.DataFrame(
        sorted(result["segment_counts"].items(), key=lambda kv: -kv[1]), columns=["Segment", "New customers"]
    )
    kpi_grid([
        ("Customers scored", f"{result['customers_scored']:,}", f"batch {result['batch_id']}", None),
        ("Largest group", counts["Segment"].iloc[0], f"{counts['New customers'].iloc[0]:,} customers", None),
    ])
    scale = segment_scale(list(counts["Segment"]))
    try:
        scale = segment_scale([s["segment_name"] for s in call_api("GET", "/segments/latest")["segments"]])
    except ApiError:
        pass
    a, b = st.columns([2, 3])
    with a.container(border=True):
        st.altair_chart(donut(counts, "Segment", "New customers", scale), width="stretch")
    with b.container(border=True):
        st.dataframe(counts, hide_index=True, width="stretch")
        st.caption("The Overview and Customer insights pages now include these customers.")


# --- Model management ----------------------------------------------------------------------------------


def _fmt_metric(val: Optional[float], kind: str) -> str:
    if val is None:
        return "—"
    if kind == "int":
        return f"{int(val):,}"
    if kind == "pct":
        return f"{val * 100:.1f}%"
    if kind == "f2":
        return f"{val:.2f}"
    return f"{val:.3f}"


def _fmt_delta(live_val: Optional[float], cand_val: Optional[float], kind: str) -> str:
    if live_val is None or cand_val is None:
        return "—"
    diff = cand_val - live_val
    if kind == "int":
        return f"{int(diff):+,}"
    if kind == "pct":
        return f"{diff * 100:+.1f} pp"
    if kind == "f2":
        return f"{diff:+.2f}"
    return f"{diff:+.3f}"


@st.fragment(run_every="2s")
def _poll_training_job() -> None:
    job_id = st.session_state.get("active_train_job_id")
    if not job_id:
        return
    try:
        job = call_api("GET", f"/models/train/{job_id}")
    except ApiError as exc:
        st.warning(f"Could not check training job `{job_id}`: {exc}")
        st.session_state.pop("active_train_job_id", None)
        return

    if job["status"] == "running":
        st.info(
            f"Training candidate model in the background (job `{job_id}`, started **{when(job['started_at'])}**). "
            "The live model is untouched while this runs.",
            title="Training in progress",
            icon=":material/progress_activity:",
        )
    else:
        st.session_state["last_train_job"] = job
        if job["status"] == "done" and job.get("model_version"):
            st.session_state["selected_candidate"] = job["model_version"]
        st.session_state.pop("active_train_job_id", None)
        st.rerun()


def page_models(routes: Set[str]) -> None:
    st.title("Model management")
    st.write(
        "Train a new candidate model in the background, compare its quality against the live model, "
        "and promote it only after review. Candidates never replace the live model automatically."
    )

    with st.container(border=True):
        st.subheader("Train a candidate model")
        st.caption("Uses the latest customer data in the database. Existing live segments stay unchanged.")
        active_job = st.session_state.get("active_train_job_id")
        if st.button(
            "Train candidate model",
            type="primary",
            icon=":material/model_training:",
            disabled=bool(active_job),
        ):
            try:
                started = call_api("POST", "/models/train")
                st.session_state["active_train_job_id"] = started["job_id"]
                st.session_state.pop("last_train_job", None)
                st.rerun()
            except ApiError as exc:
                st.warning(str(exc), title="Could not start training", icon=":material/warning:")

        if st.session_state.get("active_train_job_id"):
            _poll_training_job()
        else:
            last_job = st.session_state.get("last_train_job")
            if last_job:
                if last_job["status"] == "done":
                    st.success(
                        f"Candidate **{last_job['model_version']}** finished training at "
                        f"**{when(last_job.get('finished_at'))}**. Review the comparison below before promoting.",
                        title="Candidate ready for review",
                        icon=":material/check_circle:",
                    )
                elif last_job["status"] == "failed":
                    st.error(
                        f"Training job `{last_job['job_id']}` failed: {last_job.get('error') or 'unknown error'}",
                        title="Training failed",
                        icon=":material/error:",
                    )

    last_promo = st.session_state.get("last_promotion")
    if last_promo:
        prev = f" (retired **{last_promo['previous_live_version']}**)" if last_promo.get("previous_live_version") else ""
        st.success(
            f"**{last_promo['model_version']}** is now live{prev}. Assigned **{last_promo['customers_assigned']:,}** "
            f"customers in batch `{last_promo['batch_id']}`.",
            title="Model promoted to live",
            icon=":material/check_circle:",
        )

    all_models = call_api("GET", "/models", params={"limit": 100})
    candidates = [m for m in all_models if m.get("status") == "candidate"]

    with st.container(border=True):
        st.subheader("Compare live vs. candidate")
        if not candidates:
            st.info(
                "No candidate models waiting for review. Click **Train candidate model** above to create one.",
                icon=":material/info:",
            )
        else:
            cand_ids = [m["model_version_id"] for m in candidates]
            preferred = st.session_state.get("selected_candidate")
            default_idx = cand_ids.index(preferred) if preferred in cand_ids else 0
            cand_version = st.selectbox(
                "Candidate model to review",
                cand_ids,
                index=default_idx,
                key="compare_candidate_picker",
            )
            comp = call_api("GET", "/models/compare", params={"candidate": cand_version})
            live = comp.get("live")
            cand = comp["candidate"]

            metric_rows = [
                ("Model version", live["model_version"] if live else "—", cand["model_version"], "—"),
                ("Segments (k)", _fmt_metric(live["k"] if live else None, "int"), _fmt_metric(cand["k"], "int"),
                 _fmt_delta(live["k"] if live else None, cand["k"], "int")),
                ("Customers trained on", _fmt_metric(live["training_sample_size"] if live else None, "int"),
                 _fmt_metric(cand["training_sample_size"], "int"),
                 _fmt_delta(live["training_sample_size"] if live else None, cand["training_sample_size"], "int")),
                ("Silhouette", _fmt_metric(live["silhouette"] if live else None, "f3"),
                 _fmt_metric(cand["silhouette"], "f3"),
                 _fmt_delta(live["silhouette"] if live else None, cand["silhouette"], "f3")),
                ("Davies–Bouldin", _fmt_metric(live["davies_bouldin"] if live else None, "f3"),
                 _fmt_metric(cand["davies_bouldin"], "f3"),
                 _fmt_delta(live["davies_bouldin"] if live else None, cand["davies_bouldin"], "f3")),
                ("Average confidence", _fmt_metric(live["mean_confidence"] if live else None, "f2"),
                 _fmt_metric(cand["mean_confidence"], "f2"),
                 _fmt_delta(live["mean_confidence"] if live else None, cand["mean_confidence"], "f2")),
                ("Low-confidence share",
                 _fmt_metric(live["low_confidence_share"] if live else None, "pct"),
                 _fmt_metric(cand["low_confidence_share"], "pct"),
                 _fmt_delta(live["low_confidence_share"] if live else None, cand["low_confidence_share"], "pct")),
            ]
            st.dataframe(
                pd.DataFrame(metric_rows, columns=["Metric", "Live", "Candidate", "Difference"]),
                hide_index=True,
                width="stretch",
            )

            live_sizes = (live or {}).get("segment_sizes") or {}
            cand_sizes = cand.get("segment_sizes") or {}
            all_segs = sorted(set(live_sizes) | set(cand_sizes))
            if all_segs:
                st.markdown("**Segment sizes**")
                size_rows = [
                    {
                        "Segment": s,
                        "Live": live_sizes.get(s, 0),
                        "Candidate": cand_sizes.get(s, 0),
                        "Difference": cand_sizes.get(s, 0) - live_sizes.get(s, 0),
                    }
                    for s in all_segs
                ]
                st.dataframe(pd.DataFrame(size_rows), hide_index=True, width="stretch")

            notes = comp.get("metric_notes") or []
            body_text = "\n".join(f"- {line}" for line in notes) if notes else comp["summary"]
            st.info(body_text, title="How the metrics differ", icon=":material/analytics:")
            st.caption(
                "Silhouette, Davies–Bouldin, and confidence measure cluster separation and certainty, "
                "not business accuracy — review segment sizes and names before deciding to promote."
            )

            if "/models/promote/{model_version}" in routes:
                confirmed = st.checkbox(
                    "I understand this changes segments for all customers",
                    key=f"confirm_promote_{cand_version}",
                )
                if st.button(
                    "Promote to live",
                    type="primary",
                    icon=":material/publish:",
                    disabled=not confirmed,
                ):
                    try:
                        with st.spinner("Promoting candidate and assigning segments for all customers…"):
                            promo = call_api("POST", f"/models/promote/{cand_version}")
                        st.session_state["last_promotion"] = promo
                        st.session_state.pop("score", None)
                        st.session_state.pop("lookalike", None)
                        st.session_state.pop("selected_candidate", None)
                        st.rerun()
                    except ApiError as exc:
                        st.error(str(exc), title="Promotion failed", icon=":material/error:")

    with st.container(border=True):
        st.subheader("Model history")
        if not all_models:
            st.write("No models recorded yet.")
        else:
            hist = pd.DataFrame([
                {
                    "Model version": m["model_version_id"],
                    "Status": m.get("status", "live"),
                    "Segments (k)": m.get("cluster_size"),
                    "Customers": m.get("training_sample_size"),
                    "Trained at": when(m.get("training_timestamp")),
                    "Scoring": "Ready" if m.get("can_score") else ("Promote first" if m.get("status") == "candidate" else "No saved file"),
                }
                for m in all_models
            ])
            st.dataframe(hist, hide_index=True, width="stretch")


# --- Layout --------------------------------------------------------------------------------------------


def main() -> None:
    st.set_page_config(page_title="Audience Segmentation", page_icon="◎", layout="wide")
    st.markdown(STYLES, unsafe_allow_html=True)
    routes = available_routes() or set()

    def guarded(render: Callable[..., None], *args: Any) -> Callable[[], None]:
        def run() -> None:
            try:
                render(*args)
            except ApiError as exc:
                st.error(str(exc))
        return run

    # Streamlit's own multipage navigation: each page has a real URL (/customer-insights) and the
    # sidebar links keep their state across reruns.
    pages = [st.Page(guarded(page_overview, routes), title=PAGE_OVERVIEW, url_path="overview",
                     icon=":material/donut_large:", default=True)]
    if "/segments/latest/profile" in routes:
        pages.append(st.Page(guarded(page_insights, routes), title=PAGE_INSIGHTS, url_path="customer-insights",
                             icon=":material/insights:"))
    pages.append(st.Page(guarded(page_lookalike), title=PAGE_LOOKALIKE, url_path="find-lookalike-customers",
                         icon=":material/group_add:"))
    if "/segments/score" in routes:
        pages.append(st.Page(guarded(page_score, routes), title=PAGE_SCORE, url_path="score-new-customers",
                             icon=":material/how_to_reg:"))
    if "/models/train" in routes:
        pages.append(st.Page(guarded(page_models, routes), title=PAGE_MODELS, url_path="model-management",
                             icon=":material/model_training:"))
    current = st.navigation(pages, position="sidebar")

    st.sidebar.divider()
    if routes:
        st.sidebar.success("Service connected")
    else:
        st.sidebar.error("Service offline")
    st.sidebar.caption(f"API: {API_URL}  \nAPI docs: {API_URL}/docs")

    current.run()


main()
