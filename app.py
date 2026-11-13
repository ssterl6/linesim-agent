"""linesim dashboard.

Run from the project folder:

    streamlit run app.py

This file is only the user interface. It loads a LineSpec (from an example,
the JSON editor, or the agent chat), calls the library (replicate ->
summarize -> run_gate -> compare_results) and draws the results. No
simulation logic lives here, so every number on screen comes from the same
code the tests check.

How Streamlit works (the one idea you need): the whole script runs top to
bottom every time the user touches a widget. Anything that must survive
between those reruns (the current spec, finished simulation runs) is kept in
`st.session_state`, a dictionary that lives as long as the browser tab.
"""

import html
import json
import math
from dataclasses import replace
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
from pydantic import ValidationError

from linesim.agent import LineAgent, has_api_key, model_name
from linesim.benchmark import CONTESTANTS, FIELDS, NUMBERS, TIERS, misses, saved_reports, totals
from linesim.experiment import (
    HIGHER_IS_BETTER, Estimate, compare_results, metric_unit, replicate, summarize, welch_warmup,
)
from linesim.improve import candidates, suggest
from linesim.shifts import ShiftPlan, shift_output
from linesim.spec import LineSpec
from linesim.validate import run_gate

EXAMPLES = Path(__file__).parent / "examples"
DEFAULT_EXAMPLE = EXAMPLES / "three_station_line.json"

# --------------------------------------------------------------------------
# Look and feel
# --------------------------------------------------------------------------
# The three machine states use the first three colors of a colorblind-safe
# palette, always in this order, so "blue = busy" holds on every chart.
BUSY, BLOCKED, STARVED = "#2a78d6", "#eb6834", "#1baf7a"
STATE_COLORS = {"Busy": BUSY, "Blocked": BLOCKED, "Starved": STARVED}
CONTESTANT_COLORS = {"Agent": BUSY, "LLM alone": BLOCKED}  # the same first two palette colors, in order
SURFACE, INK, INK_2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
FONT = "system-ui, -apple-system, sans-serif"

METRIC_LABELS = {"throughput": "Throughput", "avg_wip": "Average WIP", "avg_flow_time": "Flow time"}
STATUS_BADGES = {  # validation status -> (badge color, icon, word)
    "pass": ("green", ":material/check_circle:", "Pass"),
    "warn": ("orange", ":material/warning:", "Warning"),
    "fail": ("red", ":material/cancel:", "Fail"),
}
STEP_ICONS = {
    "set_line_spec": ":material/edit_note:",
    "run_simulation": ":material/play_circle:",
    "compare_scenario": ":material/compare_arrows:",
    "suggest_improvements": ":material/trending_up:",
    "simulate_shifts": ":material/schedule:",
}
SUGGESTIONS = {  # one-click prompts for the empty chat (handy for the demo)
    "Model my line": (
        "I run a 3-step line. Cutting takes about 1 minute per part on one machine, quite random. "
        "Then two welders, about 2.2 minutes each and fairly variable, with room for 5 parts in front of them. "
        "Then one packer: usually 0.9 minutes, never less than 0.6 or more than 1.5, with room for 3 parts. "
        "Material is always available. What's my maximum output and where is the bottleneck?"
    ),
    "Can it keep up?": "Parts now arrive at random, about one per minute, into this line. Can it keep up?",
    "Third welder or bigger buffer?": (
        "Should I buy a third welder, or make the buffer in front of packing bigger? Compare both."
    ),
    "What should I change?": "What single change would raise my output the most?",
    "Parts per week?": (
        "We work one 8-hour shift with 30 minutes of breaks, 5 days a week. "
        "How many parts can we count on per shift and per week?"
    ),
}
WELCOME = (
    "Hi! Describe your production line: the steps in order, how long each takes, how many machines, "
    "and how much room there is between steps. I'll build a model, check it against queueing theory, "
    "and tell you where the bottleneck is. Then ask me what-if questions."
)

CSS = """
<style>
.flow {display:flex; align-items:center; overflow-x:auto; padding:6px 2px 18px;}
.flow-end {flex:0 0 auto; max-width:96px; color:#52514e; font-size:13px; text-align:center; line-height:1.3;}
.flow-end small {display:block; color:#898781; font-size:12px;}
.link {flex:0 0 auto; width:72px; display:flex; flex-direction:column; align-items:center; text-align:center; color:#898781; font-size:12px; line-height:1.25;}
.link .arrow {font-size:20px; color:#c3c2b7; line-height:1.1;}
.station {flex:1 1 0; min-width:140px; background:#fff; border:1px solid rgba(11,11,11,.10); border-radius:12px; padding:12px 14px;}
.station.bottleneck {border:2px solid #2a78d6; box-shadow:0 0 0 4px rgba(42,120,214,.10);}
.station .name {font-weight:600; font-size:16px; color:#0b0b0b;}
.station .meta {color:#52514e; font-size:13px; margin-top:2px;}
.station .rate {color:#898781; font-size:12px; margin-top:8px;}
.tag {display:inline-block; margin-left:8px; padding:1px 8px; border-radius:999px; background:#2a78d6; color:#fff; font-size:11px; font-weight:600; vertical-align:2px;}
.tile {background:#fff; border:1px solid rgba(11,11,11,.10); border-radius:12px; padding:14px 16px;}
.tile .label {color:#52514e; font-size:13px;}
.tile .value {color:#0b0b0b; font-size:28px; font-weight:600; line-height:1.25; margin-top:4px;}
.tile .pm {color:#898781; font-size:15px; font-weight:400;}
.tile .sub {color:#898781; font-size:12px; margin-top:2px;}
</style>
"""


# --------------------------------------------------------------------------
# Small HTML pieces (built as one line each: Markdown treats indented HTML as code)
# --------------------------------------------------------------------------
def describe(dist) -> str:
    """Short human description of a cycle-time distribution."""
    if dist.kind == "constant":
        return f"constant {dist.value:g}"
    if dist.kind == "exponential":
        return f"exponential, mean {dist.mean:g}"
    if dist.kind == "uniform":
        return f"uniform {dist.low:g} to {dist.high:g}"
    if dist.kind == "triangular":
        return f"triangular {dist.low:g} / {dist.mode:g} / {dist.high:g}"
    if dist.kind == "lognormal":
        return f"lognormal, mean {dist.mean:g}, CV {dist.cv:g}"
    return dist.kind


def flow_diagram(spec: LineSpec) -> str:
    """The line drawn left to right: source -> stations with buffers -> finished."""
    if spec.interarrival is None:
        parts = ['<div class="flow-end">Raw material<small>always available</small></div>']
        first_link = ""
    else:
        every = f"every {spec.interarrival.mean:g} {spec.time_unit}"
        parts = [f'<div class="flow-end">Arrivals<small>{every} on average</small></div>']
        first_link = "unlimited queue"

    for i, station in enumerate(spec.stations):
        if i == 0:
            label = first_link
        else:
            label = "unlimited buffer" if station.buffer_capacity is None else f"buffer {station.buffer_capacity}"
        parts.append(f'<div class="link"><div>{label}</div><div class="arrow">&rarr;</div></div>')

        is_bottleneck = station.name == spec.bottleneck.name
        tag = '<span class="tag">Bottleneck</span>' if is_bottleneck else ""
        machines = f"{station.machines} machine{'s' if station.machines > 1 else ''}"
        parts.append(
            f'<div class="station{" bottleneck" if is_bottleneck else ""}">'
            f'<div class="name">{html.escape(station.name)}{tag}</div>'
            f'<div class="meta">{machines}</div><div class="meta">{describe(station.cycle_time)}</div>'
            f'<div class="rate">capacity {station.max_rate:.3f} {spec.rate_unit}</div>'
            "</div>"
        )
    parts.append('<div class="link"><div></div><div class="arrow">&rarr;</div></div>')
    parts.append('<div class="flow-end">Finished</div>')
    return '<div class="flow">' + "".join(parts) + "</div>"


def tile(label: str, value: str, half_width: str = "", sub: str = "") -> str:
    """A stat tile: label, big value (with optional ± half-width), small note."""
    pm = f' <span class="pm">± {half_width}</span>' if half_width else ""
    return (
        f'<div class="tile"><div class="label">{label}</div>'
        f'<div class="value">{value}{pm}</div><div class="sub">{sub}</div></div>'
    )


def show_tiles(tiles) -> None:
    for column, content in zip(st.columns(len(tiles)), tiles):
        column.markdown(content, unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Charts (Altair). `styled` applies the shared look to any chart.
# --------------------------------------------------------------------------
def styled(chart: alt.Chart) -> alt.Chart:
    return (
        chart.configure(font=FONT, background=SURFACE)
        .configure_view(strokeWidth=0)
        .configure_axis(
            gridColor=GRID, domainColor=AXIS, tickColor=AXIS, labelColor=INK_2,
            titleColor=INK_2, titleFontWeight="normal", labelFontSize=12, titleFontSize=12,
        )
        .configure_legend(labelColor=INK_2, labelFontSize=12, symbolType="square", orient="top")
    )


def states_chart(summary) -> alt.Chart:
    """One 100% bar per station: share of machine time busy, blocked, starved."""
    rows = []
    for s in summary.stations:
        for rank, (state, est) in enumerate([("Busy", s.utilization), ("Blocked", s.blocked), ("Starved", s.starved)]):
            rows.append(
                {"station": s.name, "state": state, "rank": rank, "share": est.mean,
                 "interval": f"{est.mean:.1%} ± {est.half_width:.1%}"}
            )
    df = pd.DataFrame(rows)
    y = alt.Y(
        "station:N", sort=[s.name for s in summary.stations], title=None,
        axis=alt.Axis(domain=False, ticks=False, labelPadding=10, labelFontSize=13, labelColor=INK),
    )
    bars = alt.Chart(df).mark_bar(size=22, stroke=SURFACE, strokeWidth=2).encode(
        x=alt.X("share:Q", stack="zero", title=None, scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format="%", values=[0, 0.25, 0.5, 0.75, 1])),
        y=y,
        color=alt.Color("state:N", title=None,
                        scale=alt.Scale(domain=list(STATE_COLORS), range=list(STATE_COLORS.values()))),
        order=alt.Order("rank:Q"),
        tooltip=[alt.Tooltip("station:N", title="Station"), alt.Tooltip("state:N", title="State"),
                 alt.Tooltip("interval:N", title="Share of time (95% CI)")],
    )
    # Label only the busy share (the number the story is about), and only where it fits.
    busy = df[(df.state == "Busy") & (df.share >= 0.12)]
    labels = alt.Chart(busy).mark_text(align="left", dx=8, color="#ffffff", fontWeight=600, fontSize=12).encode(
        x=alt.datum(0), y=y, text=alt.Text("share:Q", format=".1%"),
    )
    return (bars + labels).properties(height=alt.Step(46))


def replications_chart(results, tp: Estimate, unit: str) -> alt.Chart:
    """Throughput of each replication, with the mean and its confidence band."""
    df = pd.DataFrame({"replication": range(1, len(results) + 1), "throughput": [r.throughput for r in results]})
    ci = pd.DataFrame({"low": [tp.low], "high": [tp.high], "mean": [tp.mean]})
    title = f"throughput ({unit})"
    band = alt.Chart(ci).mark_rect(color=BUSY, opacity=0.10).encode(y=alt.Y("low:Q", title=title), y2="high:Q")
    mean = alt.Chart(ci).mark_rule(color=BUSY, strokeWidth=2).encode(y=alt.Y("mean:Q", title=title))
    dots = alt.Chart(df).mark_circle(size=110, color=BUSY, opacity=1, stroke=SURFACE, strokeWidth=2).encode(
        x=alt.X("replication:O", title="Replication", axis=alt.Axis(labelAngle=0, domain=False, ticks=False)),
        y=alt.Y("throughput:Q", title=title, scale=alt.Scale(zero=False)),
        tooltip=[alt.Tooltip("replication:O", title="Replication"),
                 alt.Tooltip("throughput:Q", title="Throughput", format=".4f")],
    )
    return (band + mean + dots).properties(height=240)


def welch_chart(curve, warmup: float, unit: str) -> alt.Chart:
    """Welch's method: WIP over time averaged across the replications, and where it settles."""
    height = 280
    n = len(curve.smoothed)
    wide = pd.DataFrame({"time": curve.times[:n], "window": curve.average[:n], "smoothed": curve.smoothed})
    lines = wide.melt("time", var_name="series", value_name="wip")
    lines["series"] = lines["series"].map({"window": "Each window", "smoothed": "Moving average"})
    colors = {"Each window": AXIS, "Moving average": BUSY}
    x = alt.X("time:Q", title=f"time ({unit})", scale=alt.Scale(domain=[0, curve.times[-1]], nice=False))
    y = alt.Y("wip:Q", title="parts in the system (WIP)")

    # Behind the data: the warm-up the user chose (not measured) and the band that counts as settled.
    # A line that never settles has no long-run level, so then the band and the level are left out.
    chosen = pd.DataFrame({"start": [0.0], "end": [warmup], "label": [f"warm-up {warmup:,.0f} (not measured)"]})
    layers = [
        alt.Chart(chosen).mark_rect(color=INK, opacity=0.05).encode(x="start:Q", x2="end:Q"),
        alt.Chart(chosen).mark_text(align="left", baseline="top", dx=6, dy=6, color=INK_2, fontSize=12).encode(
            x="start:Q", y=alt.value(0), text="label:N"),
    ]
    if curve.settled:
        band = pd.DataFrame({"low": [curve.level - curve.band], "high": [curve.level + curve.band]})
        layers.append(alt.Chart(band).mark_rect(color=BUSY, opacity=0.10).encode(y="low:Q", y2="high:Q"))
    layers.append(
        alt.Chart(lines).mark_line(strokeWidth=2, strokeCap="round", strokeJoin="round").encode(
            x=x, y=y,
            color=alt.Color("series:N", title=None, scale=alt.Scale(domain=list(colors), range=list(colors.values()))),
        )
    )
    if curve.settled:
        level = pd.DataFrame({"y": [curve.level], "x": [curve.times[-1]], "label": [f"long-run WIP {curve.level:,.2f}"]})
        layers.append(alt.Chart(level).mark_rule(color=INK_2, strokeWidth=1).encode(y="y:Q"))
        layers.append(alt.Chart(level).mark_text(align="right", baseline="bottom", dy=-4, color=INK_2, fontSize=12)
                      .encode(x="x:Q", y="y:Q", text="label:N"))
        # Labelled at the bottom: WIP curves sit near the top (the axis starts at 0), so the bottom is free.
        settled = pd.DataFrame({"x": [curve.warmup], "label": [f"settled by {curve.warmup:,.0f}"]})
        layers.append(alt.Chart(settled).mark_rule(color=INK, strokeWidth=2).encode(x="x:Q"))
        layers.append(alt.Chart(settled).mark_text(align="left", baseline="bottom", dx=5, dy=-6, color=INK, fontSize=12)
                      .encode(x="x:Q", y=alt.value(height), text="label:N"))

    # Hover: a hairline snaps to the nearest window and the tooltip shows both curves there.
    hover = alt.selection_point(fields=["time"], nearest=True, on="pointerover", clear="pointerout", empty=False)
    layers.append(
        alt.Chart(wide).mark_rule(color=AXIS, strokeWidth=1).encode(
            x="time:Q",
            opacity=alt.condition(hover, alt.value(1), alt.value(0)),
            tooltip=[alt.Tooltip("time:Q", title=f"Time ({unit})", format=",.0f"),
                     alt.Tooltip("window:Q", title="WIP in this window", format=".2f"),
                     alt.Tooltip("smoothed:Q", title="Moving average", format=".2f")],
        ).add_params(hover)
    )
    return alt.layer(*layers).properties(height=height)


def improvement_rows(found, unit: str) -> pd.DataFrame:
    """One row per ranked change, best first: the numbers behind the chart and the table."""
    rows = []
    for rank, t in enumerate(found.ranked, start=1):
        c = t.comparison
        base = c.baseline.mean
        sign = "+" if c.difference.mean > 0 else ""
        rows.append(
            {
                "Rank": rank,
                "Change": t.candidate.description,
                "Kind": "Machine" if t.candidate.kind == "machine" else "Buffer",
                "New value (95% CI)": f"{c.scenario} {unit}",
                "Difference (95% CI)": f"{sign}{c.difference} {unit}",
                "Relative change": f"{c.relative_change:+.1%}",
                "Verdict": "Real" if c.significant else "Could be noise",
                "relative": c.relative_change,
                "low": c.difference.low / base,  # the interval for the difference, as a fraction of the current value
                "high": c.difference.high / base,
            }
        )
    return pd.DataFrame(rows)


def improvements_chart(df: pd.DataFrame, metric: str) -> alt.Chart:
    """Ranked changes: each dot is the relative change, the line through it its 95% interval.

    Filled dot = a real change (its interval excludes zero); hollow = could be noise.
    """
    low, high = min(0.0, df["low"].min()), max(0.0, df["high"].max())
    span = (high - low) or 0.01
    domain = [low - 0.04 * span, high + 0.22 * span]  # room on the right for the labels
    fmt = "+.0%" if span >= 0.05 else "+.1%"
    y = alt.Y(
        "Change:N", sort=list(df["Change"]), title=None,
        axis=alt.Axis(domain=False, ticks=False, labelPadding=10, labelFontSize=13, labelColor=INK, labelLimit=260),
    )
    title = f"change in {METRIC_LABELS[metric].lower()} vs the current line"
    title += "" if HIGHER_IS_BETTER[metric] else " (lower is better)"

    def x(field):  # every layer shares one x scale and axis
        return alt.X(f"{field}:Q", title=title, scale=alt.Scale(domain=domain), axis=alt.Axis(format=fmt, tickCount=6))

    zero = alt.Chart(pd.DataFrame({"zero": [0.0]})).mark_rule(color=AXIS, strokeWidth=1).encode(x=x("zero"))
    intervals = alt.Chart(df).mark_rule(color=BUSY, strokeWidth=2).encode(x=x("low"), x2="high:Q", y=y)
    dots = alt.Chart(df).mark_circle(size=130, stroke=BUSY, strokeWidth=2, opacity=1).encode(
        x=x("relative"), y=y,
        fill=alt.Fill(
            "Verdict:N", title=None,
            scale=alt.Scale(domain=["Real", "Could be noise"], range=[BUSY, SURFACE]),
            legend=alt.Legend(symbolType="circle", symbolStrokeColor=BUSY, symbolStrokeWidth=2),
        ),
        tooltip=[
            alt.Tooltip("Change:N"), alt.Tooltip("Kind:N"), alt.Tooltip("New value (95% CI):N"),
            alt.Tooltip("Difference (95% CI):N"), alt.Tooltip("Relative change:N"), alt.Tooltip("Verdict:N"),
        ],
    )
    labels = alt.Chart(df).mark_text(align="left", dx=10, color=INK_2, fontSize=12).encode(
        x=x("high"), y=y, text="Relative change:N",
    )
    return (zero + intervals + dots + labels).properties(height=alt.Step(40))


def shifts_chart(report) -> alt.Chart:
    """How many shifts made how many parts, with the average and the target (if any) marked."""
    target = report.plan.target
    df = pd.DataFrame({"parts": report.parts})
    df["shift"] = "Shift" if target is None else ["Reaches target" if p >= target else "Misses target" for p in report.parts]
    colors = {"Shift": BUSY} if target is None else {"Reaches target": BUSY, "Misses target": MUTED}
    step = max(1, math.ceil((max(report.parts) - min(report.parts)) / 30))
    bars = alt.Chart(df).mark_bar(stroke=SURFACE, strokeWidth=1, cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
        x=alt.X("parts:Q", bin=alt.Bin(step=step), title="parts made in one shift"),
        y=alt.Y("count():Q", title="shifts", axis=alt.Axis(tickMinStep=1)),
        color=alt.Color("shift:N", title=None, scale=alt.Scale(domain=list(colors), range=list(colors.values())),
                        legend=None if target is None else alt.Legend()),
        tooltip=[alt.Tooltip("parts:Q", bin=alt.Bin(step=step), title="Parts"),
                 alt.Tooltip("count():Q", title="Shifts")],
    )
    # (label, x, dash, row): each label gets its own row at the top, so close lines don't overlap
    marks = [(f"average {report.per_shift.mean:,.1f}", report.per_shift.mean, [], 0)]
    if target:
        marks.append((f"target {target:,}", target, [5, 4], 1))
    layers = [bars]
    for label, x, dash, row in marks:
        one = pd.DataFrame({"x": [x], "label": [label]})
        layers.append(alt.Chart(one).mark_rule(color=INK, strokeWidth=2, strokeDash=dash).encode(x="x:Q"))
        layers.append(
            alt.Chart(one).mark_text(align="left", baseline="top", dx=5, dy=2 + 16 * row, color=INK, fontSize=12).encode(
                x="x:Q", y=alt.value(0), text="label:N"
            )
        )
    return alt.layer(*layers).properties(height=260)


def station_table(spec: LineSpec, summary) -> pd.DataFrame:
    """Every number behind the charts, for reading exact values."""
    def pct(e: Estimate) -> str:
        return f"{e.mean:.1%} ± {e.half_width:.1%}"

    return pd.DataFrame(
        [
            {
                "Station": s.name,
                "Machines": s.machines,
                f"Capacity ({spec.rate_unit})": f"{station.max_rate:.3f}",
                "Busy": pct(s.utilization),
                "Blocked": pct(s.blocked),
                "Starved": pct(s.starved),
                "Avg queue (parts)": "none" if s.avg_buffer is None else str(s.avg_buffer),
            }
            for s, station in zip(summary.stations, spec.stations)
        ]
    )


# --------------------------------------------------------------------------
# State: the current spec and finished runs
# --------------------------------------------------------------------------
def example_files() -> list:
    others = sorted(str(p) for p in EXAMPLES.glob("*.json") if p != DEFAULT_EXAMPLE)
    return [str(DEFAULT_EXAMPLE)] + others


def example_name(path: str) -> str:
    try:
        return LineSpec.model_validate_json(Path(path).read_text()).name
    except ValidationError:
        return Path(path).stem


def load_example() -> None:
    """Callback: the user picked a line from the sidebar."""
    text = Path(st.session_state.example).read_text()
    st.session_state.spec_text = text  # the spec everything runs on
    st.session_state.editor = text  # what the JSON editor shows
    st.session_state.spec_errors = []


def apply_editor() -> None:
    """Callback: validate the edited JSON; only a valid spec replaces the current one."""
    text = st.session_state.editor
    try:
        LineSpec.model_validate_json(text)
    except ValidationError as err:
        st.session_state.spec_errors = [
            f"{'.'.join(str(p) for p in e['loc']) or 'spec'}: {e['msg']}" for e in err.errors()
        ]
        return
    st.session_state.spec_text = text
    st.session_state.spec_errors = []
    st.toast("Spec applied", icon=":material/check:")


def run_key(spec: LineSpec, settings: dict) -> tuple:
    return (spec.model_dump_json(), *settings.values())


def get_results(spec: LineSpec, settings: dict, label: str) -> list:
    """Replications of `spec`, simulated once and then reused from session_state."""
    runs = st.session_state.setdefault("runs", {})
    key = run_key(spec, settings)
    if key not in runs:
        bar = st.progress(0.0, text=label)
        runs[key] = replicate(
            spec, **settings,
            progress=lambda done, total: bar.progress(done / total, text=f"{label}: run {done} of {total}"),
        )
        bar.empty()
    return runs[key]


# --------------------------------------------------------------------------
# Tabs
# --------------------------------------------------------------------------
def no_latex(text: str) -> str:
    """Streamlit reads $...$ as math; escape dollar signs so prices show as text."""
    return text.replace("$", "\\$")


def step_caption(name: str, result: dict) -> str:
    """One line describing a tool call, shown above the agent's reply."""
    icon = STEP_ICONS.get(name, ":material/build:")
    if "error" in result:
        return f":material/error: {name}: {result['error']}"
    if name == "set_line_spec":
        if result.get("ok"):
            return f"{icon} Wrote the line spec: schema check passed"
        problems = len(result.get("errors", []))
        return f":material/error: Spec rejected by the schema ({problems} problem(s)), so the agent fixed it"
    if name == "run_simulation":
        passed = result.get("validation_gate", {}).get("passed")
        return f"{icon} Ran the simulation: validation gate {'passed' if passed else 'FAILED, results withheld'}"
    if name == "compare_scenario":
        return f"{icon} Compared a what-if: {result.get('change', 'scenario')}"
    if name == "suggest_improvements":
        ranked = result.get("ranked", [])
        top = f" (first: {ranked[0]['change']})" if ranked else ""
        return f"{icon} Tried {len(ranked)} one-step changes and ranked them{top}"
    if name == "simulate_shifts":
        if "errors" in result:
            return f":material/error: Shift plan rejected ({result['errors'][0]}), so the agent fixed it"
        return f"{icon} Simulated {result.get('simulated_shifts')} shifts: {result.get('parts_per_shift')} per shift"
    return f"{icon} {name}"


def show_conversation(messages: list) -> None:
    """Draw the chat: one bubble per turn, with the agent's tool steps above its reply."""
    results = {m["tool_call_id"]: json.loads(m["content"]) for m in messages if m["role"] == "tool"}
    turns = []  # (role, [messages]); one agent turn can span several assistant messages
    for m in messages:
        if m["role"] == "tool":
            continue
        if turns and m["role"] == "assistant" and turns[-1][0] == "assistant":
            turns[-1][1].append(m)
        else:
            turns.append((m["role"], [m]))
    for role, group in turns:
        with st.chat_message(role):
            for m in group:
                for call in m.get("tool_calls", []):
                    st.caption(step_caption(call["function"]["name"], results.get(call["id"], {})))
                if m.get("content"):
                    st.markdown(no_latex(m["content"]))


def queue_prompt(text: str) -> None:
    """Callback for the suggestion buttons: send this text as the next message."""
    st.session_state.queued_prompt = text


def agent_tab(spec: LineSpec, settings: dict) -> None:
    if not has_api_key():
        st.info(
            "To chat with the agent, put your OpenRouter key in the .env file "
            "(OPENROUTER_API_KEY=...) and restart the app.",
            icon=":material/key:",
        )
        return

    messages = st.session_state.setdefault("chat", [])  # the conversation survives reruns here
    with st.container(horizontal=True, vertical_alignment="center"):
        st.caption(f"Model: {model_name()} via OpenRouter. Every number it reports comes from the simulation.")
        st.button("New conversation", icon=":material/refresh:", disabled=not messages,
                  on_click=lambda: st.session_state.update(chat=[]))

    box = st.container(height=560, autoscroll=True)
    with box:
        with st.chat_message("assistant"):
            st.markdown(WELCOME)
            if not messages:
                with st.container(horizontal=True):
                    for label, text in SUGGESTIONS.items():
                        st.button(label, icon=":material/lightbulb:", on_click=queue_prompt, args=(text,))
        show_conversation(messages)

    prompt = st.chat_input("Describe your line, or ask a what-if question") or st.session_state.pop("queued_prompt", None)
    if not prompt:
        return

    with box:
        with st.chat_message("user"):
            st.markdown(no_latex(prompt))
        with st.chat_message("assistant"):
            status = st.status("Working on it", expanded=True)
            agent = LineAgent(
                settings=settings,
                run=lambda s: get_results(s, settings, "Simulating"),  # reuses runs, shows a progress bar
                messages=messages,
                spec=spec,
                on_event=status.write,
            )
            try:
                agent.ask(prompt)
            except Exception as err:  # network problem, bad key, no credits...
                status.update(label="The model call failed", state="error")
                st.error(f"{type(err).__name__}: {err}")
                return
    if agent.spec is not None and agent.spec != spec:
        st.session_state.pending_spec = agent.spec.model_dump_json(indent=2)  # applied at the top of the next run
    st.rerun()  # redraw the whole page: diagram, results and charts now show the agent's line


def results_tab(spec: LineSpec, summary, results) -> None:
    tp, busiest = summary.throughput, summary.busiest
    show_tiles(
        [
            tile("Throughput", *tp.as_strings(), sub=spec.rate_unit),
            tile("Average WIP", *summary.avg_wip.as_strings(), sub="parts in the system"),
            tile("Flow time", *summary.avg_flow_time.as_strings(), sub=f"{spec.time_unit}, start to finish"),
            tile("Bottleneck", html.escape(busiest.name), sub=f"busiest station: {busiest.utilization.mean:.1%} busy"),
        ]
    )

    st.markdown("#### Where each station's time goes")
    st.caption(
        "**Busy**: processing a part. **Blocked**: finished, but the next buffer is full. "
        "**Starved**: waiting for a part. Stations before the bottleneck get blocked; stations after it get starved."
    )
    st.altair_chart(styled(states_chart(summary)), width="stretch", theme=None)

    mean, hw = tp.as_strings()
    st.markdown("#### Throughput in each replication")
    st.caption(
        f"Each dot is one run with its own random seed. The line is the mean ({mean}); the shaded band is "
        f"its 95% confidence interval (± {hw}). More replications make the band narrower."
    )
    st.altair_chart(styled(replications_chart(results, tp, spec.rate_unit)), width="stretch", theme=None)

    with st.expander("Table view"):
        st.dataframe(station_table(spec, summary), hide_index=True)


def use_warmup(value: int) -> None:
    """Button callback. It runs before the page reruns, so it may still change the sidebar input."""
    st.session_state.warmup = value


def validation_tab(spec: LineSpec, gate, results, settings: dict) -> None:
    st.caption(
        "Before any number is shown, the model is checked against queueing theory. "
        "If one check fails, the results are withheld."
    )
    for check in gate.checks:
        color, icon, word = STATUS_BADGES[check.status]
        with st.container(border=True):
            st.markdown(f"**{check.name}** &nbsp; :{color}-badge[{icon} {word}]")
            st.caption(check.detail)

    st.markdown("#### How long the line takes to fill up (Welch's method)")
    curve = welch_warmup(results)
    st.caption(
        f"The line starts empty. Every replication records its WIP over time; the gray line averages "
        f"the {len(results)} replications window by window, and the blue line smooths that with a moving "
        "average. The blue band is the long-run level give or take its normal wobble: where the blue line "
        "first enters it, the line has settled. The gray area is the warm-up you chose, which is not measured."
    )
    st.altair_chart(styled(welch_chart(curve, settings["warmup"], spec.time_unit)), width="stretch", theme=None)
    if curve.settled and settings["warmup"] < curve.warmup:
        value = math.ceil(curve.warmup)
        st.button(f"Use a warm-up of {value:,} {spec.time_unit}", on_click=use_warmup, args=(value,),
                  icon=":material/start:", type="primary")


def improve_tab(spec: LineSpec, settings: dict) -> None:
    """Try every one-step change and rank them (the same code as the agent's suggest_improvements tool)."""
    st.caption(
        "Find the best single change: try one more machine at every station and a bigger buffer wherever "
        "the buffer is limited, each with the same random numbers, then rank them."
    )
    c1, c2, _ = st.columns([1, 1, 2])
    metric = c1.selectbox("Rank by", list(METRIC_LABELS), format_func=METRIC_LABELS.get, key="suggest_metric")
    slots = int(c2.number_input("Slots a buffer change adds", min_value=1, max_value=50, value=1, key="suggest_slots"))

    # Runs are cached, so once every change has been simulated (here or by the agent) the ranking is instant.
    todo = candidates(spec, "both", slots)
    cached = st.session_state.get("runs", {})
    if not all(run_key(c.apply(spec), settings) in cached for c in todo):
        slot = st.empty()
        if not slot.button(f"Try all {len(todo)} changes", type="primary", icon=":material/trending_up:"):
            return
        slot.empty()  # the button has done its job: hide it while the results appear

    label = {"text": "Simulating"}  # updated before each change is simulated, for the progress bar

    def on_try(k, total, candidate):
        label["text"] = f"Change {k} of {total}: {candidate.description}"

    found = suggest(spec, lambda s: get_results(s, settings, label["text"]), metric, "both", slots, on_try)
    unit = metric_unit(spec, metric)
    rows = improvement_rows(found, unit)
    if found.ranked:
        st.altair_chart(styled(improvements_chart(rows, metric)), width="stretch", theme=None)

    best = found.best
    if best is None:
        st.info("No single change makes a real improvement: every interval includes zero or points the wrong way.")
    else:
        c = best.comparison
        size = Estimate(abs(c.difference.mean), c.difference.half_width).as_strings()[0]
        verb = "rises" if c.difference.mean > 0 else "falls"
        st.success(
            f"Best change: **{best.candidate.description}**. {METRIC_LABELS[metric]} {verb} by {size} {unit} "
            f"({c.relative_change:+.1%}), and its 95% interval excludes zero, so the effect is real."
        )
    for t in found.failed:
        st.warning(f"{t.candidate.description} fails the validation gate ({', '.join(t.failed_checks)}), so it is not ranked.")
    st.caption(
        "Ranked by effect, not by cost: an extra machine usually costs far more than a buffer slot. "
        "Filled dot: a real change (its interval excludes zero). Hollow dot: could be noise. "
        "A real change under 1% is too small to matter in practice."
    )
    if found.ranked:
        with st.expander("Table view"):
            columns = ["Rank", "Change", "Kind", "New value (95% CI)", "Difference (95% CI)", "Relative change", "Verdict"]
            st.dataframe(rows[columns], hide_index=True)


def whatif_tab(spec: LineSpec, summary, baseline, settings: dict) -> None:
    st.caption("Change one thing, rerun with the same random numbers, and check whether the difference is real.")
    names = [s.name for s in spec.stations]
    c1, c2, c3, c4 = st.columns(4)
    name = c1.selectbox("Station", names, index=names.index(summary.busiest.name))
    station = spec.stations[names.index(name)]
    changes = ["Add a machine"] + (["Change buffer size"] if name != names[0] else [])
    change = c2.selectbox("Change", changes, help="The first station is the entry point, so it has no buffer.")

    if change == "Add a machine":
        scenario = spec.with_station(name, machines=station.machines + 1)
        description = f"{name}: {station.machines} → {station.machines + 1} machines"
    else:
        current = station.buffer_capacity
        new_size = int(c3.number_input("New buffer size", min_value=1, max_value=1000, value=(current or 5) + 5))
        scenario = spec.with_station(name, buffer_capacity=new_size)
        description = f"{name} buffer: {current or 'unlimited'} → {new_size}"
    metric = c4.selectbox("Compare on", list(METRIC_LABELS), format_func=METRIC_LABELS.get)

    if st.button(f"Run what-if: {description}", type="primary", icon=":material/play_arrow:"):
        get_results(scenario, settings, f"Simulating {description}")

    scenario_runs = st.session_state.get("runs", {}).get(run_key(scenario, settings))
    if scenario_runs is None:
        return  # not run yet

    scenario_gate = run_gate(scenario, scenario_runs)
    if not scenario_gate.passed:
        failed = ", ".join(c.name for c in scenario_gate.failures)
        st.error(f"The scenario fails the validation gate ({failed}), so it is not compared.", icon=":material/block:")
        return

    cmp = compare_results(baseline, scenario_runs, metric)
    unit = metric_unit(spec, metric)
    d = cmp.difference
    d_mean, d_hw = d.as_strings()
    show_tiles(
        [
            tile("Baseline", *cmp.baseline.as_strings(), sub=unit),
            tile(description, *cmp.scenario.as_strings(), sub=unit),
            tile("Change", ("+" if d.mean > 0 else "") + d_mean, d_hw, sub=f"{cmp.relative_change:+.1%}"),
        ]
    )

    size = Estimate(abs(d.mean), d.half_width).as_strings()[0]
    label = METRIC_LABELS[metric]
    if not cmp.significant:
        st.info(f"No real difference: the 95% interval for the change ({d}) includes zero, so it could be noise.")
    elif abs(cmp.relative_change) < 0.01:
        st.info(f"The change is real (its interval {d} excludes zero) but tiny: under 1%.")
    else:
        better = (d.mean > 0) == HIGHER_IS_BETTER[metric]
        verb = "rises" if d.mean > 0 else "falls"
        message = (
            f"{label} {verb} by {size} {unit} ({cmp.relative_change:+.1%}). "
            f"The 95% interval for the change ({d}) excludes zero, so this is a real effect, not noise."
        )
        (st.success if better else st.warning)(message)
    st.caption(
        "Paired comparison with common random numbers: run k of both scenarios uses the same seed, so the noise "
        "they share cancels. That is why the interval for the change is usually narrower than either scenario's own."
    )


START_LABELS = {"carry_over": "As the last shift left it", "empty": "Empty"}


def shifts_tab(spec: LineSpec, steady, settings: dict) -> None:
    st.caption(
        "How many parts real shifts make. Each simulated shift is an independent replication, so the spread "
        "between them is the real shift-to-shift variation. During breaks the whole line stops."
    )
    c1, c2, c3, c4 = st.columns(4)
    hours = c1.number_input("Hours per shift", min_value=0.5, max_value=24.0, value=8.0, step=0.5, key="shift_hours")
    breaks = c2.number_input("Breaks per shift (minutes)", min_value=0, max_value=600, value=30, step=5, key="shift_breaks")
    per_day = c3.number_input("Shifts per day", min_value=1, max_value=4, value=1, key="shift_per_day")
    days = c4.number_input("Days per week", min_value=1, max_value=7, value=5, key="shift_days")
    c5, c6, c7 = st.columns([2, 1, 1])
    start = c5.radio("At the start of each shift, the line is", list(START_LABELS), format_func=START_LABELS.get,
                     horizontal=True, key="shift_start")
    target = c6.number_input("Target parts per shift (0 = none)", min_value=0, value=0, step=10, key="shift_target")
    n = int(c7.number_input("Shifts to simulate", min_value=20, max_value=1000, value=100, step=20, key="shift_n"))
    try:
        plan = ShiftPlan(hours=hours, break_minutes=breaks, shifts_per_day=per_day, days_per_week=days,
                         start=start, target=target or None)
    except ValidationError as err:
        st.error(err.errors()[0]["msg"].removeprefix("Value error, "), icon=":material/error:")
        return

    # Simulated shifts are kept per line and plan. The target only changes how they are counted, so it is not part of the key.
    reports = st.session_state.setdefault("shift_reports", {})
    key = (run_key(spec, settings), plan.model_copy(update={"target": None}).model_dump_json(), n)
    if key not in reports:
        slot = st.empty()
        if not slot.button(f"Simulate {n} shifts", type="primary", icon=":material/schedule:"):
            st.caption(plan.describe())
            return
        slot.empty()  # the button has done its job: hide it while the results appear
        bar = st.progress(0.0, text="Simulating shifts")
        try:
            reports[key] = shift_output(
                spec, plan, steady, warmup=settings["warmup"], n_shifts=n, base_seed=settings["base_seed"],
                progress=lambda done, total: bar.progress(done / total, text=f"Simulating shift {done} of {total}"),
            )
        except ValueError as err:  # times in days, or no warm-up for carry_over
            st.error(str(err), icon=":material/error:")
            return
        finally:
            bar.empty()
    report = replace(reports[key], plan=plan)

    per_shift, per_day_e, per_week = report.per_shift, report.per_day, report.per_week
    tiles = [
        tile("Parts per shift", *per_shift.as_strings(), sub=f"{plan.productive_hours:g} productive hours"),
        tile("Parts per day", *per_day_e.as_strings(), sub=f"{plan.shifts_per_day} shift(s)"),
        tile("Parts per week", *per_week.as_strings(), sub=f"{plan.days_per_week} day(s)"),
        tile("Safe plan", f"{report.nine_in_ten:,}", sub="9 shifts in 10 make at least this"),
    ]
    share = report.reaching_target
    if share is not None:
        tiles.append(tile(f"Shifts reaching {plan.target:,}", f"{share.value:.0%}",
                          sub=f"95% CI {share.low:.0%} to {share.high:.0%}"))
    show_tiles(tiles)

    st.markdown("#### Parts in each simulated shift")
    st.altair_chart(styled(shifts_chart(report)), width="stretch", theme=None)

    loss, long_run = report.startup_loss, report.long_run
    if plan.start == "empty":
        if loss.contains(0.0):
            st.info(f"Starting empty makes no clear difference here: a running line would make {long_run} parts per shift.")
        else:
            st.info(
                f"Starting empty costs about {loss.mean:.1f} parts per shift ({loss.mean / long_run.mean:.1%}) compared "
                f"with a line that is already running ({long_run} parts per shift at the long-run rate): the first "
                "parts need time to travel down the line, and the buffers have to fill up."
            )
    else:
        st.caption(f"Check: the long-run rate (Results tab) gives {long_run} parts per shift; these shifts average {per_shift}.")
    st.caption(
        "Each ± is a 95% confidence interval for the average. Single shifts vary much more than the average does: "
        "that is what the safe plan and the chart show."
    )
    with st.expander("Table view"):
        ordered = sorted(report.parts)
        st.dataframe(
            pd.DataFrame(
                {
                    "Statistic": ["Shifts simulated", "Fewest parts", "9 in 10 shifts make at least", "Median",
                                  "Average (95% CI)", "Most parts"],
                    "Value": [f"{len(ordered)}", f"{ordered[0]:,}", f"{report.nine_in_ten:,}",
                              f"{ordered[len(ordered) // 2]:,}", str(per_shift), f"{ordered[-1]:,}"],
                }
            ),
            hide_index=True,
        )


def spec_tab() -> None:
    st.caption(
        "This JSON is the only input the simulation is built from. The agent writes it from your "
        "description; you can also edit it here and press Apply. The schema checks every change before it is used."
    )
    st.text_area("Line spec (JSON)", key="editor", height=460, label_visibility="collapsed")
    st.button("Apply changes", type="primary", on_click=apply_editor)
    for message in st.session_state.spec_errors:
        st.error(message)


# --------------------------------------------------------------------------
# Benchmark tab: shows saved runs of `python -m linesim.benchmark` (it never calls the model itself)
# --------------------------------------------------------------------------
def show_value(value) -> str:
    if value is None:
        return "no answer"
    if isinstance(value, bool):
        return "yes" if value else "no"
    return f"{value:.4g}" if isinstance(value, float) else str(value)


def run_label(path: Path) -> str:
    report = json.loads(path.read_text())
    return f"{report['date'].replace('T', ' ')[:16]} · {len(report['cases'])} cases · {report['model']}"


def error_rows(entries: list) -> pd.DataFrame:
    """One row per graded number per contestant: how far off it was, as a signed fraction."""
    rows = []
    for e in entries:
        for key, exact in e["truth"].items():
            if key not in NUMBERS:
                continue
            for who, attempt in e["attempts"].items():
                g = attempt["grades"][key]  # g["error"] is None when there was no answer
                rows.append({
                    "row": f"{e['title']} · {FIELDS[key][0]}", "contestant": CONTESTANTS[who],
                    "error": g["error"], "given": show_value(g["given"]), "exact": show_value(exact),
                })
    df = pd.DataFrame(rows)
    if not df.empty:
        df["error"] = df["error"].astype(float)  # "no answer" (None) becomes NaN
    return df


def error_chart(df: pd.DataFrame, limit: float, tolerance: float) -> alt.Chart:
    """Signed error of every graded number. Dots inside the gray band were graded right."""
    x_scale = alt.Scale(domain=[-limit, limit], clamp=True)  # a wild miss is drawn at the edge
    y = alt.Y("row:N", sort=list(dict.fromkeys(df["row"])), title=None,
              axis=alt.Axis(domain=False, ticks=False, labelPadding=10, labelLimit=360, labelColor=INK))
    y_offset = alt.YOffset("contestant:N", sort=list(CONTESTANT_COLORS))  # side by side, not on top
    tooltip = [alt.Tooltip("row:N", title="Answer"), alt.Tooltip("contestant:N", title="Who"),
               alt.Tooltip("given:N", title="Said"), alt.Tooltip("exact:N", title="Exact")]

    band = alt.Chart(pd.DataFrame({"low": [-tolerance], "high": [tolerance]})).mark_rect(
        color=GRID, opacity=0.7
    ).encode(x=alt.X("low:Q", scale=x_scale), x2="high:Q")
    zero = alt.Chart(pd.DataFrame({"x": [0.0]})).mark_rule(color=AXIS).encode(x=alt.X("x:Q", scale=x_scale))
    dots = alt.Chart(df[df["error"].notna()]).mark_circle(size=110, opacity=1, stroke=SURFACE, strokeWidth=2).encode(
        x=alt.X("error:Q", scale=x_scale, title="Error vs the exact answer", axis=alt.Axis(format="+.0%", tickCount=6)),
        y=y, yOffset=y_offset,
        color=alt.Color("contestant:N", title=None,
                        scale=alt.Scale(domain=list(CONTESTANT_COLORS), range=list(CONTESTANT_COLORS.values()))),
        tooltip=tooltip + [alt.Tooltip("error:Q", title="Error", format="+.1%")],
    )
    # No answer: there is no dot to draw, so say so in words, in that contestant's slot of the row.
    missing = alt.Chart(df[df["error"].isna()]).mark_text(align="right", dx=-6, color=MUTED, fontSize=12).encode(
        x=alt.datum(limit), y=y, yOffset=y_offset, text="label:N", tooltip=tooltip,
    ).transform_calculate(label="datum.contestant + ': no answer'")
    return (band + zero + dots + missing).properties(height=alt.Step(32))


def case_table(entries: list) -> pd.DataFrame:
    rows = []
    for e in entries:
        row = {"Tier": TIERS[e.get("tier", "paper")][0], "Case": e["title"], "What it tests": e["tests"]}
        for who, label in CONTESTANTS.items():
            attempt = e["attempts"].get(who)
            if attempt is None:
                row[label] = "not run"
            elif attempt.get("error"):
                row[label] = "error: " + attempt["error"]
            else:
                row[label] = "✓ solved" if attempt["solved"] else "✗ " + "; ".join(misses(attempt))
        rows.append(row)
    return pd.DataFrame(rows)


def case_details(e: dict) -> None:
    st.markdown("**Question**")
    st.markdown("> " + no_latex(e["question"]))
    exact = ", ".join(f"{FIELDS[k][0]} {show_value(v)}" for k, v in e["truth"].items())
    st.markdown(f"**Exact answer:** {exact}  \n{no_latex(e['source'])}")
    for column, (who, attempt) in zip(st.columns(len(e["attempts"])), e["attempts"].items()):
        with column:
            verdict = ":green-badge[:material/check: solved]" if attempt["solved"] else ":red-badge[:material/close: wrong]"
            st.markdown(f"**{CONTESTANTS[who]}** &nbsp; {verdict}")
            facts = [f"{attempt['seconds']:.0f} s", f"${attempt.get('usage', {}).get('cost', 0):.3f}"]
            if attempt.get("steps"):
                facts.insert(0, f"{len(attempt['steps'])} tool calls")
            if attempt.get("out_of_room"):
                facts.append("hit the token limit, then was asked for its best answer")
            st.caption(no_latex(" · ".join(facts)))
            with st.container(height=380):
                st.markdown(no_latex(attempt["reply"]) if attempt["reply"] else f"_{attempt.get('error', 'no reply')}_")


def benchmark_tab() -> None:
    reports = saved_reports()
    if not reports:
        st.info(
            "No benchmark runs yet. In a terminal, run `python -m linesim.benchmark` (about $1 of "
            "OpenRouter credit, a few minutes), then reload this page.",
            icon=":material/science:",
        )
        return
    path = st.selectbox("Benchmark run", reports, format_func=run_label) if len(reports) > 1 else reports[0]
    report = json.loads(Path(path).read_text())
    entries, tolerance = report["cases"], report["tolerance"]
    st.caption(
        f"Each case is a line with an exact answer. Both contestants use {report['model']} and get the same "
        "question. The **agent** writes a spec and runs the simulation; the **LLM alone** has no tools and has "
        f"to work it out. A number is right within ±{tolerance:.0%} of the exact answer; a station name or a "
        "yes/no must match. A case is solved when every answer in it is right."
    )

    tiers = [t for t in TIERS if any(e.get("tier", "paper") == t for e in entries)]
    by_tier = {t: [e for e in entries if e.get("tier", "paper") == t] for t in tiers}
    tiles = []
    for t in tiers:
        for who, score in totals(by_tier[t]).items():
            tiles.append(tile(f"{TIERS[t][0]}: {CONTESTANTS[who]}", f"{score['solved']} / {score['cases']}",
                              sub="cases solved"))
    show_tiles(tiles)
    overall = totals(entries)
    notes = [f"{CONTESTANTS[w]} cost ${s['cost']:.2f}" for w, s in overall.items()]
    if "agent" in overall:
        notes.insert(0, f"The agent built the right line for {overall['agent']['spec_ok']} of {overall['agent']['cases']} cases")
    st.caption(no_latex(" · ".join(notes)))

    errors = error_rows(entries)
    largest = errors["error"].abs().max() if not errors.empty else 0.0
    limit = max(0.10, min(0.60, math.ceil(largest * 1.15 * 20) / 20))  # symmetric, in steps of 5%
    for t in tiers:
        st.markdown(f"#### {TIERS[t][0]}")
        st.caption(TIERS[t][1])
        df = error_rows(by_tier[t])
        if not df.empty:
            st.altair_chart(styled(error_chart(df, limit, tolerance)), width="stretch", theme=None)
    extra = " Misses beyond the edge are drawn at the edge; hover for the real number." if largest > limit else ""
    if not errors.empty and errors["error"].isna().any():
        extra += " A contestant that gave no number is marked “no answer”."
    st.caption(
        f"Each dot is one graded number. Inside the gray band (±{tolerance:.0%}) it was graded right. "
        "Station names and yes/no answers are in the table." + extra
    )

    st.markdown("#### Case by case")
    st.dataframe(case_table(entries), hide_index=True)

    st.markdown("#### Questions and full replies")
    for e in entries:
        marks = "  ".join(
            f"{CONTESTANTS[w]} {'✓' if a['solved'] else '✗'}" for w, a in e["attempts"].items()
        )
        with st.expander(f"{e['title']}  ·  {marks}"):
            case_details(e)


# --------------------------------------------------------------------------
# The page (runs top to bottom on every interaction)
# --------------------------------------------------------------------------
st.set_page_config(page_title="linesim", page_icon=":material/factory:", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)

if "spec_text" not in st.session_state:  # first visit: start with the demo line
    st.session_state.example = str(DEFAULT_EXAMPLE)
    load_example()
if "pending_spec" in st.session_state:  # the agent built a new line during the last run
    text = st.session_state.pop("pending_spec")
    st.session_state.spec_text = text
    st.session_state.editor = text

with st.sidebar:
    st.markdown("### :material/factory: linesim")
    st.caption("Discrete-event simulation of serial production lines")
    st.selectbox("Line", example_files(), key="example", format_func=example_name, on_change=load_example)

spec = LineSpec.model_validate_json(st.session_state.spec_text)  # always valid: checked before it is stored

with st.sidebar:
    st.markdown("#### Experiment")
    st.session_state.setdefault("warmup", 1_000)  # the default, set here because the input has a key
    settings = {
        "n_reps": st.slider("Replications", 2, 30, 10, help="Independent runs of the same line, each with its own seed."),
        "run_length": st.number_input(f"Run length ({spec.time_unit})", min_value=1_000, max_value=500_000,
                                      value=10_000, step=1_000),
        # key="warmup": the Validation tab's "Use a warm-up of ..." button sets it (see use_warmup).
        "warmup": st.number_input(f"Warm-up ({spec.time_unit})", min_value=0, step=500, key="warmup",
                                  help="Simulated but not measured: the line starts empty, which is not typical. "
                                       "The Validation tab shows how long this line takes to fill up."),
        "base_seed": st.number_input("Base seed", min_value=0, value=1, help="Run k uses seed base + k."),
    }
    st.caption("Confidence intervals are 95%.")
    if settings["warmup"] >= settings["run_length"]:
        st.error("The warm-up must be shorter than the run.")
        st.stop()

st.caption("LINESIM · SIMULATION DASHBOARD")
st.title(spec.name)
with st.container(horizontal=True):
    st.badge("Saturated line" if spec.interarrival is None else "Random arrivals", color="gray")
    st.badge(f"{len(spec.stations)} stations", color="gray")
    st.badge(f"Times in {spec.time_unit}", color="gray")
st.markdown(flow_diagram(spec), unsafe_allow_html=True)

results = get_results(spec, settings, "Simulating")
summary = summarize(results)
gate = run_gate(spec, results)

if not gate.passed:
    failed = ", ".join(c.name for c in gate.failures)
    st.error(f"Validation gate failed ({failed}). Results are withheld: see the Validation tab.", icon=":material/block:")
elif gate.warnings:
    st.warning(f"Validation gate passed with {len(gate.warnings)} warning(s): see the Validation tab.",
               icon=":material/warning:")
else:
    st.success(f"Validation gate passed: all {len(gate.checks)} checks.", icon=":material/verified:")

tab_agent, tab_results, tab_validation, tab_improve, tab_whatif, tab_shifts, tab_spec, tab_benchmark = st.tabs(
    ["Agent", "Results", "Validation", "Improve", "What-if", "Shifts", "Spec", "Benchmark"]
)
with tab_agent:
    agent_tab(spec, settings)
with tab_results:
    if gate.passed:
        results_tab(spec, summary, results)
    else:
        st.info("These numbers would not be trustworthy, so they are not shown.", icon=":material/visibility_off:")
with tab_validation:
    validation_tab(spec, gate, results, settings)
with tab_improve:
    if gate.passed:
        improve_tab(spec, settings)
    else:
        st.info("Improvements need a baseline that passes the validation gate.")
with tab_whatif:
    if gate.passed:
        whatif_tab(spec, summary, results, settings)
    else:
        st.info("What-if comparisons need a baseline that passes the validation gate.")
with tab_shifts:
    if gate.passed:
        shifts_tab(spec, results, settings)
    else:
        st.info("Shift numbers need a line that passes the validation gate.")
with tab_spec:
    spec_tab()
with tab_benchmark:
    benchmark_tab()
