"""The monitoring page. It holds no data of its own: everything comes from the stream's API."""

from __future__ import annotations

import os
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import altair as alt
import pandas as pd
import requests
import streamlit as st

API = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")
REPO = "https://github.com/luqman304/realtime-fraud-stream"
PARIS = ZoneInfo("Europe/Paris")

st.set_page_config(page_title="Live fraud alerts", layout="wide")
st.html("<style>.block-container{padding-top:2.5rem;max-width:1240px}</style>")
DARK = st.context.theme.type == "dark"
BLUE, ORANGE = ("#338ced", "#e76624") if DARK else ("#257de0", "#f47230")
RED, GREY = ("#eb6263", "#7a7a7a") if DARK else ("#d03b3b", "#a3a3a3")
INK = "#efefef" if DARK else "#191919"


class NotReady(Exception):
    pass


def get(path: str, timeout: float = 10):
    try:
        r = requests.get(API + path, timeout=timeout)
    except requests.RequestException as e:
        raise NotReady from e
    if r.status_code >= 500:
        raise NotReady
    return r.json() if r.ok else None


def wait_until_awake() -> None:
    """The free host puts the stream to sleep when nobody is watching. The first request wakes it up."""
    if st.session_state.get("awake"):
        return
    with st.spinner("Starting Kafka and the scorer. After a quiet spell this takes about a minute."):
        for _ in range(40):
            try:
                if get("/stats", timeout=60)["scored"]:
                    st.session_state.awake = True
                    return
            except NotReady:
                pass
            time.sleep(3)
    st.error("The stream did not start. Reload the page in a minute.")
    st.stop()


def clock(ms: float) -> str:
    return datetime.fromtimestamp(ms / 1000, PARIS).strftime("%H:%M:%S")


def number(v, unit: str = "") -> str:
    return "–" if v is None else f"{v:,.0f}{unit}"


def line_chart(df: pd.DataFrame, series: dict[str, tuple[str, str]], unit: str) -> alt.Chart:
    """Lines over the last ten minutes, one axis, with every value of a moment in one tooltip."""
    long = df.melt("at", list(series), "key", "value").dropna()
    long["name"] = long["key"].map({k: v[0] for k, v in series.items()})
    scale = alt.Scale(domain=[v[0] for v in series.values()], range=[v[1] for v in series.values()])
    legend = alt.Legend(title=None, orient="top", symbolType="stroke", labelLimit=400) if len(series) > 1 else None
    x = alt.X("at:T", title=None, axis=alt.Axis(format="%H:%M", grid=False, tickCount=5))
    y = alt.Y("value:Q", title=unit, axis=alt.Axis(tickCount=4), scale=alt.Scale(zero=True))
    lines = alt.Chart(long).mark_line(strokeWidth=2, interpolate="monotone").encode(
        x, y, alt.Color("name:N", scale=scale, legend=legend))
    near = alt.selection_point(nearest=True, on="pointerover", fields=["at"], empty=False, clear="pointerout")
    names = [v[0] for v in series.values()]
    rule = alt.Chart(long).transform_pivot("name", "value", ["at"]).mark_rule(color=GREY).encode(
        x="at:T", opacity=alt.condition(near, alt.value(0.6), alt.value(0)),
        tooltip=[alt.Tooltip("at:T", title="Time", format="%H:%M:%S"),
                 *[alt.Tooltip(f"{n}:Q", title=n, format=",.1f") for n in names]]).add_params(near)
    return (lines + rule).properties(height=190)


@st.fragment(run_every=2)
def live() -> None:
    try:
        s, timeline, events, alerts = get("/stats"), get("/timeline"), get("/events"), get("/alerts?limit=25")
    except NotReady:
        st.warning("The stream is not answering. Trying again.")
        st.session_state.awake = False
        return
    alarm = st.empty()  # always there, so that the charts below keep their place when the alarm goes on
    if s["feed_alarm"]:
        alarm.warning(f"**Feed alarm.** {s['columns_out_of_range']:.0%} of the columns are outside the range seen in "
                      "training. Something upstream is probably broken, so the fraud scores cannot be trusted now.")
    k = st.columns(6)
    k[0].metric("Payments per second", f"{s['per_second']:.1f}",
                help="Average over the last minute, without the catch-up after a start")
    k[1].metric("Median delay", number(s["delay_ms"]["p50"], " ms"),
                help="From the moment a payment is sent to the moment its committed score can be read, "
                     f"over the last minute ({s['delay_payments']:,} payments)")
    k[2].metric("95% faster than", number(s["delay_ms"]["p95"], " ms"))
    k[3].metric("Waiting", number(s["waiting"]), help="Payments on the topic without a committed score")
    k[4].metric("Alerts", number(s["alerts"]), help=f"Out of {s['scored']:,} payments since the stream started")
    k[5].metric("Lost or scored twice", number(s["skipped"] + s["answered_twice"]),
                help="Every payment must get exactly one answer. Kill the scorer with the button above and watch.")

    if s["period"]:
        period = int(s["period"].split("-")[1])
        note = f"Now sending period {period} of periods 35 to 49."
        if period >= 43:
            note += " From period 43 on the models miss almost all fraud. The Accuracy tab shows why."
        if s["running_for_s"] < 90:
            note += " The stream has just started: the delay still counts payments that waited for Kafka to start."
        st.caption(note)

    df = pd.DataFrame(timeline)
    df["at"] = pd.to_datetime(df["at"], unit="s", utc=True).dt.tz_convert(PARIS).dt.tz_localize(None)
    c = st.columns(3)
    c[0].markdown("**Time from payment to result**")
    c[0].altair_chart(line_chart(df, {"median": ("Median", BLUE), "p95": ("95% under", ORANGE)}, "ms"))
    c[1].markdown("**Payments scored**")
    c[1].altair_chart(line_chart(df, {"per_second": ("Payments per second", BLUE)}, "per second"))
    c[2].markdown("**Payments waiting**")
    c[2].altair_chart(line_chart(df, {"waiting": ("Waiting", BLUE)}, "payments"))

    left, right = st.columns([3, 2])
    left.markdown("**Latest alerts**")
    truth = {True: "Fraud confirmed", False: "False alarm", None: "Not known yet"}
    rows = [{"Time": clock(a["sent_at"]), "Payment": str(a["tx_id"]), "Fraud score": a["fraud"],
             "Spends from": a["parents"], "What it really was": truth[a["truth"]],
             "Source": a["kind"].replace("-", " ")} for a in alerts]
    if rows:
        left.dataframe(pd.DataFrame(rows), hide_index=True, height=300, column_config={
            "Fraud score": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
            "Spends from": st.column_config.NumberColumn(help="How many earlier payments its money comes from")})
    else:
        left.info("No alert yet.")
    right.markdown("**What happened**")
    for e in events["events"][:7]:
        right.markdown(f"{clock(e['at'])} &nbsp; {e['text'][0].upper() + e['text'][1:]}")
    for r in events["rejected"][:3]:
        right.markdown(f"{clock(r['at'])} &nbsp; Message set aside: {r['reason']}")
    if not events["events"] and not events["rejected"]:
        right.caption("Nothing unusual since the stream started. Use the buttons above to change that.")


def experiments() -> None:
    st.markdown("**Disturb it**")
    choices = {
        "crash": ("Kill the scorer", "Stops the scoring process halfway through its work. Another one starts, rebuilds "
                                     "its memory from Kafka and continues at the first payment without a result."),
        "burst": ("Send 1,000 at once", "The queue builds up and drains, and the payments behind it wait longer."),
        "bad-feed": ("Break the feed", "Sends 300 payments whose columns are shifted by one. The fraud model does not "
                                       "notice, the feed alarm should."),
        "broken-message": ("Send unreadable messages", "They are set aside with a reason, and scoring goes on."),
    }
    for col, (what, (label, explain)) in zip(st.columns(4), choices.items(), strict=True):
        if col.button(label, help=explain, width="stretch"):
            try:
                r = requests.post(f"{API}/experiments/{what}", timeout=15)
                st.toast("Started. Watch the numbers." if r.ok else r.json().get("detail", "Not possible now."))
            except requests.RequestException:
                st.toast("The stream did not answer.")


@st.fragment
def follow_the_money() -> None:
    st.markdown("**Follow the money**")
    st.caption("The payments an alert got its money from, up to three steps back. This is what the graph model sees.")
    try:
        alerts = [a for a in get("/alerts?limit=60") if a["parents"]]
        if not alerts:
            st.info("No alert with earlier payments yet.")
            return
        alerts.sort(key=lambda a: -a["parents"])
        c = st.columns([3, 1], vertical_alignment="bottom")
        names = {a["tx_id"]: f"{a['tx_id']}, score {a['fraud']:.2f}, spends from {a['parents']}" for a in alerts}
        chosen = c[0].selectbox("Alert", list(names), format_func=names.get)
        c[1].button("Load newer alerts", width="stretch")
        p = get(f"/payments/{chosen}")
    except NotReady:
        p = None
    if not p:
        st.info("This payment is no longer in memory. Load newer alerts.")
        return
    nodes = pd.DataFrame(p["nodes"])
    nodes["place"] = nodes.groupby("back").cumcount()
    nodes["place"] -= nodes.groupby("back")["place"].transform("mean")
    nodes["kind"] = nodes["alert"].map({True: "Alert", False: "No alert"})
    nodes["score"] = nodes["fraud"].map("{:.2f}".format)
    nodes["outcome"] = [{True: "Fraud", False: "Legal"}.get(t, "Not known") for t in nodes["truth"]]
    at = nodes.set_index("tx_id")[["back", "place"]]
    ends = [{"link": i, "x": -at.back[t], "place": at.place[t]} for i, pair in enumerate(p["links"]) for t in pair]
    nodes["x"] = -nodes["back"]
    steps = "datum.value == 0 ? 'the alert' : -datum.value + (datum.value == -1 ? ' step back' : ' steps back')"
    x = alt.X("x:Q", title=None, scale=alt.Scale(domain=[-nodes["back"].max() - 0.3, 0.3]),
              axis=alt.Axis(values=list(range(-int(nodes["back"].max()), 1)), labelExpr=steps, grid=False))
    y = alt.Y("place:Q", axis=None, scale=alt.Scale(padding=20))
    color = alt.Color("kind:N", title=None, legend=alt.Legend(orient="top"),
                      scale=alt.Scale(domain=["Alert", "No alert"], range=[RED, GREY]))
    tips = [alt.Tooltip("tx_id:N", title="Payment"), alt.Tooltip("score:N", title="Fraud score"),
            alt.Tooltip("outcome:N", title="What it was")]
    dots = alt.Chart(nodes).mark_circle(size=170, opacity=1).encode(x, y, color, tooltip=tips)
    chart = dots
    if len(nodes) <= 16:
        chart += alt.Chart(nodes).mark_text(dy=-15, color=INK).encode(x, y, text="score:N")
    if ends:
        chart = alt.Chart(pd.DataFrame(ends)).mark_line(color=GREY, strokeWidth=1).encode(x, y, detail="link:N") + chart
    st.altair_chart(chart.properties(height=min(520, 140 + 26 * int(nodes.groupby("back").size().max()))))


def accuracy() -> None:
    try:
        m, q = get("/model"), get("/quality")["all"]
    except NotReady:
        st.warning("The stream is not answering. Reload the page.")
        return
    st.markdown("#### Since the stream last started")
    c = st.columns(4)
    c[0].metric("Fraud caught", q["caught"])
    c[1].metric("Fraud missed", q["missed"])
    c[2].metric("False alarms", q["false_alarm"])
    c[3].metric("Alerts that were right", "–" if q["precision"] is None else f"{q['precision']:.0%}")
    st.caption("Only payments whose real outcome is known count, about one in four. Outcomes arrive on their own "
               "topic a minute after the payment, and the models never see them.")

    st.markdown("#### On all 67,504 payments the models were not trained on")
    order = ["Served blend", "Random forest, arrival-time columns",
             "GraphSAGE, arrival-time graph", "Original GraphSAGE, dropped into the stream",
             "Original GraphSAGE, whole graph visible"]
    rows = []
    for name in order:
        if r := m["results"].get(name):
            rows.append({"Model": name, "Alerts that are right": r["all"]["precision"],
                         "Fraud found": r["all"]["recall"], "F1": r["all"]["f1"],
                         "F1, periods 35 to 42": r["35-42"]["f1"], "F1, periods 43 to 49": r["43-49"]["f1"]})
    pct, two = st.column_config.NumberColumn(format="percent"), st.column_config.NumberColumn(format="%.2f")
    st.dataframe(pd.DataFrame(rows).round(3), hide_index=True, column_config={
        "Alerts that are right": pct, "Fraud found": pct, "F1": two, "F1, periods 35 to 42": two,
        "F1, periods 43 to 49": two})
    st.markdown(
        "The original GraphSAGE was trained with the whole graph visible, including payments that come later. A "
        "stream cannot know those, so it loses accuracy the moment it is deployed. The models here were trained "
        "again with only what is known when a payment arrives.")

    st.markdown("#### After period 43 the fraud changes, and the models miss it")
    names = ["Forest as deployed", "Forest retrained before each period"]
    r = pd.DataFrame([{"period": int(k), names[0]: v["frozen"], names[1]: v["retrained"],
                       "fraud": v["fraud_payments"]} for k, v in m["retraining"].items()])
    long = r.melt(["period", "fraud"], var_name="name", value_name="value")
    st.altair_chart(alt.Chart(long).mark_bar(cornerRadiusEnd=4).encode(
        alt.X("period:O", title="Period (about two weeks each)", axis=alt.Axis(labelAngle=0)),
        alt.Y("value:Q", title="Average precision", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(tickCount=5)),
        alt.Color("name:N", title=None, scale=alt.Scale(domain=names, range=[BLUE, ORANGE]),
                  legend=alt.Legend(orient="top", labelLimit=400)),
        alt.XOffset("name:N", sort=names),
        tooltip=[alt.Tooltip("period:O", title="Period"), alt.Tooltip("name:N", title="Model"),
                 alt.Tooltip("value:Q", title="Average precision", format=".2f"),
                 alt.Tooltip("fraud:Q", title="Known fraud payments")]).properties(height=260))
    st.markdown(
        "A large dark market closed at period 43 and the fraud that followed looks different. Retraining with the "
        "fraud confirmed so far does not help at first, because there are too few new examples, and then brings "
        "detection back in the last periods. The stream serves the frozen model, so its misses there are real.")
    with st.expander("The numbers behind the chart"):
        st.dataframe(r.rename(columns={"period": "Period", "fraud": "Known fraud payments"}), hide_index=True)

    low = m["lower_level"]
    st.markdown("#### Two ideas that failed")
    st.markdown(
        f"**A lower alert level.** An alert needs a score of {m['alert_at']}. On the validation periods a level of "
        f"{low['level']} looked safe: {low['precision_on_validation']:.0%} of its alerts were right. On the later "
        f"periods it was {low['precision']:.0%}, so the level stayed where it was.")
    iso, feed = m["isolation"], m["feed_check"]
    st.markdown(
        f"**An isolation forest.** It looks for payments unlike the rest. Here it finds fraud worse than guessing "
        f"(average precision {iso['fraud_average_precision']:.2f}, guessing gives {iso['fraud_base_rate']:.2f}), "
        "because fraud in this data looks more ordinary than legal payments. It also loses to a simple check of the "
        "column ranges at noticing a broken feed. Its score is computed and shown, and decides nothing.")
    st.dataframe(pd.DataFrame([{"What is wrong with the feed": k[0].upper() + k[1:], "Column ranges": v["columns"],
                                "Isolation forest": v["isolation_forest"]} for k, v in feed.items()]),
                 hide_index=True, width="content", column_config={"Column ranges": pct, "Isolation forest": pct})
    st.caption("Share of windows of 300 payments that raise the alarm.")


def how() -> None:
    st.markdown(f"""
**The data.** Real Bitcoin payments from the public Elliptic data set, replayed at five per second. The models were
trained on periods 1 to 34; the stream sends periods 35 to 49, in an order in which every payment follows the ones it
spends from. When it reaches the end it starts again.

**The path of a payment**
1. The producer writes it to the Kafka topic `payments`.
2. The scorer checks it. A message it cannot read goes to `rejected` with the reason.
3. A graph neural network (GraphSAGE) and a random forest score it, from its own 93 columns and the earlier payments
   it gets its money from. The fraud score is a weighted average of the two.
4. The result goes to `scores`, and to `alerts` when it is high enough, in the same Kafka transaction that records
   the payment as done. If the scorer dies in between, all of it is undone and the payment is scored again.
5. A minute later the real outcome arrives on `outcomes`, and the page counts whether the alert was right.

**On this free host** Kafka, the producer, the scorer and the API share one container with half a gigabyte of memory
and a tenth of a processor. It sleeps when nobody is watching. With `docker compose up` each part runs in its own
container, with a second scorer waiting to take over.

[Code, tests and measurements]({REPO}) · [API]({API}/docs)
""")


st.title("Live fraud alerts on Bitcoin payments")
st.caption("Real, anonymised payments, replayed through Kafka and scored one by one as they arrive.")
wait_until_awake()
tabs = st.tabs(["Live", "Accuracy", "How it works"])
with tabs[0]:
    experiments()
    live()
    follow_the_money()
with tabs[1]:
    accuracy()
with tabs[2]:
    how()
