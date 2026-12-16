"""Build the Routine Graph / EgoMemReason ablation report PDF from report_data.json."""
import datetime
import json
import statistics
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
                                Image, PageBreak, KeepTogether)

SCRATCH = Path("reports/figures")
SCRATCH.mkdir(parents=True, exist_ok=True)
DATA = json.loads(Path("reports/report_data.json").read_text(encoding="utf-8"))
TODAY = datetime.date.today()
TODAY_LONG = TODAY.strftime("%d %B %Y").lstrip("0")
TODAY_SHORT = TODAY.strftime("%d %b %Y").lstrip("0")
OUT = Path("reports/routine_graph_ablation_report.pdf")
OUT.parent.mkdir(parents=True, exist_ok=True)

INK = colors.HexColor("#1a1a1a")
MUTED = colors.HexColor("#5b6472")
RULE = colors.HexColor("#d4d8dd")
BAND = colors.HexColor("#f2f4f7")
ACCENT = colors.HexColor("#2f6f8f")
WARN = colors.HexColor("#9c5410")
PALETTE = ["#2f6f8f", "#8f6a2f", "#5f8f2f", "#8f2f5f", "#2f8f7a", "#6a2f8f"]

ABL = ["activity", "next", "habit", "routine", "full"]
LABEL = {"activity": "activity", "next": "next", "habit": "habit",
         "routine": "routine", "full": "full"}

styles = getSampleStyleSheet()
S = {
    "title": ParagraphStyle("title", parent=styles["Title"], fontName="Helvetica-Bold",
                            fontSize=21, leading=25, textColor=INK, alignment=TA_LEFT,
                            spaceAfter=2),
    "sub": ParagraphStyle("sub", parent=styles["Normal"], fontName="Helvetica",
                          fontSize=10.5, leading=15, textColor=MUTED, spaceAfter=14),
    "h1": ParagraphStyle("h1", parent=styles["Normal"], fontName="Helvetica-Bold",
                         fontSize=14, leading=18, textColor=INK, spaceBefore=16, spaceAfter=7),
    "h2": ParagraphStyle("h2", parent=styles["Normal"], fontName="Helvetica-Bold",
                         fontSize=11, leading=15, textColor=INK, spaceBefore=11, spaceAfter=5),
    "body": ParagraphStyle("body", parent=styles["Normal"], fontName="Helvetica",
                           fontSize=9.6, leading=14.2, textColor=INK, spaceAfter=7),
    "small": ParagraphStyle("small", parent=styles["Normal"], fontName="Helvetica",
                            fontSize=8.3, leading=11.6, textColor=MUTED, spaceAfter=6),
    "cell": ParagraphStyle("cell", parent=styles["Normal"], fontName="Helvetica",
                           fontSize=8.2, leading=10.8, textColor=INK),
    "cellb": ParagraphStyle("cellb", parent=styles["Normal"], fontName="Helvetica-Bold",
                            fontSize=8.2, leading=10.8, textColor=INK),
}


def para(text, style="body"):
    return Paragraph(text, S[style])


def callout(title, text, tone=ACCENT):
    inner = [[Paragraph(f"<b>{title}</b>", S["cellb"])], [Paragraph(text, S["cell"])]]
    t = Table(inner, colWidths=[165 * mm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), BAND),
        ("LEFTPADDING", (0, 0), (-1, -1), 9), ("RIGHTPADDING", (0, 0), (-1, -1), 9),
        ("TOPPADDING", (0, 0), (-1, 0), 7), ("BOTTOMPADDING", (0, -1), (-1, -1), 8),
        ("TOPPADDING", (0, 1), (-1, 1), 2),
        ("LINEBEFORE", (0, 0), (0, -1), 2.4, tone),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    return KeepTogether([t])


def table(header, rows, widths, align_right=None, note=None, highlight_rows=(), split=False):
    align_right = align_right or []
    data = [[Paragraph(f"<b>{h}</b>", S["cellb"]) for h in header]]
    for r in rows:
        data.append([c if isinstance(c, Paragraph) else Paragraph(str(c), S["cell"]) for c in r])
    t = Table(data, colWidths=widths, repeatRows=1)
    style = [
        ("LINEBELOW", (0, 0), (-1, 0), 0.9, INK),
        ("LINEBELOW", (0, -1), (-1, -1), 0.7, RULE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 4.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]
    for i in range(1, len(data)):
        if i % 2 == 0:
            style.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#fafbfc")))
    for i in highlight_rows:
        style.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#fdf4e8")))
    for c in align_right:
        style.append(("ALIGN", (c, 1), (c, -1), "RIGHT"))
        style.append(("ALIGN", (c, 0), (c, 0), "RIGHT"))
    t.setStyle(TableStyle(style))
    if note:
        parts = [t, Spacer(1, 3), para(note, "small")]
        # A long table that must stay whole pushes a page of white space ahead of itself;
        # repeatRows keeps the header on each piece, so let it break instead.
        return parts if split else KeepTogether(parts)
    return [t] if split else t


def chart(name, draw, width=165, height=62):
    fig_w, fig_h = width / 25.4, height / 25.4
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=200)
    draw(ax)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#9aa3ad")
        ax.spines[side].set_linewidth(0.7)
    ax.tick_params(labelsize=7, colors="#4a5260", length=3, width=0.7)
    ax.yaxis.label.set_fontsize(7.5)
    ax.xaxis.label.set_fontsize(7.5)
    ax.yaxis.label.set_color("#4a5260")
    ax.xaxis.label.set_color("#4a5260")
    fig.tight_layout(pad=0.35)
    path = SCRATCH / f"fig_{name}.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    # bbox_inches="tight" trims to an unknown size, so scale from the file's real aspect ratio.
    from reportlab.lib.utils import ImageReader
    px_w, px_h = ImageReader(str(path)).getSize()
    return Image(str(path), width=width * mm, height=width * mm * px_h / px_w)


# ---------------------------------------------------------------- derived values
runs = DATA["runs"]
det = DATA["determinism"]
steps = DATA["steps"]
tot = DATA["totals"]
con = DATA["construction"]
ctot = DATA["construction_totals"]
leak = DATA["leakage"]
vsfull = DATA["vs_full"]

SNAPS = list(con.keys())


def at(ab, s):
    """Mean of the metric dicts for ablation ab at step limit s."""
    rs = steps[ab].get(str(s), [])
    return rs


def mean_of(ab, s, key):
    rs = at(ab, s)
    return statistics.mean(r[key] for r in rs) if rs else None


PARTS = ["Jake", "Alice", "Tasha", "Lucia", "Katrina", "Shure"]
qn = sum(DATA["by_query_type"].values())

story = []

# ---------------------------------------------------------------- title
story.append(para("Routine Graph on EgoMemReason", "title"))
story.append(para("Ablation matrix, temporal-isolation audit, reproducibility and agent step-limit "
                  "sensitivity &middot; generated " + TODAY_LONG, "sub"))

complete = len(runs)
story.append(callout(
    "Read this first: there are no accuracy numbers in this report",
    "Every answered question in this matrix carries <b>correct_answer = null</b>. The public "
    "EgoMemReason annotations ship without gold labels, so nothing here measures whether an answer "
    f"is right. All {complete} runs are therefore <b>cost, behaviour and validity</b> measurements. "
    "Accuracy requires submitting the per-run <font face='Courier'>submission.json</font> files to "
    "the EgoMemReason leaderboard; until that happens, no claim of the form "
    "&ldquo;channel X improves performance&rdquo; is supported by this data.", WARN))
story.append(Spacer(1, 8))

LIMITS_ALL = sorted({int(x) for ab in ABL for x in steps[ab]})
_missing = [f"{LABEL[ab]} at {lim}" for ab in ABL for lim in LIMITS_ALL if not steps[ab].get(str(lim))]
_limit_list = ", ".join(str(x) for x in LIMITS_ALL[:-1]) + f" and {LIMITS_ALL[-1]}"
if _missing:
    COVERAGE = (f"This document covers step limits {_limit_list}; still running: "
                + ", ".join(_missing) + ". It will be regenerated when they land.")
else:
    COVERAGE = (f"The matrix is <b>complete</b>: every configuration ran at step limits {_limit_list}, "
                "with limit 20 run twice.")

story.append(para("What was run", "h1"))
story.append(para(
    f"The matrix pairs {len(ABL)} retrieval configurations against {len(LIMITS_ALL)} agent step limits. "
    f"<b>{complete} runs are complete</b> at the time of writing, covering "
    f"<b>{tot['questions_total']:,} answered questions</b>, {tot['total_tokens']/1e6:.1f}M tokens, "
    f"{tot['wall_hours']:.1f} h of metered wall time and {tot['cpu_hours']:.1f} h CPU "
    "(two runs lost their process-level timing; see the appendix). "
    + COVERAGE))

grid_rows = []
for ab in ABL:
    cells = [Paragraph(f"<b>{LABEL[ab]}</b>", S["cellb"])]
    for s in (5, 10, 15, 20):
        rs = at(ab, s)
        if rs:
            cells.append(Paragraph(f"done ({len(rs)}&times;)", S["cell"]))
        else:
            cells.append(Paragraph("<font color='#9aa3ad'>queued</font>", S["cell"]))
    ch = runs[f"{ab}_steps20_rep1"]["channels"]
    cells.append(Paragraph(", ".join(ch), S["cell"]))
    grid_rows.append(cells)
story.append(Spacer(1, 4))
story.append(table(["config", "steps 5", "steps 10", "steps 15", "steps 20", "retrieval channels"],
                   grid_rows, [21 * mm, 19 * mm, 21 * mm, 20 * mm, 22 * mm, 62 * mm],
                   note="Limit 20 ran twice; that replicate is what makes the reproducibility section below possible. "
                        "The “next” configuration is activity-only retrieval with follow-edge traversal enabled."))

# ---------------------------------------------------------------- the system
story.append(para("The system under test", "h1"))
story.append(para(
    "A <b>Routine Graph</b> is a three-layer memory over one participant's egocentric activity log. "
    "The bottom layer is the activities themselves. Above it sit two kinds of discovered "
    "<b>profile</b>: a <b>habit</b>, which is a recurring individual activity, and a <b>routine</b>, "
    "which is a recurring <i>sequence</i> of activities. Both are found by clustering rather than "
    "written by hand, and both are retrievable as first-class nodes alongside the raw activities. The "
    "ablation axis of this study is exactly which of those layers the agent is allowed to search."))

story.append(para("How habits and routines are discovered", "h2"))
story.append(para(
    "Each activity is embedded to a unit semantic vector and then given a time of day: the unit vector "
    "is concatenated with the sine and cosine of its start and end clock angles, scaled by a temporal "
    "weight, and renormalised. Clock time therefore enters as a <b>cyclical</b> coordinate, so 23:50 "
    "and 00:10 are close rather than a day apart. <b>Habits</b> are DBSCAN clusters over those vectors "
    "under cosine distance. <b>Routines</b> work one level up: every contiguous same-day subsequence "
    "of length two and above becomes a candidate, candidates are compared by <b>dynamic time "
    "warping</b>, and DBSCAN runs on the precomputed DTW distance matrix. Clustering is done per "
    "participant, so no profile can mix two people."))

story.append(callout(
    "The two-day rule is what makes a profile a profile",
    "A cluster is promoted to a habit or a routine only if its members span at least "
    "<b>two distinct days</b>. Without that rule DBSCAN density comes from overlapping stretches "
    "inside a single long recording, and the result is a cluster that describes one afternoon rather "
    "than a pattern. The same rule is re-applied at retrieval time against only the <i>visible</i> "
    "members, so a profile that depends on the future is withheld entirely rather than shown with its "
    "evidence silently trimmed."))

story.append(para(
    "Each surviving cluster is then summarised: an LLM writes a short label and description from up to "
    "40 representative members, sampled round-robin across days so one long recording cannot dominate "
    "the summary. Alongside the prose the profile carries computed statistics &mdash; typical start and "
    "end time by circular mean, median duration, and weekday counts &mdash; and the summary text is "
    "itself embedded, so profiles are semantically searchable in their own right."))

prow = [
    ["embedding model", "qwen3-embedding-8b, 4096 dimensions, unit-normalised"],
    ["temporal weight", "0.5 on the four cyclical clock coordinates (4100-dim activity vector)"],
    ["habit clustering", "DBSCAN, cosine metric, eps 0.13, min_samples 5"],
    ["routine clustering", "DBSCAN on precomputed DTW distances, eps 0.16, min_samples 5"],
    ["routine candidates", "contiguous same-day subsequences, length 2 to 5"],
    ["profile promotion", "at least 2 distinct days among the cluster members"],
    ["summary model", "qwen4-max, up to 40 members sampled round-robin by day"],
]
story.append(table(["construction parameter", "value"], prow, [38 * mm, 127 * mm],
                   note="Stored in each snapshot database under the discovery setting, so a snapshot "
                        "can always be matched to the parameters that produced it."))

story.append(para("What the agent can call", "h2"))
story.append(para(
    "The agent is a LangGraph tool-calling loop. Ablating a channel removes its tools <i>and</i> the "
    "matching lines of the system prompt, so an ablated agent is never told about a capability it does "
    "not have:"))

trow = [
    ["search_activities", "activity", "semantic search over individual activities"],
    ["search_habits", "habit", "semantic search over habit profiles"],
    ["search_routines", "routine", "semantic search over routine profiles"],
    ["inspect_node", "any present", "open one node; for a profile, list its supporting activities and, "
                                    "for a routine, their positions in the sequence"],
    ["follow_activities", "activity", "step to what happened immediately before or after an activity "
                                      "&mdash; the only edge-traversal tool, which the next "
                                      "configuration isolates"],
]
story.append(table(["tool", "channel", "what it does"], trow, [34 * mm, 22 * mm, 109 * mm]))

story.append(para("The benchmark and the cutoff", "h2"))
story.append(para(
    f"EgoMemReason asks {qn} multiple-choice questions over {len(PARTS)} EgoLife participants "
    f"({', '.join(PARTS)}), in {len(DATA['by_query_type'])} question types: "
    + ", ".join(f"{k} ({v})" for k, v in DATA["by_query_type"].items())
    + ". Every question carries a <b>query time</b> such as DAY7, 19:00:00, and the agent may only see "
      "what existed before it. Two mechanisms enforce that. First, each question is routed to the "
      "narrowest cumulative snapshot that does not exceed its query day &mdash; "
    f"{len(SNAPS)} snapshots were built, {SNAPS[0]} through {SNAPS[-1]}, so a DAY3 question is answered "
    "against a graph constructed from days 1 to 3 that has never seen day 4. Second, a time-bounded "
    "retriever filters every search, inspection and follow step against the exact clock cutoff, so even "
    "inside the right snapshot a later activity on the same day stays invisible. A follow chain stops at "
    "the first invisible node rather than stepping over it."))

# ---------------------------------------------------------------- headline finding
story.append(para("The finding that governs how this matrix can be read", "h1"))

sig = {ab: vsfull[ab]["rate"] * 100 for ab in ABL if ab != "full"}
noise = {ab: det[ab]["flip_rate"] * 100 for ab in ABL}
story.append(para(
    "Two quantities can be measured without gold labels: how often an ablation answers differently "
    "from <b>full</b>, and how often an <b>identical</b> configuration answers differently from itself "
    "when re-run. The first is the ablation effect. The second is noise. They are the same size."))


def draw_sn(ax):
    x = list(range(len(sig)))
    labels = list(sig)
    ax.bar([i - 0.19 for i in x], [sig[a] for a in labels], width=0.37,
           color=PALETTE[0], label="differs from full (effect)")
    ax.bar([i + 0.19 for i in x], [(noise[a] + noise["full"]) / 2 for a in labels], width=0.37,
           color="#b9c0c9", label="same config re-run (noise)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("% of 500 questions")
    ax.set_ylim(0, 34)
    ax.legend(fontsize=6.8, frameon=False, loc="upper right", ncol=2)
    ax.grid(axis="y", color="#e8ebee", linewidth=0.6)
    ax.set_axisbelow(True)


story.append(chart("signal_noise", draw_sn, height=55))
story.append(Spacer(1, 2))

sn_rows = []
for ab in ABL:
    if ab == "full":
        continue
    n = (noise[ab] + noise["full"]) / 2
    sn_rows.append([LABEL[ab],
                    f"{vsfull[ab]['differs_from_full']}/500",
                    f"{sig[ab]:.1f}%",
                    f"{n:.1f}%",
                    f"<b>{sig[ab]/n:.2f}</b>"])
story.append(table(["config", "answers differing from full", "effect", "noise floor", "effect / noise"],
                   sn_rows, [24 * mm, 44 * mm, 24 * mm, 26 * mm, 28 * mm],
                   align_right=[1, 2, 3, 4],
                   note="Noise floor is the mean per-question flip rate of the two identical limit-20 replicates "
                        "for that configuration and for full."))

story.append(callout(
    "Consequence",
    "Every effect/noise ratio is <b>below 1.0</b> (0.88&ndash;0.96). Deleting an entire retrieval channel "
    "changes the answer on <i>fewer</i> questions than simply running the same configuration twice does. "
    "Per-question answer agreement is therefore unusable as an ablation instrument here, and any "
    "aggregate difference smaller than roughly 4 points should be treated as indistinguishable from noise. "
    "This does not say the channels are useless &mdash; it says this measurement cannot see them, and "
    "labelled accuracy is required to settle the question.", WARN))

# ---------------------------------------------------------------- validity
story.append(para("Temporal isolation: can a question see its own future?", "h1"))
story.append(para(
    "This is the correctness property the whole snapshot design exists to guarantee: a question asked at "
    f"DAY<i>d</i>, <i>t</i> must never retrieve anything recorded after that moment. Three independent checks "
    f"ran over every answered question in all completed runs &mdash; {leak['questions']:,} question instances "
    f"and {leak['ref_activity'] + leak['ref_habit'] + leak['ref_routine']:,} retrieved references."))

story.append(table(
    ["check", "scope", "violations"],
    [["Retrieved activity started before cutoff", f"{leak['ref_activity']:,} activity references", "<b>0</b>"],
     ["Retrieved habit has at least 2 distinct visible days", f"{leak['ref_habit']:,} habit references", "<b>0</b>"],
     ["Retrieved routine has at least 2 distinct visible days", f"{leak['ref_routine']:,} routine references", "<b>0</b>"],
     ["Snapshot container holds no later day", f"{leak['questions']:,} questions",
      f"<font color='#9c5410'><b>{leak['snapshot_container_flags']}</b></font>"],
     ["of those, any later-day record actually retrieved", f"{leak['snapshot_container_flags']} flagged DAY1 questions", "<b>0</b>"]],
    [78 * mm, 54 * mm, 28 * mm], align_right=[2], highlight_rows=(4,),
    note=f"The {leak['snapshot_container_flags']} flags are structural, not leaks: no day1-1 snapshot exists, so a DAY1 question is served by "
         "the day1-2 container, whose database physically holds day 2. The run-time filter removed all of it — "
         "zero day-2 records reached any DAY1 question."))

story.append(para("The one real residual: profile summary wording", "h2"))
pct = 100 * leak["profile_text_post_cutoff"] / leak["profile_refs_shown"]
story.append(para(
    f"Habit and routine nodes carry a natural-language label written once at build time from the whole "
    f"cluster. Membership counts are recomputed from visible members at query time, but that prose is not "
    f"regenerated. Of {leak['profile_refs_shown']:,} profile references shown to the agent, "
    f"<b>{leak['profile_text_post_cutoff']:,} ({pct:.1f}%)</b> had wording informed by "
    f"{leak['post_cutoff_members']:,} member activities that lie after the question's cutoff."))
story.append(para(
    f"<b>All {leak['profile_text_same_day']:,} of these are same-day</b> &mdash; not one draws on a later day. "
    "The bound this puts on the leak is therefore tight: it can sharpen how a pattern is phrased using "
    "later-in-the-same-day evidence, but it cannot reveal a future day and cannot invent a pattern that was "
    "not already observable from at least two earlier days. It should be declared as a limitation; "
    "regenerating profile text per cutoff would remove it at the cost of rebuilding every snapshot."))

# ---------------------------------------------------------------- construction cost
story.append(para("Memory construction cost", "h1"))
story.append(para(
    f"Six cumulative snapshots were built, day1-2 through day1-7, each the graph as it stood at the end of "
    f"that day. Total construction: <b>{ctot['total_tokens']:,} tokens</b>, "
    f"<b>{ctot['wall_seconds']/60:.0f} min wall</b> ({ctot['cpu_seconds']/60:.0f} min CPU), peak "
    f"{ctot['peak_rss_mb']:.0f} MB RSS, {ctot['embedding_documents']:,} embedding documents."))

crows = []
prev_mb = 0
for k, v in con.items():
    delta = v["storage_total_mb"] - prev_mb
    prev_mb = v["storage_total_mb"]
    crows.append([k, v["activities"], f"{v['subsequences']:,}", v["habits"], v["routines"],
                  f"{v['wall_seconds']/60:.1f}", f"{v['total_tokens']:,}",
                  f"{v['storage_total_mb']:.1f}", f"+{delta:.1f}"])
story.append(table(["snapshot", "activities", "subseq.", "habits", "routines", "build min",
                    "tokens", "total MB", "added MB"],
                   crows, [19 * mm, 20 * mm, 18 * mm, 16 * mm, 18 * mm, 18 * mm, 20 * mm, 18 * mm, 15 * mm],
                   align_right=[1, 2, 3, 4, 5, 6, 7, 8]))


def draw_storage(ax):
    days = [con[k]["last_day"] for k in SNAPS]
    db = [con[k]["db_bytes"] / 1e6 for k in SNAPS]
    act = [con[k]["index_activity_bytes"] / 1e6 for k in SNAPS]
    prof = [(con[k]["index_habit_bytes"] + con[k]["index_routine_bytes"]) / 1e6 for k in SNAPS]
    ax.stackplot(days, db, act, prof, colors=[PALETTE[0], "#7fa8bd", "#d8a24a"],
                 labels=["database", "activity index", "habit + routine index"], edgecolor="white", linewidth=0.5)
    ax.set_xlabel("day covered")
    ax.set_ylabel("MB")
    ax.legend(fontsize=6.8, frameon=False, loc="upper left")
    ax.grid(axis="y", color="#e8ebee", linewidth=0.6)
    ax.set_axisbelow(True)


story.append(chart("storage", draw_storage, height=52))

p7 = con[SNAPS[-1]]
prof_mb = (p7["index_habit_bytes"] + p7["index_routine_bytes"]) / 1e6
story.append(para(
    f"Storage grows close to linearly in days, about 13&ndash;16 MB per day, reaching "
    f"<b>{p7['storage_total_mb']:.1f} MB</b> at day1-7. The split matters for the thesis argument: the "
    f"database and the activity index account for essentially all of it, while the habit and routine "
    f"indexes together are <b>{prof_mb:.2f} MB, {100*prof_mb/p7['storage_total_mb']:.1f}% of total</b>. "
    f"The abstraction layer that distinguishes this system is close to free in storage terms &mdash; "
    f"{p7['habits']} habits and {p7['routines']} routines distilled from {p7['activities']:,} activities and "
    f"{p7['subsequences']:,} candidate subsequences. Build time, by contrast, is superlinear in CPU "
    f"({con[SNAPS[0]]['cpu_seconds']:.0f} s at day1-2 to {p7['cpu_seconds']:.0f} s at day1-7), since "
    f"clustering compares all subsequence pairs."))

# ---------------------------------------------------------------- query cost
story.append(para("Query-time cost per configuration", "h1"))
story.append(para(
    "Averaged over the two limit-20 replicates, so each row is 1,000 questions."))

qrows = []
for ab in ABL:
    rs = at(ab, 20)
    g = lambda k: statistics.mean(r[k] for r in rs)
    qrows.append([LABEL[ab], f"{g('tools'):.2f}", f"{g('nodes'):.1f}",
                  f"{g('in_tok_q'):,.0f}", f"{g('out_tok_q'):,.0f}",
                  f"{g('lat_median'):.1f}", f"{g('total_tok')/1e6:.2f}M"])
story.append(table(["config", "tool calls / q", "nodes / q", "input tok / q", "output tok / q",
                    "median s / q", "tokens / run"],
                   qrows, [24 * mm, 25 * mm, 21 * mm, 25 * mm, 26 * mm, 23 * mm, 24 * mm],
                   align_right=[1, 2, 3, 4, 5, 6],
                   note="Each run is 500 questions at 6-way concurrency. Cached input is a large share of the "
                        f"total: {tot['cached_tokens']/tot['input_tokens']*100:.0f}% of all input tokens across the matrix were cache reads."))

story.append(para(
    "The cheap configurations are barely cheaper. Going from <b>full</b> to <b>activity</b>-only removes two "
    "whole retrieval channels yet saves only "
    f"{100*(1-statistics.mean(r['in_tok_q'] for r in at('activity',20))/statistics.mean(r['in_tok_q'] for r in at('full',20))):.0f}% "
    "of input tokens per question, because the agent spends a near-constant "
    f"{statistics.mean(statistics.mean(r['tools'] for r in at(a,20)) for a in ABL):.1f} tool calls regardless "
    "of which tools exist &mdash; when the profile channels are gone it simply issues more activity searches. "
    "Cost here is driven by agent persistence, not by the size of the retrievable store."))

story.append(para("Which channel the agent opens with", "h2"))
story.append(para(
    "The first tool call of each question says which layer the agent treats as its default entry point. "
    "Pooled over both limit-20 replicates, so 1,000 questions per row:"))

CHAN_OF = {"search_activities": "activity", "search_habits": "habit", "search_routines": "routine"}
frows = []
for ab in ABL:
    agg = Counter()
    for r in at(ab, 20):
        agg.update(runs[r["run"]]["first_tool"])
    n = sum(agg.values())
    present = runs[f"{ab}_steps20_rep1"]["channels"]
    cells = [LABEL[ab], f"{n:,}"]
    for tool, chan in CHAN_OF.items():
        cells.append(f"{100 * agg.get(tool, 0) / n:.0f}%" if chan in present
                     else "<font color='#9aa3ad'>n/a</font>")
    frows.append(cells)
story.append(table(["config", "questions", "opens on activities", "on habits", "on routines"],
                   frows, [24 * mm, 22 * mm, 40 * mm, 27 * mm, 30 * mm], align_right=[1, 2, 3, 4],
                   note="Share of that configuration's questions; n/a means the channel was ablated away. "
                        "A small residual opens with no tool call at all, where the agent answered or "
                        "declined immediately."))

fullft = Counter()
for r in at("full", 20):
    fullft.update(runs[r["run"]]["first_tool"])
nf = sum(fullft.values())
prof_first = fullft["search_habits"] + fullft["search_routines"]
story.append(para(
    f"The profile channels are genuinely exercised &mdash; {100 * prof_first / nf:.0f}% of questions in "
    "<b>full</b> open at the abstraction layer rather than at raw activities &mdash; but "
    "<b>activities remain the default by a wide margin</b>. Habits are reached for roughly "
    f"{fullft['search_habits'] / max(fullft['search_routines'], 1):.0f} times as often as routines, which "
    "matches the graphs themselves: routines are the scarcer node type at every snapshot "
    f"({con[SNAPS[-1]]['routines']} routines against {con[SNAPS[-1]]['habits']} habits at {SNAPS[-1]}). "
    "This is a statement about where the agent looks first, not about which channel yields better "
    "answers; that question needs labels."))

# ---------------------------------------------------------------- query types
story.append(para("Behaviour by question type", "h1"))
qt = DATA["by_query_type_detail"]
qtrows = [[k, v["n"], f"{v['tools_mean']:.2f}", f"{v['nodes_mean']:.1f}", f"{v['lat_median']:.1f}"]
          for k, v in qt.items()]
story.append(table(["question type", "n", "tool calls", "nodes", "median s"],
                   qtrows, [58 * mm, 14 * mm, 24 * mm, 20 * mm, 22 * mm], align_right=[1, 2, 3, 4],
                   note="From full at limit 20, replicate 1. Event Ordering is the most expensive type by a wide margin at "
                        f"{qt['Event Ordering']['lat_median']:.0f} s median, "
                        f"{qt['Event Ordering']['lat_median']/qt['Activity Pattern']['lat_median']:.1f}× the cheapest."))

story.append(para("Snapshot usage", "h2"))
bs = DATA["by_snapshot"]
story.append(para(
    "Questions are not evenly distributed across days, which matters when reading any per-day result: "
    + ", ".join(f"<b>{k}</b> {v}" for k, v in bs.items())
    + f". {100*bs['day1-7']/sum(bs.values()):.0f}% of questions fall on the final, largest snapshot."))

# ---------------------------------------------------------------- reproducibility
story.append(para("Reproducibility at temperature 0", "h1"))
story.append(para(
    "The limit-20 replicate pair was run with identical configuration, identical snapshots and "
    "<font face='Courier'>temperature=0</font>. It is not reproducible."))

drows = []
for ab in ABL:
    d = det[ab]
    ie = d["identical_evidence"]
    fg = d["flip_rate_given_identical_evidence"]
    drows.append([LABEL[ab], f"{d['flips']}/{d['n']}", f"{d['flip_rate']*100:.1f}%",
                  f"{d['distribution_tvd']*100:.1f}%", f"{ie}/{d['n']}",
                  f"{fg*100:.0f}%" if fg is not None else "—"])
story.append(table(["config", "answers flipped", "flip rate", "distribution shift",
                    "identical evidence", "flipped anyway"],
                   drows, [22 * mm, 25 * mm, 20 * mm, 28 * mm, 28 * mm, 24 * mm],
                   align_right=[1, 2, 3, 4, 5],
                   note="Distribution shift is total variation distance between the two runs' answer-letter "
                        "distributions. “Identical evidence” counts questions where both runs retrieved "
                        "exactly the same node set."))


def draw_det(ax):
    x = list(range(len(ABL)))
    ax.bar([i - 0.19 for i in x], [det[a]["flip_rate"] * 100 for a in ABL], width=0.37,
           color=PALETTE[3], label="per-question flip rate")
    ax.bar([i + 0.19 for i in x], [det[a]["distribution_tvd"] * 100 for a in ABL], width=0.37,
           color="#c9b2bf", label="aggregate distribution shift")
    ax.set_xticks(x)
    ax.set_xticklabels([LABEL[a] for a in ABL])
    ax.set_ylabel("%")
    ax.set_ylim(0, 32)
    ax.legend(fontsize=6.8, frameon=False, loc="upper right", ncol=2)
    ax.grid(axis="y", color="#e8ebee", linewidth=0.6)
    ax.set_axisbelow(True)


story.append(chart("determinism", draw_det, height=52))

story.append(para(
    "Two separate mechanisms are visible here. First, retrieval barely repeats: only "
    f"{min(det[a]['identical_evidence'] for a in ABL)}&ndash;{max(det[a]['identical_evidence'] for a in ABL)} "
    "of 500 questions retrieved exactly the same evidence twice, because the agent's tool arguments differ "
    "slightly and semantic search returns a different neighbourhood. Second, the model is not deterministic "
    "even on fixed input: among the questions where evidence <i>was</i> identical, "
    f"{min(d['flip_rate_given_identical_evidence'] for d in det.values() if d['flip_rate_given_identical_evidence'] is not None)*100:.0f}&ndash;"
    f"{max(d['flip_rate_given_identical_evidence'] for d in det.values() if d['flip_rate_given_identical_evidence'] is not None)*100:.0f}% "
    "still flipped. <font face='Courier'>temperature=0</font> on a hosted endpoint is not a determinism guarantee."))

story.append(callout(
    "How to report results from this matrix",
    "Aggregate distributions are stable to within 3&ndash;5 points even though a quarter of individual answers "
    "move, so aggregate tables are reportable. Single-question case studies are not: a question that answers "
    "correctly in one run may answer differently in the next at the same settings. Any comparison between two "
    "configurations needs replicates, and gaps under about 4 points need many more than two."))

# ---------------------------------------------------------------- step limit
story.append(para("Agent step-limit sensitivity", "h1"))
story.append(para(
    "<font face='Courier'>--max-steps</font> is LangGraph's <font face='Courier'>recursion_limit</font> and "
    "bounds supersteps, not tool calls. All four limits, every configuration:"))

LIMITS = sorted({int(x) for ab in ABL for x in steps[ab]})
srows = []
for ab in ABL:
    base = at(ab, 20)
    b_tok = statistics.mean(r["total_tok"] for r in base) if base else None
    for lim in LIMITS:
        rs = at(ab, lim)
        if not rs:
            continue
        g = lambda k: statistics.mean(r[k] for r in rs)
        dtok = "baseline" if lim == 20 else (
            f"{100 * (g('total_tok') / b_tok - 1):+.1f}%" if b_tok else "-")
        hit = g("limit_reached")
        hit_cell = f"<b>{hit:.0f}</b>" if hit else "0"
        srows.append([LABEL[ab], lim, f"{len(rs)}x", hit_cell, f"{g('tools'):.2f}",
                      f"{g('nodes'):.1f}", f"{g('total_tok') / 1e6:.2f}M", dtok,
                      f"{g('lat_median'):.1f}"])

story.extend(table(
    ["config", "steps", "runs", "limit hit", "tool calls", "nodes", "tokens", "vs 20", "median s"],
    srows, [20 * mm, 13 * mm, 13 * mm, 18 * mm, 20 * mm, 16 * mm, 19 * mm, 19 * mm, 18 * mm],
    align_right=[1, 2, 3, 4, 5, 6, 7, 8],
    note="Limit 20 is the mean of two replicates; the other limits are single runs. "
         "\u201cLimit hit\u201d is the number of the 500 questions that exhausted the step budget "
         "and fell back to a forced answer.", split=True))

hits = {lim: [r["limit_reached"] for ab in ABL for r in at(ab, lim)] for lim in LIMITS}
tools = {lim: statistics.mean(r["tools"] for ab in ABL for r in at(ab, lim)) for lim in LIMITS}
nodes = {lim: statistics.mean(r["nodes"] for ab in ABL for r in at(ab, lim)) for lim in LIMITS}
tok = {lim: statistics.mean(r["total_tok"] for ab in ABL for r in at(ab, lim)) for lim in LIMITS}

story.append(para(
    "The budget is non-binding at 15 and above, bites at 10, and dominates at 5. The number of "
    "questions per 500 that exhausted it: "
    + "; ".join(f"<b>limit {lim}</b> {min(hits[lim]):.0f}&ndash;{max(hits[lim]):.0f}" for lim in LIMITS)
    + ". Limit 15 and limit 20 are therefore the same setting behaviourally, and the useful "
      "comparisons are 20 against 10 and 20 against 5."))

story.append(callout(
    "The two low limits fail in different ways, and the difference matters",
    f"At <b>limit 10</b> the agent still gathers the same evidence: mean tool calls "
    f"{tools[10]:.2f} against {tools[20]:.2f} at limit 20, and mean retrieved nodes {nodes[10]:.1f} "
    f"against {nodes[20]:.1f}. The budget is not truncating the search, only cutting off the final "
    f"reasoning turn, which is why every limit hit converts into exactly one forced answer. "
    f"At <b>limit 5</b> that is no longer true: tool calls fall to {tools[5]:.2f} "
    f"({100*(tools[5]/tools[20]-1):+.0f}%) and retrieved nodes to {nodes[5]:.1f} "
    f"({100*(nodes[5]/nodes[20]-1):+.0f}%). The search itself is cut short, and "
    f"{min(hits[5]):.0f}&ndash;{max(hits[5]):.0f} of every 500 questions &mdash; "
    f"{100*statistics.mean(hits[5])/500:.0f}% &mdash; are answered from the fallback path on "
    f"partial evidence. Limit 5 is a floor condition, not a cheaper operating point."))

story.append(para(
    f"Cost falls steeply but so does the work done: mean tokens per run are "
    + ", ".join(f"{tok[lim]/1e6:.2f}M at limit {lim}" for lim in LIMITS)
    + f", so limit 5 costs {100*(1-tok[5]/tok[20]):.0f}% less than limit 20 while leaving almost "
      "every question dependent on the degraded answer path. Limit 10 is the only genuine trade: "
      f"{100*(1-tok[10]/tok[20]):.0f}% fewer tokens with the evidence intact and "
      f"{100*statistics.mean(hits[10])/500:.0f}% of questions degraded."))

story.append(para(
    "Because <font face='Courier'>limit_reached</font> was zero across all 5,000 limit-20 questions, "
    "<b>raising the ceiling above 20 cannot change behaviour</b>: no question's trajectory was being "
    "clipped. A limit-30 sweep was considered and dropped on that evidence; the informative direction "
    "was downward, and the curve is now closed at both ends."))

story.append(para(
    "One caution on latency: the two limit-20 replicates of the same configuration differ from each other "
    f"by up to {max(abs(at(a,20)[0]['lat_median']-at(a,20)[1]['lat_median']) for a in ABL):.1f} s in median "
    "latency, so wall-clock comparisons across sweeps run at different times are confounded by API-side "
    "load. The latency column above should be read as indicative only; token counts are the stable cost "
    "measure."))

# ---------------------------------------------------------------- instrumentation
story.append(para("Instrumentation: what every run records", "h1"))
story.append(para(
    "Each run writes a per-question record and a run-level summary, and logs both to MLflow, so every "
    "number in this report can be traced back to the individual questions that produced it."))

story.append(para("Per question", "h2"))
irow = [
    ["identity", "example_id, p_id, query_type, identity, query_time, snapshot"],
    ["configuration", "ablation, chat_model; the MLflow run id carries the rest"],
    ["agent trace", "tool_sequence, tool_call_count, tool_calls with their arguments"],
    ["retrieval", "retrieved_node_ids, retrieved_content, and the evidence cited in the answer"],
    ["outcome", "predicted_answer, correct_answer (null throughout), raw_response"],
    ["degradation", "limit_reached, forced_answer"],
    ["cost", "seconds, and input, output and cached tokens"],
]
story.append(table(["group", "fields in answers.jsonl"], irow, [30 * mm, 135 * mm],
                   note="One JSON object per question, 500 per run."))

story.append(para("Per run and per snapshot build", "h2"))
story.append(para(
    "<font face='Courier'>run_summary.json</font> holds the full configuration &mdash; channels, follow "
    "edges, model and provider, step limit, workers, repeat index, snapshot directory, annotation file "
    "&mdash; together with 20 metrics: answer and fallback counts, latency mean, median and max, mean "
    "tool calls and retrieved nodes, tokens per question and per run, wall and CPU seconds, and peak "
    "resident memory. The same file records the question breakdown by type, by snapshot and by first "
    "tool. All of it is mirrored to MLflow as tags, params and metrics, with the summary and the "
    "per-question files attached as artifacts."))
story.append(para(
    "Snapshot construction is logged on the same footing as querying: wall and CPU seconds, peak "
    "resident memory, LLM input, output and cached tokens, embedded documents and characters, and the "
    "storage footprint split into database, activity index, habit index and routine index bytes. That "
    "is what makes the construction-cost section above measured rather than estimated."))

# ---------------------------------------------------------------- limitations
story.append(para("Limitations", "h1"))
lim = [
    ("No accuracy, anywhere in this matrix", "The public annotations carry no gold answers, so this "
     "report measures cost, behaviour and validity only. The decisive experiment &mdash; whether habit "
     "and routine channels improve answers &mdash; is unrun and needs leaderboard submission."),
    ("The ablation instrument is noise-dominated", "Effect/noise is 0.88&ndash;0.96 on per-question "
     "answer agreement. Even with labels, two replicates per cell will not resolve gaps under ~4 points."),
    ("Profile summary wording is not cutoff-regenerated", f"{pct:.0f}% of profile references carry prose "
     "informed by same-day post-cutoff activities. Bounded to same-day, never a later day, but present."),
    ("DAY1 questions have no true day1-1 snapshot", "They are served by the day1-2 container and "
     "protected only by the run-time filter. The filter was verified to hold on every flagged instance, but the "
     "defence is one layer rather than two."),
    ("Single model, single dataset", "qwen4-max only, EgoLife/EgoMemReason only, 6-way concurrency. "
     "Nothing here separates properties of the graph from properties of this model."),
    ("Snapshot question counts are unbalanced", f"{100*bs['day1-7']/sum(bs.values()):.0f}% of questions "
     "land on day1-7, so per-snapshot comparisons rest on as few as 37 questions at day1-2."),
]
for h, b in lim:
    story.append(para(f"<b>{h}.</b> {b}"))

story.append(para("What to do next, in order of value", "h1"))
nxt = [
    "Submit the completed runs to the EgoMemReason leaderboard. Everything interesting is gated behind labels.",
    "Treat limit 20 (or 15) as the operating point. Limit 10 is the only defensible saving; "
    "limit 5 degrades 95% of questions and is a floor condition, not a configuration.",
    "If labels arrive, add replicates before trusting any gap under 4 points; the noise floor here is ~25% "
    "per-question and ~4% aggregate.",
    "Optionally regenerate profile text per cutoff and re-run the affected questions to close the one "
    "residual leak, or declare it as a stated limitation.",
]
for i, n in enumerate(nxt, 1):
    story.append(para(f"<b>{i}.</b> {n}"))

# ---------------------------------------------------------------- appendix
story.append(para("Appendix: reproducing this", "h1"))
cfg = runs["full_steps20_rep1"]
story.append(table(
    ["item", "value"],
    [["model", f"{cfg['ablation'] and runs['full_steps20_rep1'].get('chat_model', 'qwen4-max')} via OpenAI-compatible endpoint, temperature 0, max_retries 5"],
     ["snapshots", f"{len(SNAPS)} cumulative: {', '.join(SNAPS)}"],
     ["questions per run", "500 (annotations_public.jsonl)"],
     ["concurrency", "6 workers (account request limit)"],
     ["driver", "scripts/run_ablation_matrix.sh &lt;repeat&gt; [ablation ...]"],
     ["orchestrator", "scripts/finish_matrix.sh"],
     ["run directories", "&lt;config&gt;_steps&lt;NN&gt;_rep&lt;N&gt;, e.g. full_steps10_rep1 "
                           "= full retrieval at --max-steps 10, first replicate"],
     ["tracking", "MLflow, experiment egomemreason_ablation, sqlite:///mlflow.db, artifacts ./mlartifacts"],
     ["per-run outputs", "answers.jsonl, questions.csv, run_summary.json, submission.json"],
     ["authoritative step limit", "run_summary.json -&gt; configuration.max_steps"]],
    [38 * mm, 127 * mm]))

rrows = []
unmetered = []
for r in sorted(runs.values(), key=lambda r: (ABL.index(r["ablation"]), r["max_steps"], r["repeat"])):
    # A run whose summary was regenerated by a separate finalize process reports that process's
    # wall, CPU and RSS instead of its own. Per-question latency survives, so estimate from it.
    lost = r["wall"] < 600
    if lost:
        unmetered.append(r)
        wall = f"~{r['lat_mean'] * r['questions'] / 6 / 3600:.2f}*"
        rss = "n/r"
    else:
        wall, rss = f"{r['wall'] / 3600:.2f}", f"{r['rss']:.0f}"
    rrows.append([LABEL[r["ablation"]], r["max_steps"], f"{r['answered']}/{r['questions']}",
                  f"{r['limit_reached']}", f"{r['tools']:.2f}", f"{r['nodes']:.1f}",
                  f"{r['total_tok'] / 1e6:.2f}M", f"{r['lat_median']:.1f}", wall, rss])
story.append(KeepTogether([para("Appendix: every run in the matrix", "h2"),
                 table(["config", "steps", "answered", "limit hit", "tools/q", "nodes/q", "tokens",
                    "median s", "wall h", "peak MB"],
                   rrows, [20 * mm, 13 * mm, 20 * mm, 17 * mm, 16 * mm, 17 * mm, 18 * mm, 17 * mm,
                           14 * mm, 15 * mm],
                   align_right=[1, 2, 3, 4, 5, 6, 7, 8, 9],
                   note="Every run in the matrix, 500 questions each. Unanswered questions are parse "
                        "failures or recorded API errors, not skipped questions. * marks a run whose "
                        "summary was written by a separate finalize process, which recorded its own "
                        "wall, CPU and memory rather than the run's; the questions themselves ran "
                        "normally, so wall time there is estimated from per-question latency and "
                        "peak memory is not recoverable (n/r).")]))

_lost_h = sum(r["lat_mean"] * r["questions"] / 6 / 3600 for r in unmetered)
story.append(para(
    f"Measured spend across the {complete} completed runs: {tot['input_tokens']/1e6:.1f}M input "
    f"({tot['cached_tokens']/1e6:.1f}M of it cache reads), {tot['output_tokens']/1e6:.1f}M output, "
    f"{tot['total_tokens']/1e6:.1f}M total, plus {ctot['total_tokens']:,} tokens to build the snapshots. "
    f"Peak resident memory {tot['peak_rss_mb']:.0f} MB per run. Token counts are complete for every run; "
    f"the {tot['wall_hours']:.1f} h wall and {tot['cpu_hours']:.1f} h CPU totals quoted at the top of "
    f"this report exclude the {len(unmetered)} unmetered runs marked above, which add roughly "
    f"{_lost_h:.1f} h of wall time.", "small"))

story.append(para(
    "Directory names carry the configuration: <font face='Courier'>&lt;config&gt;_steps&lt;NN&gt;_rep&lt;N&gt;"
    "</font>, so the step limit is readable without a lookup table and a re-run at a different limit "
    "cannot land in an existing directory. These runs were produced under an older scheme that indexed "
    "sweeps by a repeat number (run1 and run2 at 20, run4 at 10, run15 at 15, run5 at 5) and were "
    "renamed from their own run_summary.json; runs.json records the old name of each.", "small"))


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(MUTED)
    canvas.drawString(22 * mm, 12 * mm, "Routine Graph · EgoMemReason ablation matrix · " + TODAY_SHORT)
    canvas.drawRightString(188 * mm, 12 * mm, f"{doc.page}")
    canvas.setStrokeColor(RULE)
    canvas.setLineWidth(0.5)
    canvas.line(22 * mm, 16 * mm, 188 * mm, 16 * mm)
    canvas.restoreState()


doc = SimpleDocTemplate(str(OUT), pagesize=A4,
                        leftMargin=22 * mm, rightMargin=22 * mm,
                        topMargin=20 * mm, bottomMargin=22 * mm,
                        title="Routine Graph on EgoMemReason - ablation report",
                        author="Routine Graph")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print("wrote", OUT.resolve())
