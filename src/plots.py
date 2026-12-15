"""Charts and a one-page "Wrapped" poster (run src/parse.py first).

Usage:
    python src/plots.py            # every parsed chat -> PNGs in output/<chat-name>/
    python src/plots.py viagem     # only chats whose folder name contains "viagem"
    python src/plots.py --anon     # names replaced by "Member 01"...
"""
from __future__ import annotations

import sys
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch

import metrics as M

# ----------------------------------------------------------------------------- style
SURFACE = "#ffffff"
CARD = "#f4f6f9"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
ACCENT = "#257de0"        # categorical slot 1 / sequential 450
ACCENT_DARK = "#1b64be"   # sequential 550
ACCENT_LIGHT = "#b6d5f8"  # sequential 150
BLUES = LinearSegmentedColormap.from_list("blues", [
    "#f2f7fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

plt.rcParams.update({
    "font.family": ["Segoe UI", "Segoe UI Emoji", "Segoe UI Symbol", "Cambria", "DejaVu Sans"],
    "font.size": 11,
    "text.color": TEXT,
    "axes.labelcolor": TEXT_2,
    "axes.edgecolor": GRID,
    "axes.linewidth": 0.8,
    "axes.facecolor": SURFACE,
    "figure.facecolor": SURFACE,
    "xtick.color": TEXT_2,
    "ytick.color": TEXT_2,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 14,
    "axes.titleweight": "semibold",
    "axes.titlelocation": "left",
    "axes.titlepad": 12,
    "savefig.dpi": 150,
})
warnings.filterwarnings("ignore", message="Glyph .* missing from")


def short(name: str, n: int = 22) -> str:
    return name if len(name) <= n else name[: n - 1].rstrip() + "…"


def compact(v: float) -> str:
    return f"{v / 1000:.1f}K" if v >= 10_000 else f"{v:,.0f}"


# ----------------------------------------------------------------------------- single charts

def plot_timeline(ax, df):
    """Daily bars for short chats; weekly or monthly bars when the chat spans a long time."""
    daily = M.daily_counts(df)
    span = len(daily)
    if span <= 150:
        counts, unit, width, avg_n, avg_label = daily, "day", 0.8, 7, "7-day average"
        peak_fmt = "%a %d %b"
    elif span <= 800:
        counts = daily.resample("W-MON", label="left", closed="left").sum()
        unit, width, avg_n, avg_label, peak_fmt = "week", 5.5, 4, "4-week average", "week of %d %b %Y"
    else:
        counts = daily.resample("MS").sum()
        unit, width, avg_n, avg_label, peak_fmt = "month", 24, 0, "", "%b %Y"
    if unit == "day" and daily.index[0].year != daily.index[-1].year:
        peak_fmt += " %Y"

    ax.bar(counts.index, counts.values, width=width, color=ACCENT_LIGHT if avg_n else ACCENT,
           linewidth=0, align="edge" if unit != "day" else "center")
    if avg_n:
        rolling = counts.rolling(avg_n, center=True, min_periods=1).mean()
        ax.plot(rolling.index, rolling.values, color=ACCENT_DARK, linewidth=2)
        ax.text(rolling.index[-1], rolling.iloc[-1], "  " + avg_label, va="center",
                fontsize=9, color=ACCENT_DARK)
    peak = counts.idxmax()
    peak_x = peak + pd.Timedelta(days=width) if unit != "day" else peak  # right edge of the bar
    ax.annotate(f"{counts.max():,} messages\n{peak:{peak_fmt}}", xy=(peak_x, counts.max()),
                xytext=(12, -6), textcoords="offset points", va="top", fontsize=10, color=TEXT)
    ax.set_title(f"Messages per {unit}")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    if span <= 400:
        ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator())
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b"))
    else:
        locator = matplotlib.dates.AutoDateLocator(maxticks=14)
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(matplotlib.dates.ConciseDateFormatter(locator))
    ax.margins(x=0.01)
    room = max(12, span * 0.09) if avg_n else width * 1.5  # space for the average's label
    ax.set_xlim(right=daily.index[-1] + pd.Timedelta(days=room))


def plot_heatmap(ax, df, fig=None):
    mat = M.hour_weekday_matrix(df)
    im = ax.imshow(mat.values, cmap=BLUES, aspect="auto", interpolation="nearest")
    ax.set_yticks(range(7), WEEKDAYS)
    ax.set_xticks(range(0, 24, 3), [f"{h:02d}h" for h in range(0, 24, 3)])
    for s in ax.spines.values():
        s.set_visible(False)
    # white gaps between cells
    ax.set_xticks(np.arange(-0.5, 24, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 7, 1), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="minor", length=0)
    w, h = np.unravel_index(mat.values.argmax(), mat.shape)
    ax.text(h, w, f"{mat.values.max():,}", ha="center", va="center", fontsize=8, color="white",
            fontweight="semibold")
    ax.set_title("When the group talks: messages by weekday and hour (darker = more)")
    if fig is not None:
        cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=8, colors=TEXT_2)


def plot_top_senders(ax, df, n=10):
    p = M.per_person(df).head(n).iloc[::-1]
    y = np.arange(len(p))
    ax.barh(y, p["messages"], color=ACCENT, height=0.62, linewidth=0)
    ax.set_yticks(y, [short(s) for s in p.index])
    for yi, (cnt, share) in enumerate(zip(p["messages"], p["share"])):
        ax.text(cnt, yi, f"  {cnt:,}  ({share:.0%})", va="center", fontsize=9, color=TEXT_2)
    ax.set_xlim(0, p["messages"].max() * 1.3)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", labelsize=10, labelcolor=TEXT)
    ax.set_title(f"Top {n} senders")


def plot_emojis(ax, df, n=15, cols=5):
    em = M.top_emojis(df, n)
    ax.set_axis_off()
    ax.set_xlim(0, cols)
    rows = int(np.ceil(len(em) / cols))
    ax.set_ylim(rows, -0.15)
    for i, (e, c) in enumerate(em.items()):
        r, col = divmod(i, cols)
        ax.text(col + 0.5, r + 0.36, e.replace("️", ""), ha="center", va="center",
                fontsize=26, family="Segoe UI Emoji", color=ACCENT_DARK)
        ax.text(col + 0.5, r + 0.82, f"{c:,}", ha="center", va="center", fontsize=9, color=TEXT_2)
    ax.set_title("Top emojis", loc="left")


def plot_reply_network(ax, df, n=15, min_messages=20):
    p = M.per_person(df)
    top = p[p["messages"] >= min_messages].head(n)
    n = len(top)
    pairs = M.reply_pairs(df)
    pairs = pairs[pairs["from"].isin(top.index) & pairs["to"].isin(top.index)]
    und = (pairs.assign(a=pairs[["from", "to"]].min(axis=1), b=pairs[["from", "to"]].max(axis=1))
                .groupby(["a", "b"])["replies"].sum().reset_index())
    # hide the faintest links (scaled to the chat's size) so the strong ones stand out
    und = und[und["replies"] >= max(3, 0.01 * und["replies"].max())] if len(und) else und
    # people on a ring, most active at the top, going clockwise
    angles = np.pi / 2 - 2 * np.pi * np.arange(len(top)) / len(top)
    pos = {s: np.array([np.cos(a), np.sin(a)]) for s, a in zip(top.index, angles)}
    wmax = und["replies"].max() if len(und) else 1
    for _, r in und.sort_values("replies").iterrows():
        t = r["replies"] / wmax
        ax.plot(*zip(pos[r["a"]], pos[r["b"]]), color=ACCENT, alpha=0.12 + 0.7 * t,
                linewidth=0.5 + 6 * t, solid_capstyle="round", zorder=1)
    sizes = 60 + 1100 * top["messages"] / top["messages"].max()
    xy = np.array([pos[s] for s in top.index])
    ax.scatter(xy[:, 0], xy[:, 1], s=sizes, color=ACCENT_DARK, edgecolor=SURFACE, linewidth=2, zorder=2)
    for s, a in zip(top.index, angles):
        r = 1.1 + 0.08 * sizes[s] / sizes.max()
        x, yv = r * np.cos(a), r * np.sin(a)
        ha = "center" if abs(np.cos(a)) < 0.2 else ("left" if np.cos(a) > 0 else "right")
        ax.text(x, yv, f"{short(s, 18)}\n{top.loc[s, 'messages']:,} msgs", ha=ha, va="center",
                fontsize=8.5, color=TEXT, linespacing=1.2)
    ax.set_aspect("equal")
    ax.set_xlim(-1.75, 1.75)
    ax.set_ylim(-1.35, 1.35)
    ax.set_axis_off()
    ax.set_title(f"Who replies to whom: top {n} senders, thicker line = more replies within 5 minutes")


# ----------------------------------------------------------------------------- poster pieces

def card(ax, x, y, w, h, color=CARD):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.025",
                                transform=ax.transAxes, fc=color, ec="none", zorder=0))


def stat_tiles(ax, df):
    o = M.overview(df)
    tiles = [
        ("Messages", compact(o["messages"]), f"{o['words']:,} words"),
        ("Per day", f"{o['avg_per_day']:.0f}", f"messages on {o['active_days']:,} of {o['days']:,} days"),
        ("People who posted", f"{o['senders']}", f"top 10% sent {o['top10pct_share']:.0%}"),
        ("Peak hour", f"{o['busiest_hour']:02d}h", f"{o['busiest_weekday']}s are busiest"),
    ]
    ax.set_axis_off()
    gap = 0.02
    w = (1 - gap * (len(tiles) - 1)) / len(tiles)
    for i, (label, value, sub) in enumerate(tiles):
        x = i * (w + gap)
        card(ax, x, 0, w, 1)
        ax.text(x + 0.025, 0.78, label, transform=ax.transAxes, fontsize=11, color=TEXT_2)
        ax.text(x + 0.025, 0.42, value, transform=ax.transAxes, fontsize=30,
                fontweight="semibold", color=TEXT, va="center")
        ax.text(x + 0.025, 0.12, sub, transform=ax.transAxes, fontsize=10, color=TEXT_2)


def awards_grid(ax, df, cols=3):
    items = M.awards(df)
    ax.set_axis_off()
    rows = int(np.ceil(len(items) / cols))
    gx, gy = 0.015, 0.03
    w = (1 - gx * (cols - 1)) / cols
    h = (1 - 0.09 - gy * (rows - 1)) / rows
    ax.text(0, 1, "Awards", transform=ax.transAxes, fontsize=14, fontweight="semibold", va="top")
    for i, (title, who, value, desc) in enumerate(items):
        r, c = divmod(i, cols)
        x = c * (w + gx)
        y = 1 - 0.09 - (r + 1) * h - r * gy
        card(ax, x, y, w, h)
        pad = 0.03
        ax.text(x + pad, y + h * 0.80, title.upper(), transform=ax.transAxes, fontsize=9,
                fontweight="semibold", color=ACCENT_DARK, va="center")
        ax.text(x + pad, y + h * 0.53, short(who, 26), transform=ax.transAxes, fontsize=14,
                fontweight="semibold", va="center")
        ax.text(x + pad, y + h * 0.22, f"{value} · {desc}", transform=ax.transAxes, fontsize=8.5,
                color=TEXT_2, va="center")


def align_title(fig, cell, fn, ax, df):
    """Draw a chart, then move its title to the left edge of its grid cell."""
    fn(ax, df)
    title = ax.get_title(loc="left")
    ax.set_title("", loc="left")
    box = cell.get_position(fig)
    fig.text(box.x0, box.y1, title, fontsize=plt.rcParams["axes.titlesize"],
             fontweight=plt.rcParams["axes.titleweight"], va="bottom")


def poster(df, path):
    o = M.overview(df)
    fig = plt.figure(figsize=(13, 25))
    gs = fig.add_gridspec(7, 2, height_ratios=[0.6, 1.05, 2.6, 2.6, 3.4, 5.0, 4.9],
                          hspace=0.36, wspace=0.12, left=0.06, right=0.95, top=0.975, bottom=0.03)

    head = fig.add_subplot(gs[0, :])
    head.set_axis_off()
    head.text(0, 0.62, "Group chat wrapped", fontsize=38, fontweight="bold", va="bottom")
    first_fmt = "%d %b" if o["first_day"].year == o["last_day"].year else "%d %b %Y"
    head.text(0, 0.08, f"{df.attrs.get('title', 'Group chat')}  ·  {o['first_day']:{first_fmt}} – {o['last_day']:%d %b %Y}  ·  "
                       f"{o['days']:,} days, {o['conversations']:,} conversations",
              fontsize=13, color=TEXT_2, va="bottom")

    stat_tiles(fig.add_subplot(gs[1, :]), df)
    plot_timeline(fig.add_subplot(gs[2, :]), df)
    plot_heatmap(fig.add_subplot(gs[3, :]), df)
    align_title(fig, gs[4, 0], plot_top_senders, fig.add_subplot(
        gs[4, 0].subgridspec(1, 2, width_ratios=[0.32, 1], wspace=0)[0, 1]), df)
    plot_emojis(fig.add_subplot(gs[4, 1]), df)
    align_title(fig, gs[5, :], plot_reply_network, fig.add_subplot(gs[5, :]), df)
    awards_grid(fig.add_subplot(gs[6, :]), df)

    fig.text(0.06, 0.012, f"{o['media']:,} media · {o['links']:,} links · {o['emojis']:,} emojis · "
                          f"{o['laughs']:,} laughs · {o['edited']:,} edited · {o['deleted']:,} deleted",
             fontsize=10, color=TEXT_2)
    fig.savefig(path)
    plt.close(fig)


def save_single(fn, path, size, **kw):
    fig, ax = plt.subplots(figsize=size, layout="constrained")
    fn(ax, **kw)
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    chats, anon = M.cli_args()
    for chat in chats:
        draw_all(M.load(chat, anonymize=anon))


def draw_all(df):
    out = df.attrs["output"]
    out.mkdir(parents=True, exist_ok=True)
    save_single(plot_timeline, out / "timeline.png", (12, 4), df=df)
    fig, ax = plt.subplots(figsize=(12, 4), layout="constrained")
    plot_heatmap(ax, df, fig)
    fig.savefig(out / "heatmap.png")
    plt.close(fig)
    save_single(plot_top_senders, out / "top_senders.png", (8, 6), df=df, n=15)
    save_single(plot_emojis, out / "emojis.png", (7, 4.5), df=df)
    save_single(plot_reply_network, out / "reply_network.png", (12, 9), df=df, n=20)
    poster(df, out / "poster.png")
    print(f"{df.attrs['title']} -> {out.relative_to(M.ROOT)}/: poster.png, timeline.png, heatmap.png, top_senders.png, emojis.png, reply_network.png")


if __name__ == "__main__":
    main()
