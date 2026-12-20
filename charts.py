"""Part C, Task 5: three charts. Each function returns a matplotlib Figure; nothing is ever saved."""
import matplotlib

matplotlib.use("Agg")  # draw in memory, without opening a window
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap

METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]
PROMISE_HOURS = 24

BLUE, QUIET_BLUE, RED = "#257de0", "#9dc8f7", "#ec4647"
TEXT, SOFT_TEXT, GRID, NEUTRAL = "#191919", "#666666", "#e4e4e4", "#efefef"


def new_chart(width, height):
    fig, ax = plt.subplots(figsize=(width, height), layout="constrained")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0, colors=SOFT_TEXT)
    ax.set_axisbelow(True)
    return fig, ax


def set_title(ax, text):
    ax.set_title(text, loc="center", fontsize=12, fontweight="bold", color=TEXT, pad=14)


def chart_city_bar(tickets):
    """Mean resolution hours of the four metro cities, slowest first."""
    closed = tickets[tickets["resolution_hours"].notna() & tickets["city"].isin(METROS)]
    means = closed.groupby("city")["resolution_hours"].mean().sort_values(ascending=False)

    fig, ax = new_chart(7, 4.5)
    colours = [BLUE] + [QUIET_BLUE] * (len(means) - 1)  # only the slowest city stands out
    bars = ax.bar(means.index, means.to_numpy(), width=0.4, color=colours)
    for label in ax.bar_label(bars, fmt="%.1f", padding=5, color=TEXT, zorder=5):
        label.set_bbox({"facecolor": "white", "edgecolor": "none", "pad": 1.5})  # keeps the line off the number
    ax.axhline(PROMISE_HOURS, color=SOFT_TEXT, linewidth=1.5, linestyle=(0, (6, 4)))
    ax.annotate(f"Promise: {PROMISE_HOURS} h", xy=(1, PROMISE_HOURS), xycoords=("axes fraction", "data"),
                xytext=(6, 0), textcoords="offset points", va="center", color=SOFT_TEXT, annotation_clip=False)
    ax.set_ylim(0, means.max() * 1.15)
    ax.set_ylabel("Mean resolution time (hours)", color=SOFT_TEXT)
    ax.grid(axis="y", color=GRID, linewidth=1)
    set_title(ax, f"{means.index[0]} is the slowest metro: {means.iloc[0]:.1f} hours per ticket")
    return fig


def chart_resolution_hist(tickets):
    """How the resolution times of closed tickets are distributed."""
    hours = tickets["resolution_hours"].dropna()
    late = (hours > PROMISE_HOURS).mean()

    fig, ax = new_chart(7.5, 4.5)
    edges = range(0, int(hours.max()) + 7, 6)  # 6-hour bins, so one bin starts exactly at 24
    _, _, bars = ax.hist(hours, bins=edges, color=BLUE, edgecolor="white", linewidth=1.5)
    for bar in bars:
        if bar.get_x() < PROMISE_HOURS:
            bar.set_facecolor(QUIET_BLUE)
    ax.axvline(PROMISE_HOURS, color=SOFT_TEXT, linewidth=1.5, linestyle=(0, (6, 4)))
    ax.annotate(f"Promise: {PROMISE_HOURS} h", xy=(PROMISE_HOURS, 1), xycoords=("data", "axes fraction"),
                xytext=(6, -4), textcoords="offset points", va="top", color=SOFT_TEXT)
    ax.set_xticks(range(0, int(hours.max()) + 24, 24))
    ax.set_xlabel("Resolution time (hours)", color=SOFT_TEXT)
    ax.set_ylabel("Closed tickets", color=SOFT_TEXT)
    ax.margins(y=0.15)
    ax.grid(axis="y", color=GRID, linewidth=1)
    set_title(ax, f"{late:.0%} of closed tickets take longer than the {PROMISE_HOURS}-hour promise")
    return fig


def chart_corr_heatmap(features):
    """Correlation between every pair of numeric columns in the feature table."""
    table = features.copy()
    counts = ["tickets_90d", "high_priority_tickets"]
    table[counts] = table[counts].fillna(0)  # an empty count means no ticket
    corr = table.corr(numeric_only=True)

    with_churn = corr["churned"].drop("churned")
    strongest = with_churn.abs().idxmax()

    fig, ax = new_chart(10, 8)
    colours = LinearSegmentedColormap.from_list("blue_grey_red", [BLUE, NEUTRAL, RED])
    sns.heatmap(corr, ax=ax, cmap=colours, vmin=-1, vmax=1, annot=True, fmt=".2f", annot_kws={"size": 8, "color": TEXT},
                linewidths=1.5, linecolor="white", square=True, cbar_kws={"label": "Correlation", "shrink": 0.7})
    ax.tick_params(axis="x", rotation=45)
    plt.setp(ax.get_xticklabels(), ha="right", rotation_mode="anchor")
    set_title(ax, f"{strongest} has the strongest link to churn (r = {with_churn[strongest]:.2f})")
    return fig
