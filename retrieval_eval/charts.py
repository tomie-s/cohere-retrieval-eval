"""Draws the summary charts from the collected results (results.py). Colors are from a palette checked for
color-blind readers. They mark the model, and every bar or point is also named in text. Titles say what is
shown, not what it means, so they stay true when the runs change."""

import statistics
from pathlib import Path

from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"  # retrieval, Command, Haiku
INK, MUTED, GRID, BASELINE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
# Labels in quality_latency_cost that go below their point, to keep clear of a neighbour's.
LABEL_BELOW = {"A. Voyage", "D. Cohere Embed + rerank", "Command, forced"}


def _color(model: str) -> str:
    return AQUA if model.startswith("claude") else ORANGE


def _figure(width: float, height: float, title: str, note: str) -> Figure:
    figure = Figure(figsize=(width, height), facecolor="white")
    FigureCanvasAgg(figure)
    figure.text(0.02, 0.975, title, fontsize=13, fontweight="bold", color=INK, va="top")
    figure.text(0.02, 0.02, note, fontsize=8.5, color=MUTED, va="bottom", linespacing=1.4)
    return figure


def _style(axes: Axes, grid: str) -> None:
    for side in ("top", "right", "left", "bottom"):
        axes.spines[side].set_visible(False)
    axes.tick_params(length=0, labelsize=9, labelcolor=MUTED)
    axes.set_axisbelow(True)
    axes.grid(axis=grid, color=GRID, linewidth=0.8)  # type: ignore[arg-type]


def _bars(axes: Axes, names: list[str], shares: list[float], labels: list[str], color: str) -> None:
    axes.barh(range(len(names)), shares, height=0.5, color=color)
    for y, (share, label) in enumerate(zip(shares, labels, strict=True)):
        axes.text(share + 0.02, y, label, va="center", fontsize=9.5, color=INK)
    axes.set_yticks(range(len(names)), names)
    axes.set_ylim(len(names) - 0.5, -0.5)  # first name on top; invert_yaxis would flip a shared axis once per panel
    axes.set_xlim(0, 1.12)
    axes.set_xticks([0, 0.5, 1], ["0%", "50%", "100%"])
    _style(axes, "x")
    axes.axvline(0, color=BASELINE, linewidth=1)


def retrieval_by_variant(rows: list[dict]) -> Figure:
    cases = rows[0]["cases"]
    figure = _figure(10, 3.6, "Retrieval: requests with a correct product in the top results",
                     f"Requests with a correct product in the first 1, 3 or 5 results, of {cases}. "
                     "Differences of one or two requests are within noise.")
    panels = figure.subplots(1, 3, sharey=True)
    for axes, k in zip(panels, (1, 3, 5), strict=True):
        counts = [r[f"hit@{k}"] for r in rows]
        _bars(axes, [f"{r['variant']}. {r['label']}" for r in rows], [c / cases for c in counts], list(map(str, counts)), BLUE)
        axes.set_title("First result" if k == 1 else f"First {k} results", fontsize=10.5, color=INK, loc="left")
    figure.subplots_adjust(left=0.19, right=0.98, top=0.78, bottom=0.21, wspace=0.12)
    return figure


def generation_by_scenario(rows: list[dict]) -> Figure:
    groups = sorted(rows[0]["by_scenario"].items(), key=lambda item: -item[1]["cases"])
    several = [r["setup"] for r in rows if len(r["runs"]) > 1]
    note = "The number of requests is in brackets. Most groups are too small to rank the setups on."
    if several:
        note += f"\n{', '.join(several)}: the median of its runs. Every other setup has one run."
    figure = _figure(11, 4.4, "Agent: requests that passed every check, by scenario", note)
    panels = figure.subplots(1, len(rows), sharey=True)
    for axes, row in zip(panels, rows, strict=True):
        counts = [statistics.median(row["by_scenario"][value]["clean"]) for value, _ in groups]
        _bars(axes, [f"{value} ({group['cases']})" for value, group in groups],
              [c / group["cases"] for c, (_, group) in zip(counts, groups, strict=True)],
              [f"{c:g}" for c in counts], _color(row["model"]))
        axes.set_title(row["setup"].replace(", forced", ",\nforced").replace(", default", ",\ndefault"),
                       fontsize=10.5, color=INK, loc="left")
    figure.subplots_adjust(left=0.13, right=0.98, top=0.77, bottom=0.22, wspace=0.12)
    return figure


def _points(axes: Axes, points: list[tuple[float, float, str, str, str]], cases: int) -> None:
    """points: x, y, name, cost, color."""
    for x, y, name, cost, color in points:
        side = -1 if name in LABEL_BELOW else 1
        axes.plot(x, y, "o", markersize=9, color=color, markeredgecolor="white", markeredgewidth=1.5)
        axes.annotate(f"{name}\n{cost}", (x, y), xytext=(0, 9 * side), textcoords="offset points", ha="center",
                      va="bottom" if side > 0 else "top", fontsize=8.5, color=INK, linespacing=1.3,
                      bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    axes.set_ylim(0, cases * 1.12)
    axes.set_yticks(range(0, cases + 1, 10))
    axes.set_xlim(0, max(x for x, *_ in points) * 1.25)
    _style(axes, "both")
    axes.xaxis.label.set_color(MUTED)
    axes.axhline(0, color=BASELINE, linewidth=1)


def quality_latency_cost(results: dict) -> Figure:
    retrieval, generation = results["retrieval"], results["generation"]
    figure = _figure(11, 5.2, "Quality, response time and cost",
                     f"Median time: for retrieval, estimated per query; for the agent, model time per request. Prices "
                     f"checked {results['prices_checked']}.\nCost unknown: Cohere publishes no price for the model. "
                     "Haiku: the median of its runs.")
    left, right = figure.subplots(1, 2)

    _points(left, [
        (r["median_ms"], r["hit@1"], f"{r['variant']}. {r['label']}",
         "cost unknown" if r["usd_per_1000_queries"] is None else f"${r['usd_per_1000_queries']:.4f} per 1,000 queries",
         BLUE) for r in retrieval], retrieval[0]["cases"])
    left.set_xlabel("Milliseconds per query", fontsize=9)
    left.set_title(f"Retrieval: correct first result, of {retrieval[0]['cases']}", fontsize=10.5, color=INK, loc="left")

    points = []
    for r in generation:
        costs = r["usd_per_success"]
        points.append((r["median_seconds"], statistics.median(r["passed_every_check"]), r["setup"],
                       "cost unknown" if None in costs else f"${statistics.median(costs):.4f} per success",
                       _color(r["model"])))
    _points(right, points, generation[0]["cases"])
    right.set_xlabel("Seconds per request", fontsize=9)
    right.set_title(f"Agent: passed every check, of {generation[0]['cases']}", fontsize=10.5, color=INK, loc="left")
    figure.subplots_adjust(left=0.05, right=0.98, top=0.86, bottom=0.21, wspace=0.12)
    return figure


def write_charts(results: dict, out_dir: Path) -> list[Path]:
    charts = {
        "retrieval_by_variant.png": retrieval_by_variant(results["retrieval"]),
        "generation_by_scenario.png": generation_by_scenario(results["generation"]),
        "quality_latency_cost.png": quality_latency_cost(results),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, figure in charts.items():
        figure.savefig(out_dir / name, dpi=160)
    return [out_dir / name for name in charts]
