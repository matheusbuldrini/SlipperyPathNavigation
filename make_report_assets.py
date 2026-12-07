# Reads results/*.jsonl and builds every figure and table of the report.
#   python make_report_assets.py <output folder>
# Figures are saved as PDF, tables as LaTeX files, and summary.csv holds all averages.

import sys
import os
import json
import csv
from collections import defaultdict
from statistics import mean, pstdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = sys.argv[1] if len(sys.argv) > 1 else "report_assets"
os.makedirs(OUT, exist_ok=True)

SLIPS = [1.0, 0.8, 0.6, 1 / 3]
SLIP_LABEL = {1.0: "det.", 0.8: "0.8", 0.6: "0.6", round(1 / 3, 4): "1/3"}


def load(name):
    path = f"results/{name}.jsonl"
    if not os.path.exists(path):
        return []
    return [json.loads(line) for line in open(path)]


rows = load("main") + load("ga")

# group[(solver, size, p)] = list of metric dicts (one per map)
group = defaultdict(list)
for r in rows:
    group[(r["solver"], r["size"], round(r["success_rate"], 4))].append(r["metrics"])


def stat(solver, size, p, key, how=mean):
    ms = group.get((solver, size, round(p, 4)), [])
    vals = [m[key] for m in ms if key in m and m[key] is not None]
    return how(vals) if vals else None


def n_maps(solver, size, p):
    return len(group.get((solver, size, round(p, 4)), []))


def win_when_won_actions(solver, size, p):
    vals = [m["avg_number_of_actions_when_won"] for m in group.get((solver, size, round(p, 4)), [])
            if m.get("avg_number_of_actions_when_won")]
    return mean(vals) if vals else None


solvers = sorted({k[0] for k in group})
sizes = sorted({k[1] for k in group})

# ---------- summary.csv with every average ----------
keys = ["win_rate", "avg_number_of_actions", "avg_distance_to_goal", "planning_time_seconds",
        "nodes_expanded", "number_of_replans", "planning_succeeded", "exact_win_probability"]
with open(f"{OUT}/summary.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["solver", "size", "success_rate", "maps"] + [f"{k}_mean" for k in keys] + ["win_rate_std"])
    for (s, n, p) in sorted(group):
        w.writerow([s, n, p, n_maps(s, n, p)] + [stat(s, n, p, k) for k in keys] + [stat(s, n, p, "win_rate", pstdev)])

# ---------- style ----------
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#888888", "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
    "lines.linewidth": 1.6, "lines.markersize": 4.5, "font.family": "serif",
})

# the six families shown in the main figure (A* stands for every fixed-path search)
MAIN = [("A*", "Fixed path (A*)", "o"), ("Replanning A*", "Replanning A*", "s"),
        ("AND-OR", "AND-OR", "x"), ("Hill Climbing", "Hill climbing", "^"),
        ("Simulated Annealing", "Simulated annealing", "v"), ("Value Iteration", "Value iteration", "D")]


def pct(v):
    return None if v is None else 100 * v


# ---------- Figure 1: win rate vs slip level (one size) and vs size (p = 1/3) ----------
def figure_main(slip_size):
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.35))
    ax = axes[0]
    xs = list(range(len(SLIPS)))
    for i, (s, label, mk) in enumerate(MAIN):
        ys = [pct(stat(s, slip_size, p, "win_rate")) for p in SLIPS]
        ax.plot(xs, ys, marker=mk, color=COLORS[i], label=label)
    ax.set_xticks(xs, ["deterministic", "p = 0.8", "p = 0.6", "p = 1/3"])
    ax.set_ylabel("Win rate (%)")
    ax.set_ylim(-3, 103)
    ax.set_title(f"(a) {slip_size}x{slip_size} maps, more and more slip")

    ax = axes[1]
    for i, (s, label, mk) in enumerate(MAIN):
        ys = [pct(stat(s, n, 0.8, "win_rate")) for n in sizes]
        ax.plot(sizes, ys, marker=mk, color=COLORS[i], label=label)
    ax.set_xticks(sizes)
    ax.set_xlabel("Map size n (n x n)")
    ax.set_ylim(-3, 103)
    ax.set_title("(b) p = 0.8, bigger and bigger maps")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.02),
               handlelength=1.6, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(f"{OUT}/fig_main.pdf", bbox_inches="tight")
    plt.close(fig)


# ---------- Appendix figure: win rate vs size for every slip level ----------
def figure_all_slips():
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.3), sharey=True)
    for ax, p in zip(axes, [0.8, 0.6, 1 / 3]):
        for i, (s, label, mk) in enumerate(MAIN):
            ys = [pct(stat(s, n, p, "win_rate")) for n in sizes]
            ax.plot(sizes, ys, marker=mk, color=COLORS[i], label=label)
        ax.set_title(f"p = {SLIP_LABEL[round(p, 4)]}")
        ax.set_xticks(sizes)
        ax.set_xlabel("Map size n")
        ax.set_ylim(-3, 103)
    axes[0].set_ylabel("Win rate (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(f"{OUT}/fig_all_slips.pdf", bbox_inches="tight")
    plt.close(fig)


# ---------- Appendix figure: deterministic search cost ----------
SEARCH = [("BFS", "o"), ("DFS", "s"), ("IDS", "^"), ("Greedy", "v"), ("Dijkstra", "D"), ("A*", "x"),
          ("Weighted A* (2.0)", "P")]


def figure_deterministic():
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.3))
    panels = [("avg_number_of_actions", "Path length (moves)", False),
              ("nodes_expanded", "Nodes expanded", True),
              ("planning_time_seconds", "Planning time (s)", True)]
    for ax, (key, title, logy) in zip(axes, panels):
        for i, (s, mk) in enumerate(SEARCH):
            ys = [stat(s, n, 1.0, key) for n in sizes]
            ax.plot(sizes, ys, marker=mk, color=COLORS[i], label=s, linewidth=1.3)
        ax.set_title(title)
        ax.set_xticks(sizes)
        ax.set_xlabel("Map size n")
        if logy:
            ax.set_yscale("log")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=7, frameon=False, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(f"{OUT}/fig_deterministic.pdf", bbox_inches="tight")
    plt.close(fig)


# ---------- tables ----------
def fmt(v, digits=1):
    return "--" if v is None else f"{v:.{digits}f}"


ORDER = ["BFS", "DFS", "IDS", "Greedy", "Dijkstra", "A*", "Weighted A* (1.5)", "Weighted A* (2.0)",
         "Weighted A* (3.0)", "Replanning A*", "AND-OR", "Hill Climbing", "Simulated Annealing",
         "Value Iteration"]


def table_slip(size):
    # win rate (%) of every method at every slip level, for one map size
    lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
             r"Method & det. & $p=0.8$ & $p=0.6$ & $p=1/3$ \\", r"\midrule"]
    for s in ORDER:
        lines.append(s.replace("*", "$^*$") + " & " +
                     " & ".join(fmt(pct(stat(s, size, p, "win_rate"))) for p in SLIPS) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(f"{OUT}/table_slip_{size}.tex", "w").write("\n".join(lines))


def table_sizes(p, name):
    # win rate (%) of every method at every size, for one slip level
    lines = [r"\begin{tabular}{l" + "r" * len(sizes) + "}", r"\toprule",
             "Method & " + " & ".join(f"{n}" for n in sizes) + r" \\", r"\midrule"]
    for s in ORDER:
        lines.append(s.replace("*", "$^*$") + " & " +
                     " & ".join(fmt(pct(stat(s, n, p, "win_rate"))) for n in sizes) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(f"{OUT}/table_{name}.tex", "w").write("\n".join(lines))


def table_deterministic(size_list):
    lines = [r"\begin{tabular}{l" + "rrr" * len(size_list) + "}", r"\toprule",
             "& " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{n}$\times${n}}}" for n in size_list) + r" \\",
             " ".join(rf"\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(size_list))),
             "Method & " + " & ".join("win \\% & moves & nodes" for _ in size_list) + r" \\", r"\midrule"]
    for s in ORDER:
        cells = []
        for n in size_list:
            cells += [fmt(pct(stat(s, n, 1.0, "win_rate")), 0), fmt(stat(s, n, 1.0, "avg_number_of_actions")),
                      fmt(stat(s, n, 1.0, "nodes_expanded"), 0)]
        lines.append(s.replace("*", "$^*$") + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(f"{OUT}/table_deterministic.tex", "w").write("\n".join(lines))


GA = ["GA (move list)", "Neural GA", "Neural GA + holes"]


def table_ga():
    ga_sizes = [4, 6, 8]
    lines = [r"\begin{tabular}{l" + "rr" * len(ga_sizes) + "}", r"\toprule",
             "& " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{n}$\times${n}}}" for n in ga_sizes) + r" \\",
             " ".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(ga_sizes))),
             "Method & " + " & ".join(r"det. & $p=1/3$" for _ in ga_sizes) + r" \\", r"\midrule"]
    for s in GA + ["Replanning A*", "Hill Climbing", "Value Iteration"]:
        cells = []
        for n in ga_sizes:
            for p in [1.0, 1 / 3]:
                if s in GA:
                    cells.append(fmt(pct(stat(s, n, p, "win_rate"))))
                else:   # same 5 maps as the GAs, so the numbers are comparable
                    vals = [r["metrics"]["win_rate"] for r in rows
                            if r["solver"] == s and r["size"] == n and round(r["success_rate"], 4) == round(p, 4)
                            and r["seed"] < 5]
                    cells.append(fmt(pct(mean(vals))) if vals else "--")
        lines.append(s.replace("*", "$^*$") + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(f"{OUT}/table_ga.tex", "w").write("\n".join(lines))


def table_horizon():
    hz = load("horizon")
    if not hz:
        return
    by = defaultdict(list)
    for r in hz:
        by[(r["size"], r["max_episode_steps"])].append(r["metrics"]["exact_win_probability"])
    hsizes = sorted({k[0] for k in by})
    limits = [100, 200, "25n", 1000, 5000]
    lines = [r"\begin{tabular}{l" + "r" * len(hsizes) + "}", r"\toprule",
             "Step limit $T$ & " + " & ".join(f"{n}$\\times${n}" for n in hsizes) + r" \\", r"\midrule"]
    for t in limits:
        cells = []
        for n in hsizes:
            steps = 25 * n if t == "25n" else t
            v = by.get((n, steps))
            cells.append(fmt(100 * mean(v)) if v else "--")
        label = "$25n$ (ours)" if t == "25n" else str(t)
        lines.append(label + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(f"{OUT}/table_horizon.tex", "w").write("\n".join(lines))
    with open(f"{OUT}/horizon.csv", "w") as f:
        for (n, t), v in sorted(by.items()):
            f.write(f"{n},{t},{mean(v)}\n")


def table_cost():
    # slippery maps, p = 0.8: moves per game on 8x8, planning time and nodes on 20x20
    names = [("A*", "A$^*$ (fixed path)"), ("Replanning A*", "Replanning A$^*$"), ("Hill Climbing", "Hill climbing"),
             ("Simulated Annealing", "Simulated annealing"), ("Value Iteration", "Value iteration")]
    lines = [r"\begin{tabular}{lrrr}", r"\toprule",
             r"Method & Moves per game (8$\times$8) & Planning time (s, 20$\times$20) & Nodes expanded (20$\times$20) \\",
             r"\midrule"]
    for s, label in names:
        moves = stat(s, 8, 0.8, "avg_number_of_actions")
        time = stat(s, 20, 0.8, "planning_time_seconds")
        nodes = stat(s, 20, 0.8, "nodes_expanded")
        nodes_txt = "--" if nodes is None else f"{nodes:,.0f}".replace(",", "{,}")
        lines.append(f"{label} & {moves:.1f} & {time:.2f} & {nodes_txt} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(f"{OUT}/table_cost.tex", "w").write("\n".join(lines))


def table_ga_time():
    # training time (s) of the genetic algorithms, averaged over map seeds 0-4
    lines = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r"& \multicolumn{2}{c}{4$\times$4} & \multicolumn{2}{c}{6$\times$6} & \multicolumn{2}{c}{8$\times$8} \\",
             r"\cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-7}",
             r"Method & det. & $p=1/3$ & det. & $p=1/3$ & det. & $p=1/3$ \\", r"\midrule"]
    for s in GA:
        cells = [f"{stat(s, n, p, 'planning_time_seconds'):.0f}" for n in (4, 6, 8) for p in (1.0, 1 / 3)]
        lines.append(s + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(f"{OUT}/table_ga_time.tex", "w").write("\n".join(lines))


FIXED = ["BFS", "IDS", "Greedy", "Dijkstra", "A*", "Weighted A* (1.5)", "Weighted A* (2.0)", "Weighted A* (3.0)"]


def table_main():
    # compact table for the main text: 8x8 at every slip level, then 20x20
    cols = [(8, 1.0), (8, 0.8), (8, 0.6), (8, 1 / 3), (20, 1.0), (20, 0.8)]

    def cell(names, n, p, key="win_rate", scale=100, digits=1):
        vals = [stat(s, n, p, key) for s in names]
        vals = [v * scale for v in vals if v is not None]
        if not vals:
            return "--"
        lo, hi = min(vals), max(vals)
        return fmt(lo, digits) if round(lo, digits) == round(hi, digits) else f"{fmt(lo, digits)}--{fmt(hi, digits)}"

    lines = [r"\begin{tabular}{lrrrrrrr}", r"\toprule",
             r"& \multicolumn{4}{c}{8$\times$8 maps} & \multicolumn{3}{c}{20$\times$20 maps} \\",
             r"\cmidrule(lr){2-5} \cmidrule(lr){6-8}",
             r"Method & det. & $p{=}0.8$ & $p{=}0.6$ & $p{=}1/3$ & det. & $p{=}0.8$ & time (s) \\", r"\midrule"]
    groups = [(r"Other fixed-path searches$^\dagger$", FIXED), ("DFS", ["DFS"]), ("Replanning A$^*$", ["Replanning A*"]),
              ("AND-OR", ["AND-OR"]), ("Hill climbing", ["Hill Climbing"]),
              ("Simulated annealing", ["Simulated Annealing"]), ("Value iteration", ["Value Iteration"])]
    for label, names in groups:
        cells = [cell(names, n, p) for n, p in cols]
        cells.append(cell(names, 20, 0.8, "planning_time_seconds", 1, 2))
        lines.append(label + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(f"{OUT}/table_main.tex", "w").write("\n".join(lines))


if __name__ == "__main__":
    table_main()
    figure_main(8)
    figure_all_slips()
    figure_deterministic()
    table_slip(8)
    table_sizes(1 / 3, "sizes_p033")
    table_sizes(0.8, "sizes_p08")
    table_sizes(0.6, "sizes_p06")
    table_deterministic([8, 20])
    table_ga()
    table_horizon()
    table_cost()
    table_ga_time()
    print("assets written to", OUT)
