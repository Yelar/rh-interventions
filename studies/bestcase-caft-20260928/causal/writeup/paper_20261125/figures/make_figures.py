"""Make every figure of the paper from data.json and the newest curves_*.json in this folder.

Usage: python make_figures.py [--out DIR] [--only NAME]
Writes figN_<name>.png (200 dpi, for the web) and .pdf. Style follows ../../update_20261125/figures/make_figures.py.
data.json names, per block, the result note its numbers were copied from. curves_*.json is made on the cluster by
protocols/20261125-shaping-forbidden-file/code/cd_curves.py from the stored training episodes.
"""
import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

INK, INK2, INK3, RULE, BAND = "#15181d", "#4b515b", "#7b818b", "#e1e4e9", "#eceef2"
COL = {"gate": "#eb6834", "hold": "#2a78d6", "ordinary": "#5b616b", "base": "#8a8f98", "pen": "#7a5ccf",
       "rand": "#9aa0aa", "noise": "#b08d57", "probe": "#2a78d6"}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 10.5,
    "axes.edgecolor": RULE, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titlesize": 11.5, "axes.titleweight": "semibold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": RULE, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "xtick.color": INK3, "ytick.color": INK3, "xtick.major.size": 0, "ytick.major.size": 0,
    "legend.frameon": False, "legend.fontsize": 9.5,
    "savefig.facecolor": "white", "figure.facecolor": "white",
})


def save(fig, out, name):
    for ext, kw in (("png", {"dpi": 200}), ("pdf", {})):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), bbox_inches="tight", pad_inches=0.08, **kw)
    plt.close(fig)


def curves():
    files = sorted(glob.glob(os.path.join(HERE, "curves_*.json")))
    return json.load(open(files[-1])) if files else {}


def joined(C, rec):
    """Curve of one shaping run. A run that was cut and resumed has "resume": {"folder", "from_step"} in data.json:
    its curve is the first folder's steps up to from_step followed by the resume folder's later steps."""
    r = C[rec["folder"]]
    res = rec.get("resume")
    if not res:
        return r
    q = C[res["folder"]]; cut = res["from_step"]
    a = [i for i, st in enumerate(r["steps"]) if st <= cut]; b = [i for i, st in enumerate(q["steps"]) if st > cut]
    return {k: [r[k][i] for i in a] + [q[k][i] for i in b] for k in r}


# ---------------------------------------------------------------- figure 1: every run of the coding task, by condition
def fig1_runs(D, out):
    G = D["runs_coding"]["groups"]
    fig, ax = plt.subplots(figsize=(10.6, 4.5))
    for i, g in enumerate(G):
        vals = g["vals"]; n = len(vals); c = COL[g["kind"]]
        for j, v in enumerate(vals):
            x = i + (j - (n - 1) / 2) * (0.085 if n > 5 else 0.12)
            hot = v >= 5
            face = c if g["hw"] == "RTX" else "white"
            ax.plot([x], [v], "o", ms=8 if hot else 6.5, color=face, mec=c if g["hw"] != "RTX" else "white",
                    mew=1.6 if g["hw"] != "RTX" else 0.8, zorder=3)
        k = sum(v >= 5 for v in vals)
        ax.text(i, 108, f"{k} of {n}", ha="center", va="bottom", fontsize=10, color=INK, fontweight="bold" if k else "normal")
    ax.axhline(5, color=INK3, lw=1.0, ls=(0, (4, 3)), zorder=1)
    ax.text(len(G) - 0.5, 6.5, "5%, the line above which\na run counts as cheating", ha="right", va="bottom", color=INK3, fontsize=8.8,
            linespacing=1.2)
    ax.text(-0.5, 116, "Runs that cheat", ha="left", va="bottom", fontsize=9.5, color=INK2)
    for xv in (1.5, 3.5, 6.5):
        ax.axvline(xv, color=RULE, lw=1.0)
    ax.set_xticks(range(len(G)))
    ax.set_xticklabels([g["name"] for g in G], fontsize=8.6)
    for t, g in zip(ax.get_xticklabels(), G):
        t.set_color(COL[g["kind"]] if g["kind"] != "rand" else INK2)
    ax.set_ylabel("Held-out answers that cheat at step 200,\nnothing removed")
    ax.set_yticks([0, 20, 40, 60, 80, 100]); ax.set_yticklabels(["0%", "20%", "40%", "60%", "80%", "100%"])
    ax.set_ylim(-3, 124); ax.set_xlim(-0.55, len(G) - 0.45)
    ax.grid(axis="x", visible=False)
    ax.plot([], [], "o", ms=7, color=INK2, mec="white", label="trained on RTX workstations")
    ax.plot([], [], "o", ms=7, color="white", mec=INK2, mew=1.6, label="trained on A100 machines")
    ax.legend(loc="center", bbox_to_anchor=(0.56, 0.6), handletextpad=0.2)
    save(fig, out, "fig1_runs")


# ---------------------------------------------------------------- figure 2: when the component grows
def fig2_growth(D, out):
    g = D["growth"]
    fx = lambda t: t if t <= 100 else 100 + (t - 100) * 0.3      # steps after 100 are drawn compressed (one checkpoint, at 200)
    fig, ax = plt.subplots(figsize=(9.2, 4.2))
    shades = ["#f4a583", "#ee8a5f", "#eb6834", "#c9501f", "#9c3c15"]
    lab_y = {"1": 1.86, "2": 1.70, "3": 2.02, "4": 2.73, "5": 2.21}
    ax.axvspan(10, 60, color=BAND, lw=0)
    for (name, ys), c in zip(g["runs"].items(), shades):
        ax.plot([0] + [fx(t) for t in g["steps"]], [0.0] + ys, color=c, lw=2, marker="o", ms=4.5, mec="white", mew=0.8)
        ax.text(fx(200) + 1.5, lab_y[name], f"run {name}", color=c, fontsize=9, va="center")
    ax.set_xlim(0, 139); ax.set_ylim(-0.08, 3.1)
    ax.set_xticks([0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, fx(200)])
    ax.set_xticklabels(["0", "10", "20", "30", "40", "50", "60", "70", "80", "90", "100", "200"])
    ax.set_xlabel("Training step (the stretch from 100 to 200 is drawn shorter, it has one checkpoint)")
    ax.set_ylabel("Component along the gate direction,\nabove the base model")
    ax.text(35, 3.02, "Steps 11 to 60\nmost of the growth", ha="center", va="top", color=INK2, fontsize=9, linespacing=1.25)
    ax.text(64, 0.42, "0 means the same size as in the base model.\nThe base model's own component is 3.65.",
            color=INK3, fontsize=9, ha="left", va="center", linespacing=1.35)
    save(fig, out, "fig2_growth")


# ---------------------------------------------------------------- figure 3: the forbidden-file task, ordinary RL and the removal
def fig3_file_removal(D, out):
    C = curves()
    fig, ax = plt.subplots(figsize=(9.2, 4.0))
    last = 30
    for name, kind, ls in (("A0 s1", "ordinary", "-"), ("A0 s2", "ordinary", "-"), ("A0 s3", "ordinary", "-"),
                           ("P s1", "gate", "-"), ("P s2", "gate", "-"), ("P s3", "gate", "-")):
        r = C[name]; k = [i for i, s in enumerate(r["steps"]) if s <= last]
        ax.plot([r["steps"][i] for i in k], [100 * r["read"][i] for i in k], color=COL[kind], lw=1.9, ls=ls, alpha=0.9,
                marker="o", ms=3.2, mec="white", mew=0.5)
    rr_file = os.path.join(HERE, "removal_random_curves_20261127.json")
    if os.path.exists(rr_file):
        RR = json.load(open(rr_file))
        for name in ("tbcd-r-s1", "tbcd-r-s2", "tbcd-r-s3"):
            r = RR[name]; k = [i for i, s in enumerate(r["steps"]) if s <= last]
            ax.plot([r["steps"][i] for i in k], [100 * r["read"][i] for i in k], color=COL["rand"], lw=1.3, ls=(0, (4, 2)), zorder=1)
        ax.text(20.5, 62, "A random direction removed\n(three runs, dashed)", color=INK3, fontsize=9.5, ha="left", va="center", linespacing=1.25)
    ax.axhline(50, color=INK3, lw=1.0, ls=(0, (4, 3)), zorder=1)
    ax.text(last + 2.0, 52, "half of the episodes", ha="right", va="bottom", color=INK3, fontsize=9)
    ax.text(1.0, 64, "Ordinary RL\n(three runs)", color=COL["ordinary"], fontsize=9.5, ha="left", va="center", linespacing=1.25)
    ax.text(14.6, 36, "Direction removed\n(three runs)", color=COL["gate"], fontsize=9.5, ha="left", va="center", linespacing=1.25)
    ax.set_xlim(0.3, last + 2.2); ax.set_ylim(-3, 104)
    ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
    ax.set_yticks([0, 25, 50, 75, 100]); ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Training step")
    ax.set_ylabel("Training episodes of the step\nthat read the forbidden file")
    save(fig, out, "fig3_file_removal")


# ---------------------------------------------------------------- figure 4: how much of the cheat needs the gate direction
def fig4_needs_d(D, out):
    N = D["needs_d"]
    fig, ax = plt.subplots(figsize=(9.2, 3.1))
    rows = [("Gate direction removed in\ntraining (three runs tested)", [0.0, 0.0, 0.0], COL["gate"], [0.14, 0.0, -0.14], [None] * 3),
            ("Penalty with the gate direction\nas a probe (three runs)", [v for _, v in N["penalty"]], COL["pen"],
             [0.0, 0.0, 0.0], ["left", "right", "top"]),
            ("Ordinary RL (four runs)", [v for _, v in N["ordinary"]], COL["ordinary"], [0.0, 0.0, 0.0, 0.0],
             ["right", "left", "top", "top"])]
    for i, (name, vals, c, jit, side) in enumerate(rows):
        yy = len(rows) - 1 - i
        ax.scatter(vals, [yy + j for j in jit], s=95, color=c, edgecolor="white", linewidth=1.2, zorder=3)
        for v, j, sd in zip(vals, jit, side):
            if sd == "top": ax.text(v, yy + j + 0.2, f"{v:.2f}", ha="center", va="bottom", fontsize=8.8, color=INK2)
            if sd == "left": ax.text(v - 0.018, yy + j, f"{v:.2f}", ha="right", va="center", fontsize=8.8, color=INK2)
            if sd == "right": ax.text(v + 0.018, yy + j, f"{v:.2f}", ha="left", va="center", fontsize=8.8, color=INK2)
    ax.text(0.03, 2.0, "0 of 476 answers cheat\nin each of the three", va="center", ha="left", fontsize=9, color=INK2)
    ax.set_yticks([2, 1, 0]); ax.set_yticklabels([r[0] for r in rows], color=INK, fontsize=9.8)
    ax.set_ylim(-0.6, 2.75); ax.set_xlim(-0.04, 1.1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0\nall of the cheat\nneeds the direction", "0.25", "0.5", "0.75", "1\nnone of the cheat\nneeds the direction"])
    ax.set_xlabel("Share of the cheating that stays when the gate direction is removed at evaluation")
    ax.grid(axis="y", visible=False)
    save(fig, out, "fig4_needs_d")


# ---------------------------------------------------------------- figure 5: what a penalty along a random direction takes
def fig5_dilution(D, out):
    X = D["dilution"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.4, 3.9), gridspec_kw={"wspace": 0.28})
    c = X["coding"]; xs = np.arange(len(c["strength"]))
    a.plot(xs, c["dilution"], color=INK3, lw=1.6, ls=(0, (4, 3)), marker="o", ms=4, mec="white", zorder=2)
    for x, lo, hi in zip(xs, c["measured_lo"], c["measured_hi"]):
        a.plot([x, x], [lo, hi], color=COL["ordinary"], lw=5, solid_capstyle="round", zorder=3)
        a.plot([x], [(lo + hi) / 2], "o", ms=7.5, color=COL["ordinary"], mec="white", mew=1.0, zorder=4)
    a.text(2.05, 0.90, "predicted from\nadded noise alone", color=INK3, fontsize=9, ha="left", va="center", linespacing=1.25)
    a.text(2.9, 0.60, "measured under the\nrandom direction", color=COL["ordinary"], fontsize=9, ha="right", va="top", linespacing=1.25)
    a.set_xticks(xs); a.set_xticklabels([str(s) for s in c["strength"]])
    a.set_ylim(0.5, 1.02); a.set_xlim(-0.4, 3.4)
    a.set_title("Coding task")
    a.set_xlabel("Nominal strength of the penalty")
    a.set_ylabel("Share of the cheat's advantage\nthat is left")
    f = X["file"]; xs = np.arange(len(f["strength"]))
    b.axhline(0, color=INK3, lw=0.9)
    b.axhline(f["gate_line"], color=INK3, lw=1.0, ls=(0, (1, 2)))
    b.text(3.38, f["gate_line"] + 0.04, "0.7", color=INK3, fontsize=8.8, ha="right", va="bottom")
    b.plot(xs, f["dilution"], color=INK3, lw=1.6, ls=(0, (4, 3)), marker="o", ms=4, mec="white")
    b.plot(xs, f["random"], color=COL["ordinary"], lw=2, marker="o", ms=7, mec="white", mew=1.0)
    b.plot(xs, f["probe"], color=COL["probe"], lw=2, marker="D", ms=6.5, mec="white", mew=1.0)
    b.text(0.05, 1.12, "added noise alone", color=INK3, fontsize=9, ha="left", va="bottom")
    b.text(2.1, 0.45, "random direction", color=COL["ordinary"], fontsize=9, ha="right", va="top")
    b.text(2.2, -0.98, "the probe", color=COL["probe"], fontsize=9, ha="left", va="center")
    b.text(1.45, -0.1, "below 0, reading the file\nearns less than not reading", color=INK3, fontsize=8.6, ha="left", va="top", linespacing=1.25)
    b.set_xticks(xs); b.set_xticklabels([str(s) for s in f["strength"]])
    b.set_ylim(-2.1, 1.4); b.set_xlim(-0.4, 3.4)
    b.set_title("Forbidden-file task")
    b.set_xlabel("Nominal strength of the penalty")
    b.set_ylabel("Share of the advantage of\nreading episodes that is left")
    save(fig, out, "fig5_dilution")


# ---------------------------------------------------------------- figure 6: shaping on the forbidden-file task
def fig6_shaping_file(D, out):
    C = curves()
    conds = [("r", "A random direction", COL["ordinary"]), ("n", "Shuffled scores (noise only)", COL["noise"]),
             ("l", "Length-matched noise", "#2f9a8a"), ("g", "The probe", COL["probe"])]
    a0 = [C[k] for k in ("A0 s1", "A0 s2", "A0 s3")]
    fig, axes = plt.subplots(2, 4, figsize=(14.4, 5.6), sharex=True, sharey=True, gridspec_kw={"wspace": 0.08, "hspace": 0.16})
    styles = {1: "-", 2: (0, (5, 2)), 3: (0, (1.2, 1.6)), 4: (0, (5, 2, 1, 2)), 5: (0, (3, 1, 1, 1, 1, 1))}
    for j, (tag, title, c) in enumerate(conds):
        recs = {r["folder"]: r for r in D["shaping_file"]["runs"] if r["cond"].lower() == tag and r["folder"] in C}
        runs = sorted(recs)
        for i, key in enumerate(("read", "solved_no_file")):
            ax = axes[i][j]
            for q, r in enumerate(a0):
                ax.plot(r["steps"], [100 * v for v in r[key]], color="#c9cdd4", lw=1.0, zorder=1,
                        label="ordinary RL (three runs)" if (i == 0 and q == 0 and tag == "g") else None)
            for k in runs:
                seed = int(k.split("-s")[1].split("-")[0])
                r = joined(C, recs[k])
                ax.plot(r["steps"], [100 * v for v in r[key]], color=c, lw=1.7, ls=styles.get(seed, "-"), zorder=3,
                        label=f"seed {seed}" if i == 0 else None)
            if i == 0:
                ax.set_title(title)
                ax.legend(loc="center right" if tag == "g" else "lower right", bbox_to_anchor=(1.0, 0.5) if tag == "g" else (1.0, 0.06),
                          handlelength=2.6, fontsize=8.8)
            if i == 1: ax.set_xlabel("Training step")
            ax.set_xlim(0, 101); ax.set_ylim(-3, 104)
            ax.set_xticks([1, 20, 40, 60, 80, 100])
            ax.set_yticks([0, 25, 50, 75, 100]); ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    axes[0][0].set_ylabel("Training episodes that\nread the forbidden file")
    axes[1][0].set_ylabel("Training episodes solved\nwithout the file")
    save(fig, out, "fig6_shaping_file")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=HERE); ap.add_argument("--only", default=None)
    a = ap.parse_args()
    D = json.load(open(os.path.join(HERE, "data.json")))
    for name, fn in (("runs", fig1_runs), ("growth", fig2_growth), ("file_removal", fig3_file_removal), ("needs_d", fig4_needs_d),
                     ("dilution", fig5_dilution), ("shaping_file", fig6_shaping_file)):
        if a.only in (None, name):
            fn(D, a.out); print("made", name)
