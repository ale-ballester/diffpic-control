"""Compare the JAX Berk-Breizman solver (src/berk_breizman.py) with the explorer page's own solver
(docs/berk_breizman_explorer.html, run headless in Node by src/bb_explorer_harness.js).

Report, not a test: the JAX solver is verified against theory (src/test_berk_breizman.py); this
shows where the explorer agrees with it and where it does not. Both run the same cases from
g = 0, A = A0 to t = T, with A sampled every 0.2 (the explorer's sampling):
  - the explorer's 7 presets and all 120 cells of its regime map (t = 400, A0 = 1e-3);
  - two linear-growth cases from A0 = 1e-10 (gamma_d = 0 and 0.5, no collisions).
Both runs are classified by the same classifier (berk_breizman.classify_regime), so solver
differences are separated from classifier differences; the explorer's stored labels (REGIME
table in the page) are the third column. Frequencies use delta_omega = -d arg A/dt (primer;
a clump at u0 > 0 rings at +u0); the explorer's spectrogram shows +d arg A/dt.

Figures (diagnostics, plots/):
  regime_maps.png      regime of each (gamma_d, nu_a) cell: explorer table, explorer solver with
                       our classifier, JAX solver with our classifier.
  presets.png          omega_b(t) = sqrt|A| of the 7 presets, JAX (solid) vs explorer (dashed).
  chirp_spectrograms.png  |STFT| of A for the chirping preset, both solvers, same convention: Hann
                       window of 128 samples (25.6/gamma_L), hop 8, plotted at the window centre;
                       linear grey scale of |STFT| / max.
  linear_growth.png    |A|(t) of the two linear cases against the truncated-grid theory rate.

Run on a CPU compute node (repository root; Node is not a module, give its path in BB_NODE):
    BB_NODE=<path to node> JAX_PLATFORMS=cpu python src/bb_explorer_comparison.py
"""
import argparse
import json
import os
import re
import subprocess
import tempfile

import numpy as np

import plot_style
import runs
from bb_solver_diagnostics import truncated_growth_rate

plot_style.apply()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

EXPLORER = os.path.join("docs", "berk_breizman_explorer.html")
HARNESS = os.path.join("src", "bb_explorer_harness.js")
DS, T_MAP, L = 0.2, 400.0, 16.0
CLASSES = ["damped", "steady", "periodic", "chaotic", "runaway"]
SMALL, TITLE, REF = plot_style.LEGEND_SMALL, plot_style.PANEL_TITLE, plot_style.REF_LW
STFT_NW, STFT_HOP, STFT_WMAX = 128, 8, 7.5          # explorer's window and hop; wider band (its 6 cuts branches)
JAX_C, EXP_C = plot_style.ENTITY["JAX solver"], plot_style.ENTITY["Explorer solver"]
DENSE = ("chirp", "drag", "chaos")                 # presets drawn with thin lines


# ----------------------------------------------------------------------------- cases

def explorer_tables(html):
    """The explorer's presets {key: knobs} and regime table [(gd, na, label)] from its page."""
    src = open(html).read()
    table = json.loads(re.search(r"const REGIME = (\[.*?\]);", src).group(1))
    presets = {}
    for m in re.finditer(r"\{k:'(\w+)',n:'[^']*',p:\{gd:([\d.]+),na:([\d.]+),nf:([\d.]+),nd:([\d.]+)\}", src):
        presets[m.group(1)] = dict(zip(("gd", "na", "nf", "nd"), map(float, m.group(2, 3, 4, 5))))
    return presets, [(r["gd"], r["na"], r["cls"]) for r in table]


def build_cases(presets, table):
    cases = [dict(id=f"preset_{k}", T=T_MAP, A0=1e-3, **p) for k, p in presets.items()]
    cases += [dict(id=f"map_{i}", gd=gd, na=na, nf=0.0, nd=0.0, T=T_MAP, A0=1e-3)
              for i, (gd, na, _) in enumerate(table)]
    cases += [dict(id="linear_gd0", gd=0.0, na=0.0, nf=0.0, nd=0.0, T=22.0, A0=1e-10),
              dict(id="linear_gd0.5", gd=0.5, na=0.0, nf=0.0, nd=0.0, T=45.0, A0=1e-10)]
    return cases


# ----------------------------------------------------------------------------- simulations

def run_explorer(cases, node, workers):
    """Run the cases with the explorer's solver in parallel Node processes; {id: (t, A, stopped)}."""
    chunks = [cases[i::workers] for i in range(workers)]
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        procs = []
        for i, chunk in enumerate(chunks):
            cin, cout = os.path.join(tmp, f"c{i}.json"), os.path.join(tmp, f"o{i}.json")
            json.dump(chunk, open(cin, "w"))
            procs.append((subprocess.Popen([node, HARNESS, EXPLORER, cin, cout]), cout))
        for p, cout in procs:
            if p.wait() != 0:
                raise RuntimeError("explorer harness failed")
            for r in json.load(open(cout)):
                out[r["id"]] = (np.array(r["t"]), np.array(r["Ar"]) + 1j * np.array(r["Ai"]), r["stopped"])
    return out


def run_jax(cases):
    """Run the cases with the JAX solver (default grid, dt = 0.04, no taper), batched over knobs;
    {id: (t, A)} with A sampled every DS."""
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import berk_breizman as bb

    model = bb.BerkBreizman()
    every = int(round(DS / model.dt))
    out = {}
    for (T, A0), group in _group(cases).items():
        k = bb.BBKnobs(*(jnp.array([c[n] for c in group]) for n in ("gd", "na", "nf", "nd")),
                       drive=jnp.ones(len(group)))
        n_samples = int(round(T / DS))

        def one(knobs):
            def chunk(x, _):
                x = jax.lax.fori_loop(0, every, lambda n, x: model.step(x, n, knobs), x)
                return x, x.A
            return jax.lax.scan(chunk, model.initial_state(A0), None, length=n_samples)[1]

        A = np.asarray(jax.jit(jax.vmap(one))(k))
        t = DS * np.arange(1, n_samples + 1)
        for c, a in zip(group, A):
            out[c["id"]] = (t, a)
    return out


def save_runs(path, exp_runs, jax_runs):
    np.savez(path, **{f"jax_{k}": v[1] for k, v in jax_runs.items()},
             **{f"jax_t_{k}": v[0] for k, v in jax_runs.items()},
             **{f"exp_{k}": v[1] for k, v in exp_runs.items()},
             **{f"exp_t_{k}": v[0] for k, v in exp_runs.items()},
             **{f"exp_stopped_{k}": v[2] for k, v in exp_runs.items()})


def load_runs(path, cases):
    """Inverse of save_runs; JAX times are rebuilt from DS when absent (first version of the file)."""
    d = np.load(path)
    jt = lambda k: d[f"jax_t_{k}"] if f"jax_t_{k}" in d else DS * np.arange(1, len(d[f"jax_{k}"]) + 1)
    stopped = lambda k: bool(d[f"exp_stopped_{k}"]) if f"exp_stopped_{k}" in d else None
    ids = [c["id"] for c in cases]
    return ({k: (d[f"exp_t_{k}"], d[f"exp_{k}"], stopped(k)) for k in ids},
            {k: (jt(k), d[f"jax_{k}"]) for k in ids})


def _group(cases):
    groups = {}
    for c in cases:
        groups.setdefault((c["T"], c["A0"]), []).append(c)
    return groups


# ----------------------------------------------------------------------------- analysis

def classify(A):
    import berk_breizman as bb
    return bb.classify_regime(np.asarray(A), DS, L)


def fitted_rate(t, A, lo=1e-8, hi=1e-4):
    a = np.abs(A)
    sel = (a > lo) & (a < hi)
    return float(np.polyfit(t[sel], np.log(a[sel]), 1)[0])


def first_peak(a, floor=1.0):
    return next(a[k] for k in range(len(a) - 1) if a[k] > floor and a[k + 1] < a[k])


def stft(A):
    """|STFT| of A sampled every DS, frequency delta_omega = -d arg A/dt (A ~ e^{-i dw t} peaks at dw)."""
    w = np.linspace(-STFT_WMAX, STFT_WMAX, 97)
    h = np.hanning(STFT_NW)
    k = np.arange(STFT_NW)
    starts = np.arange(0, len(A) - STFT_NW + 1, STFT_HOP)
    kern = np.exp(1j * np.outer(w, k * DS))           # e^{+i w t}: picks out A ~ e^{-i w t}
    S = np.array([np.abs(kern @ (h * A[s:s + STFT_NW])) for s in starts])
    return (starts + STFT_NW / 2) * DS, w, S          # time of the window centre


# ----------------------------------------------------------------------------- figures

def plot_regime_maps(table, verdicts, run):
    gds = sorted({gd for gd, _, _ in table})
    nas = sorted({na for _, na, _ in table})
    cmap = ListedColormap([plot_style.REGIME[c] for c in CLASSES])
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    differ = lambda key: sum(p != q for p, q in zip(verdicts[key], verdicts["table"]))
    titles = ["(a) explorer table", f"(b) explorer solver, our classifier: {differ('explorer')} differ",
              f"(c) JAX solver, our classifier: {differ('jax')} differ"]
    for a, key, title in zip(ax, ("table", "explorer", "jax"), titles):
        grid = np.full((len(nas), len(gds)), np.nan)
        for i, (gd, na, _) in enumerate(table):
            grid[nas.index(na), gds.index(gd)] = CLASSES.index(verdicts[key][i])
        a.imshow(grid, cmap=cmap, vmin=-0.5, vmax=len(CLASSES) - 0.5, origin="lower", aspect="auto")
        if key != "table":
            for i, (gd, na, _) in enumerate(table):
                if verdicts[key][i] != verdicts["table"][i]:
                    a.plot(gds.index(gd), nas.index(na), "x", color=plot_style.INK, ms=6)
        a.set_xticks(range(len(gds)), [f"{g:g}" for g in gds], rotation=60)
        a.set_title(title, fontsize=TITLE)
        a.set_xlabel(r"$\gamma_d$ [$\gamma_L$]")
        plot_style.image_panel(a)
    ax[0].set_yticks(range(len(nas)), [f"{n:.3g}" for n in nas])
    ax[0].set_ylabel(r"$\nu_a$ [$\gamma_L$]")
    handles = [plt.Line2D([], [], marker="s", ls="", ms=9, color=plot_style.REGIME[c], label=c) for c in CLASSES]
    handles.append(plt.Line2D([], [], marker="x", ls="", color=plot_style.INK, label="differs from (a)"))
    fig.legend(handles=handles, loc="upper center", ncol=6, fontsize=SMALL, bbox_to_anchor=(0.5, 1.06))
    fig.savefig(run.plot("regime_maps.png"))
    plt.close(fig)


def plot_presets(presets, jax_runs, exp_runs, run):
    keys = list(presets)
    fig, ax = plt.subplots(len(keys), 1, figsize=(14, 2.3 * len(keys)), sharex=True)
    for a, key in zip(ax, keys):
        tj, Aj = jax_runs[f"preset_{key}"]
        te, Ae, _ = exp_runs[f"preset_{key}"]
        lw = plot_style.DENSE_LW if key in DENSE else None
        a.plot(tj, np.sqrt(np.abs(Aj)), color=JAX_C, lw=lw, label="JAX solver")
        a.plot(te, np.sqrt(np.abs(Ae)), color=EXP_C, ls="--", lw=lw, label="explorer solver")
        p = presets[key]
        a.set_title(rf"{key}: $\gamma_d={p['gd']:g},\ \nu_a={p['na']:g},\ \nu_f={p['nf']:g},\ \nu_d={p['nd']:g}$",
                    fontsize=TITLE, loc="left")
    fig.subplots_adjust(hspace=0.45)
    handles, labels = ax[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=SMALL, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 0.93))
    fig.supylabel(r"$\omega_b = \sqrt{|A|}$ [$\gamma_L$]")
    ax[-1].set_xlabel(r"$t$ [$\gamma_L^{-1}$]")
    fig.savefig(run.plot("presets.png"))
    plt.close(fig)


def plot_chirp(jax_runs, exp_runs, run):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for a, (name, (t, A)) in zip(ax, (("(a) JAX", jax_runs["preset_chirp"]),
                                      ("(b) explorer", exp_runs["preset_chirp"][:2]))):
        tc, w, S = stft(A)
        a.pcolormesh(tc, w, S.T / S.max(), cmap=plot_style.CMAP_SEQUENTIAL, shading="nearest", rasterized=True)
        a.set_title(f"{name}, chirping preset", fontsize=TITLE)
        a.set_xlabel(r"$t$ [$\gamma_L^{-1}$]")
        plot_style.image_panel(a)
    ax[0].set_ylabel(r"$\delta\omega = -\mathrm{d}\arg A/\mathrm{d}t$ [$\gamma_L$]")
    fig.savefig(run.plot("chirp_spectrograms.png"))
    plt.close(fig)


def plot_linear(jax_runs, exp_runs, theory, run):
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for key in ("linear_gd0", "linear_gd0.5"):
        tj, Aj = jax_runs[key]
        te, Ae, _ = exp_runs[key]
        ax.semilogy(tj, np.abs(Aj), color=JAX_C)
        ax.semilogy(te, np.abs(Ae), color=EXP_C, ls="--")
        j = np.argmin(np.abs(np.abs(Aj) - 1e-6))
        ax.semilogy(tj[::12], np.abs(Aj[j]) * np.exp(theory[key] * (tj[::12] - tj[j])), ls="", marker="o",
                    mfc="none", ms=4, color=plot_style.INK2)
        ax.annotate(rf"$\gamma_d={key[9:]}$", (tj[-1], np.abs(Aj[-1])), xytext=(4, 0), textcoords="offset points",
                    fontsize=SMALL, va="center")
    ax.plot([], [], color=JAX_C, label="JAX solver")
    ax.plot([], [], color=EXP_C, ls="--", label="explorer solver")
    ax.plot([], [], ls="", marker="o", mfc="none", ms=4, color=plot_style.INK2, label="truncated-grid theory")
    ax.set_xlim(right=ax.get_xlim()[1] * 1.1)
    ax.set_ylim(1e-11, 1e1)
    ax.set_xlabel(r"$t$ [$\gamma_L^{-1}$]")
    ax.set_ylabel(r"mode amplitude $|A|$")
    ax.legend(fontsize=SMALL)
    fig.savefig(run.plot("linear_growth.png"))
    plt.close(fig)


# ----------------------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--node", default=os.environ.get("BB_NODE", "node"),
                   help="Node.js executable (default: $BB_NODE, else node on PATH; prefer the variable, "
                        "so the README's command line holds no personal path)")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--from-run", default=None, help="re-plot the data/ of this run (no simulation)")
    p.add_argument("--name", default="bb_explorer_comparison")
    p.add_argument("--description", default="Explorer page's solver against the theory-verified JAX "
                   "Berk-Breizman solver: presets, regime map, linear growth, chirp frequency sign.")
    a = p.parse_args()
    presets, table = explorer_tables(EXPLORER)
    cases = build_cases(presets, table)
    if a.from_run:
        node_version = runs.open_run(a.from_run).params().get("node_version")
    else:
        node_version = subprocess.run([a.node, "--version"], capture_output=True, text=True).stdout.strip()
    run = runs.create_run(a.name, {"from_run": a.from_run, "explorer": EXPLORER, "node_version": node_version, "T_map": T_MAP,
                                   "sample_dt": DS, "jax_model": "BerkBreizman() defaults, x64, no taper",
                                   "cases": cases}, a.description)

    if a.from_run:
        exp_runs, jax_runs = load_runs(runs.open_run(a.from_run).data("runs.npz"), cases)
    else:
        exp_runs, jax_runs = run_explorer(cases, a.node, a.workers), run_jax(cases)
    save_runs(run.data("runs.npz"), exp_runs, jax_runs)

    verdicts = {"table": [c for _, _, c in table],
                "explorer": [classify(exp_runs[f"map_{i}"][1]) for i in range(len(table))],
                "jax": [classify(jax_runs[f"map_{i}"][1]) for i in range(len(table))]}
    u = np.linspace(-L, L, 256)
    theory = {"linear_gd0": truncated_growth_rate(u, 1.0, 0.0, 0.0),
              "linear_gd0.5": truncated_growth_rate(u, 1.0, 0.5, 0.0)}
    agree = lambda x, y: int(sum(p == q for p, q in zip(verdicts[x], verdicts[y])))
    late = lambda A: (float(np.sqrt(np.abs(A[len(A) // 2:])).mean()), float(np.sqrt(np.abs(A[len(A) // 2:])).std()))
    summary = {
        "linear_rate": {k: {"theory": theory[k], "jax": fitted_rate(*jax_runs[k]),
                            "explorer": fitted_rate(*exp_runs[k][:2])} for k in theory},
        "saturation_omega_b_over_gamma_lin": {
            "jax": float(np.sqrt(first_peak(np.abs(jax_runs["preset_free"][1]))) / theory["linear_gd0"]),
            "explorer": float(np.sqrt(first_peak(np.abs(exp_runs["preset_free"][1]))) / theory["linear_gd0"])},
        "regime_agreement_of_120": {"table_vs_explorer_solver": agree("table", "explorer"),
                                    "table_vs_jax": agree("table", "jax"),
                                    "explorer_solver_vs_jax": agree("explorer", "jax")},
        "presets": {k: {"jax": classify(jax_runs[f"preset_{k}"][1]), "explorer": classify(exp_runs[f"preset_{k}"][1]),
                        "late_omega_b_mean_std_jax": late(jax_runs[f"preset_{k}"][1]),
                        "late_omega_b_mean_std_explorer": late(exp_runs[f"preset_{k}"][1])} for k in presets},
        "regime_cells": [{"gd": gd, "na": na, "table": verdicts["table"][i], "explorer": verdicts["explorer"][i],
                          "jax": verdicts["jax"][i]} for i, (gd, na, _) in enumerate(table)],
    }
    plot_regime_maps(table, verdicts, run)
    plot_presets(presets, jax_runs, exp_runs, run)
    plot_chirp(jax_runs, exp_runs, run)
    plot_linear(jax_runs, exp_runs, theory, run)
    run.write_summary(summary)
    print(run.dir)


if __name__ == "__main__":
    main()
