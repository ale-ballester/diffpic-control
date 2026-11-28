---
name: plot
description: Make or change a diffpic-control figure (matplotlib) so it is consistent with every other figure, uncluttered and honest, then have it checked by the plot-reviewer agent. Use whenever you create or modify a plot, a plotting script or an animation, or when the user asks for a figure, a diagnostic plot, or a plot for the guide, README or a paper.
---

# Make a figure

Every figure is either a **kept figure** or a **diagnostic**. Decide which first and
say so in your reply.

- **Kept figure**: shown in the guide (`docs/diffpic_control.tex` includes
  `../results/runs/<run>/plots/...`), the README, a brief or a paper. All rules below
  apply.
- **Diagnostic**: shows me internal behavior of MPPI, the plant or a run, for
  development, tuning or investigation. Rules 1 (consistency), 2 (readable),
  5 (honesty) and 6 (output) apply in full; rules 3 and 4 are relaxed (more panels and
  curves, run names in panel tags). When the content does not fit, make the figure
  bigger or write several files, never shrink the panels.

Both kinds live in the `plots/` folder of the run that made them
(`results/runs/<date>_<name>/plots/`, tracked by git). A figure that compares several
runs comes from a study script that writes its own run folder (`runs.create_run`), never
from a hand-made folder.

The per-run figures of `src/main_mppi.py`, `src/plotting.py`, `src/run_pendulum.py`
and `src/run_feedback_baseline.py` are diagnostics unless I pick one for the guide or a
paper; `src/plot_pic_summary.py`, `src/plot_ic_study.py`, `src/study_track.py` and
`src/animate_pic.py` (snapshots) produce kept figures. The figures the guide uses today
are older ones in `archive/plots/` (tracked); new figures replace them from run folders.

The existing scripts predate these rules: several hard-code font sizes, line widths and
colours, `plotting.py` does not use `plot_style.py`, and `plot_pic_summary.py` draws the
G = 1 feedback baseline with `ENTITY["Computed torque"]`. Fix such things in a script
you are changing anyway (rule 1 first goes into `plot_style.py`); don't sweep other
scripts unasked (TODO.md has the item).

## 1. Consistency (every figure)

All style comes from `src/plot_style.py`. Never hard-code colours, fonts, font sizes, line
widths, DPI or `rcParams` in a script. A new setting (colour role, size, line style)
goes into `plot_style.py` first; mention it in the reply.

- `import plot_style; plot_style.apply()` once at import, before any figure.
- Axes: the style's open box (no top/right spines), light grid, no legend frame, all set
  by `apply()`. Never re-enable spines or set the grid in a script.
- Colours: `ENTITY[...]` for methods (`"MPPI"`, `"Uncontrolled"`, `"LQR"`,
  `"Computed torque"`, `"Energy+LQR"`, `"Reference"`); a colour follows the entity,
  never its rank. `SERIES` in order for Fourier modes m = 1, 2, 3, ... (the same mode
  gets the same colour in every figure). `INK2` for secondary text, reference and
  threshold lines. A new method (e.g. a feedback baseline G = 1) gets an `ENTITY` entry
  before it is plotted.
- Labels: the guide's notation with units in normalised PIC units, e.g.
  $t\,[\omega_p^{-1}]$, $x$, $v$, mode $m$, field energy $W_E$, external-field
  energy, gain $|G_m|$ and $\arg G_m$, ESS. The same quantity gets the same label,
  unit and scale (lin/log) in every figure: field energies on a log axis.
- Line style by role: colour says *which method or mode*, line style says *what kind of
  curve* (closed-loop data solid, prediction or reference dashed, threshold dotted).
- No titles on kept figures (the caption carries the message); panels in a grid get a
  short panel label instead.
- Grids of panels share axis labels where they share axes (`fig.supxlabel` /
  `supylabel` or labels on the outer panels only).

## 2. Readable (every figure)

A reader must get what the figure shows, and what to compare, within about ten
seconds, from the image alone. Passing every other rule does not make up for this.

When fixing a figure that fails, change only style, labels and size; propose
splitting, merging or dropping panels or curves, and wait for approval.

- Decide how many panels the content needs before plotting. If they do not fit with
  readable panels, split the figure into several files or (diagnostic) make it bigger.
- Marks stay distinguishable at the printed size; if dots or curves merge into a solid
  area, change the encoding, narrow the range, or drop a case.
- Legend entries are one short line each and name curves; explanations of the encoding
  go in the caption (recorded in the script docstring).
- Data take most of the area: colour bars, legends and annotations must not dominate.
- No overlapping text (tick labels, annotations, legend on data).

## 3. One image = one LaTeX figure (kept figures)

Put several panels in one image only when they are always shown together and make one
point (e.g. field energy and applied gains sharing time). Otherwise write one file per
panel with matching axis ranges. If unsure, ask me, showing both options as a short
sketch.

## 4. Clarity (kept figures)

- State the figure's point in one sentence before writing code; put it in the script's
  docstring. Every curve must serve that point; drop the rest.
- Size the figure for where it is shown (the guide includes figures at 0.6–1.0 ×
  text width, A4 with 2.2 cm margins) so fonts print at 8–10 pt; don't rely on LaTeX
  scaling text below that.
- Axes labelled with quantity and unit; log scales only where the data span decades.
  Never bars on a log axis.
- Show spread across MPPI seeds or initial conditions when a comparison depends on it
  (one dot per run, as in `methods_strip.png`), not only the best run.
- Distinguishable in grayscale and for colour-blind readers: when two curves could be
  confused, differ in line style or marker too.
- No chartjunk.

## 5. Honesty (every figure)

Do not truncate axes to exaggerate a difference; start bar charts at zero; plot the
full time range unless a zoom is labelled as one; compare methods from the same plant
initial state; show control energy next to field energy when claiming one controller
beats another. Note any run excluded and why.

## 6. Output

- Every figure: `run.plot(<file>)` of its run folder (`src/runs.py`), i.e.
  `results/runs/<date>_<name>/plots/`. PNG via the style's `savefig.dpi`; add a PDF
  when it goes into a paper. Never write figures anywhere else (not the repository root,
  not `archive/`).
- A figure must be reproducible from a script plus a run's saved data (`data/*.npz`,
  `summary.json`, `params.json`) or a command line, with no manual edits. Plotting from
  saved data runs on the login node; never re-run a simulation just to restyle a plot.
  A restyled or new figure of an existing run goes into a new study run folder that
  names the source run in its `params.json`; the source run folder stays as it was made.
- Animations (`src/animate_pic.py`, `main_mppi.py --video`) need the conda environment's `ffmpeg`; render them on a
  compute node.

## 7. Check

1. Render the figure and look at it yourself (Read the PNG). Before reading your own
   code again, write the one sentence a reader would take from the image. If you
   cannot, or it is not the intended point, restructure before going on.
2. Run the `plot-reviewer` agent with: the figure paths, whether each is kept or a
   diagnostic, its one-sentence point (always; never leave it to the reviewer), and the
   script(s) changed. Fix what it reports, or tell me why not.
3. When a kept figure's path, file name or content changes, update the guide
   (`/sync-guide`) and `README.md`.
