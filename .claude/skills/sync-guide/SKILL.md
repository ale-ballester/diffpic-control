---
name: sync-guide
description: Update docs/diffpic_control.tex (and README.md) so it matches the current code and results, then rebuild the PDF, check every changed page visually, and verify every factual claim against the code. Use whenever code changes affect behavior, CLI options, defaults, file or function names, outputs, results or tests, at the end of such a task, or when the user asks to update, improve, restructure or add figures to the guide or docs.
---

# Keep the guide in sync, readable and correct

The guide is the project's memory: collaborators, future sessions and the paper rely on
it. It must be **correct**, **easy to read** (big picture first, plain language) and
**visual**. Read `writing-style.md` in this folder before writing; it applies to every
sentence you add or change. The guide's own checklist is its section "Keeping this
document up to date"; follow it and keep it current.

## Target structure of the guide

The guide is organised in parts; new material goes where it fits. If the guide drifts
from this, propose a restructure (don't do one unasked).

1. **Overview** (a reader can stop here): what the code does, the big-picture loop
   figure, results at a glance, quick start, code map (Fig. `fig:codemap`) and "Where
   to look" (Table `tab:where`).
2. **The MPPI algorithm**: interfaces, one MPPI iteration, the receding-horizon loop,
   planner view, ensemble and multi-GPU. Each section opens with a short summary and a
   figure or algorithm box, then details, then implementation (files, functions).
3. **The plasma problem**: the PIC plant, actuators, cost, the controller that works and
   why (recipe table `tab:recipe`), results (`tab:summary`, `tab:ic`).
4. **Pendulum testbed**.
5. **Operations**: running on Perlmutter, tests, adding a new system, keeping the
   document up to date, open issues.
6. **Appendices**: `main_mppi.py` options, `MPPI` constructor, legacy files.

`README.md` mirrors the same material in short form; when the guide changes a fact the
README states, change the README too.

## Steps

1. **Find what changed.** `git log -- docs/diffpic_control.tex` gives the last guide
   commit; `git diff <that commit> -- src/ site_config.sh` (or the range I give).
   Read the code that changed, not only the diff.
2. **Map changes to sections.** Commonly affected: code map figure and Where-to-look
   table (new or renamed files, functions), Interfaces, the MPPI iteration and its
   algorithm box, the receding-horizon figure, the PIC step figure, actuators, cost,
   recipe table, results tables and figures, Running on Perlmutter (scripts, outputs),
   Tests (count and coverage), open issues, Appendix A (every `main_mppi.py` option and
   default against `argparse`), Appendix B (`MPPI.__init__` defaults), legacy files.
3. **Propose before editing.** A list of section → change, including figures to add or
   update and anything that should move to fit the target structure. Wait for approval
   unless the change is a small factual fix.
4. **Write** following `writing-style.md`. Keep notation consistent: one symbol per
   quantity, defined at first use, terms exactly as already used.
5. **Add or update visual aids** (below). Any new mechanism, data flow or decision gets
   a figure unless one already shows it.
6. **Build.**
   `export PATH=/global/common/software/nersc9/texlive/2024/bin/x86_64-linux:$PATH; make -C docs`
   (`module load texlive` does not set PATH in a non-interactive shell). Fix all errors.
   Fix, don't just report, warnings in changed parts: overfull/underfull boxes,
   undefined references, float-too-large, duplicate labels (`docs/diffpic_control.log`).
7. **Check every changed page visually** (below).
8. **Verify accuracy** (below). Fix what fails, rebuild, re-check those pages.
9. **Commit order** (when I approve a commit): commit the `.tex` (and README) first,
   then rebuild so the title page stamps a clean commit hash (`version.tex`, no
   `+dirty`), then commit the PDF as "docs: compiled guide (built from <hash>)".
10. **Report:** what changed (by section), figures added, the accuracy-check result
    (claims checked, mismatches found and fixed), and anything stale you noticed but did
    not touch.

## Visual aids

Figures carry the explanation; text explains the figure, not the other way round.

- **Choose the right kind.** Flowchart or `algorithm2e` box for a decision sequence or
  loop; block diagram for data flow (plant → planner view → MPPI → actuator → plant);
  timeline for the receding horizon (replans, applied steps, shift); plot for anything
  quantitative (energies, gains, costs); table for comparing options or listing
  parameters.
- **One message per figure.** The caption starts with that message in one sentence,
  then says how to read the figure. A reader who looks only at figures and captions
  should follow the argument.
- **Consistent visual language.** Use the preamble's TikZ styles and colours: `plant`
  (aqua) = simulator / plant, `plan` (blue) = MPPI / planner, `act` (orange) = actuator
  / controller, `data` = arrays and files, `dec` (violet) = decisions, `flow` arrows,
  `note` labels; `keybox` for key points, `warnbox` for pitfalls. Add new styles to the
  preamble, not inline. Same thing, same colour, in every figure. The colours match
  `src/plot_style.py` (`cblue` = MPPI, ...).
- **Plots.** Schematic curves: pgfplots or TikZ inline. Real data: a script that follows
  the `/plot` skill and writes into its run folder (`results/runs/<run>/plots/`, tracked;
  the guide includes `../results/runs/<run>/plots/...`). Name the script and the run in
  a LaTeX comment next to `\includegraphics`. The older figures the guide still uses are
  in `archive/plots/` (tracked); replace them with run-folder figures when they are
  regenerated.
- **Layout rules.** No overlapping nodes, labels or arrows; labels never sit on lines;
  arrows enter and leave boxes at sensible anchors; even spacing; boxes not crammed
  (split a box rather than shrink its font below `\scriptsize`); figure fits the text
  width without scaling text below ~8 pt.

## Visual check of the PDF

LaTeX does not detect overlapping TikZ elements, so look at every page you changed.

```bash
S=<scratchpad>; PDF=docs/diffpic_control.pdf
# which pages contain a heading or phrase
for p in $(seq 1 40); do gs -q -dNOPAUSE -dBATCH -sDEVICE=txtwrite -dFirstPage=$p \
  -dLastPage=$p -o - $PDF 2>/dev/null | grep -q "Receding horizon" && echo "page $p"; done
# render a page range to PNG
gs -q -dNOPAUSE -dBATCH -sDEVICE=png16m -r110 -dFirstPage=6 -dLastPage=8 -o $S/p%02d.png $PDF
```

Open each PNG with the Read tool and check: no overlapping or clipped elements, text
readable, arrows unambiguous, figure near the text that discusses it, no awkward page
breaks. For a new or reworked figure, also zoom in (`-r200`).

## Accuracy check

Every claim in the changed text and figures must match the code. Use a subagent
(general-purpose) so the check is not anchored on what you wrote. For a large change,
split by section and run several in parallel.

Give the subagent: the line range(s) of the changed sections in
`docs/diffpic_control.tex` (and README sections if changed), and the instruction to check
each factual claim against the repository, not to edit anything, and to return a table:
claim → verified / wrong / not found → evidence (`file:line`). Claims include file,
function, class and argument names; default values (argparse in `src/main_mppi.py`,
`MPPI.__init__`, `src/sim_params.json`); CLI flags and which job script passes them; formulas
against what the code computes; the order of steps in every algorithm box or diagram
against the code path; output file names; numbers from runs against the run folders' `summary.json` / `params.json`. Do not tell it what you expect the answer to be.

Then fix every "wrong" and "not found" item yourself, after confirming it in the code.
