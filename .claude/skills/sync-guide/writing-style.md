# Writing style for diffpic-control documentation

Applies to everything we write for humans: the guide (`docs/diffpic_control.tex`),
`README.md`, run summaries (`docs/runs/`), briefs (`docs/briefs/`) and
`docs/decisions.md`.

## 1. Big picture first, details later

A reader should get the broad idea of a document, or a section, without reading all of it.

- **Document level.** The first part answers: what problem does this solve (keeping the
  two-stream instability at noise level), what the code does about it (MPPI over
  feedback gains on a PIC plant), and how the pieces fit. One overview figure carries
  the main idea. Details, edge cases, options and reference tables come later.
- **Section level.** Open each section with 2–4 sentences that say what the section
  answers and the main point (for example "Elitist acceptance makes MPPI a descent
  method. It does so by ..."). Then the figure, then the details, then the
  implementation (files, functions), then edge cases.
- **Paragraph level.** Put the point in the first sentence. Supporting detail follows.
- Reference material (option tables, constructor defaults, test lists) goes at the end
  or in an appendix, not in the middle of an explanation.
- Do not repeat an explanation. Explain once, in the right place, and cross-reference
  (`Section~\ref{...}`).

## 2. Plain language, correct terms

Write like a clear colleague explaining at a whiteboard. Plain language does not mean
dropping technical terms; it means removing barriers that are not needed.

- Short sentences (aim for 15–25 words). One idea per sentence, one topic per paragraph.
- Active voice with a concrete subject: "MPPI evaluates the averaged plan with one extra
  rollout", not "An extra rollout is performed".
- Verbs, not nominalizations: "compares", not "performs a comparison of".
- Concrete over vague: give the number, the file, the function, the condition.
  "1.9 s per replan on 4 A100 GPUs", not "fast"; "a 20-unit horizon (200 steps)", not
  "a long horizon".
- Define each term at first use, example before formal definition. After that, use
  exactly the same term every time. No synonyms for the same thing (a *replan* is not
  also an "MPC step" or an "optimisation round").
- Use the guide's vocabulary: replan, horizon, nominal plan, sample, rollout, ESS,
  temperature, elitist acceptance, two-scale exploration, noise colour γ, planner view,
  planner ensemble, plant, stationary gains, cost modes, mode energy, control energy,
  e-folding time. Times in units of 1/ω_p. Code names in `\code{}` / `\file{}` /
  backticks, exactly as spelled in the code.
- Expand acronyms at first use (MPPI, PIC, ESS, CIC, LQR). Do not assume the reader has
  read the code.
- Lists for parallel items or steps; tables for comparisons; prose for reasoning.
- Say why, not only what: one clause on the reason for a design choice, with a pointer
  to `docs/decisions.md` when there is more.
- Be inviting: tell the reader when they need a section ("Read this if you change the
  actuator"), and what to skip.
- Avoid: hedging chains ("it may possibly be"), filler ("it is worth noting that"),
  marketing words ("powerful", "seamless"), and walls of text without a figure or list.

## 3. Accuracy

Every factual statement must be checkable against the repository at the time of
writing: file and function names, defaults, CLI options, equations, timings, numbers
from runs (a run folder's `summary.json`, `params.json`, `README.md`; logs). Take
numbers from files, never from memory. Separate observation from interpretation and mark interpretation as such. Say
how many runs a claim rests on ("6/6 MPPI seeds", "7 initial conditions"). If something
is unknown or unverified, say so rather than guess.
