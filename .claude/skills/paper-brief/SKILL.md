---
name: paper-brief
description: Write a self-contained brief of recent algorithm changes and results for the user's separate paper and theory discussions in claude.ai, which cannot see this repository. Use when the user asks for a brief, an update for the paper, a summary to take to the other chat, or what changed since the last brief.
---

# Paper brief

The reader is a separate Claude chat (and the user) with the guide PDF
(`docs/diffpic_control.pdf`) and earlier briefs, but no access to the code or logs.
Everything must be understandable on its own. Follow
`.claude/skills/sync-guide/writing-style.md` (big picture first, plain language,
accuracy).

1. Find the last brief in `docs/briefs/` (create the folder if missing; if there is
   none, cover the state of the project as the guide describes it plus everything
   since the guide's last commit). Cover what happened since then: `git log` since its
   date, `docs/decisions.md`, new entries in `docs/run_log.md` and their summaries in
   `docs/runs/`.
2. Write `docs/briefs/<YYYY-MM-DD>.md`, relative to the repository root:

```markdown
# diffpic-control brief — <date> (since <previous date>)
## In short
3–5 sentences: the most important change and the most important result.
## Algorithm changes
What changed (MPPI, plant, actuator, cost, planner view), in the guide's notation, and
why. Point to guide sections.
## Results
Per run or study: setup (plant config, initial conditions, MPPI seeds, what differs
from the recipe), key numbers (time-mean mode energy, peak field energy, control energy
vs uncontrolled and the G = 1 baseline; time per replan; success count such as 6/6),
one sentence of interpretation, marked as interpretation.
## Figures
File names worth uploading (from run folders, `results/runs/<run>/plots/`), with one line
each on what they show.
## Open questions for theory / the paper
Concrete questions, e.g. about horizon vs payoff time, why the learned gains are below
full cancellation, observation from moments, robustness to model mismatch.
```

3. Keep it under ~2 pages. Use numbers from the run folders (`summary.json`,
   `params.json`, `README.md`), logs and the code, never from memory. Before handing it over, check every number and every
   claim about the code against its source (file and line, or result file); for a long
   brief, give that check to a general-purpose subagent with the brief's path, and fix
   what it finds.
4. Tell me which files (brief, guide PDF, figures) to upload to the claude.ai Project.
