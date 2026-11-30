// Run the solver of docs/berk_breizman_explorer.html headless (Node), for src/bb_explorer_comparison.py.
//
// The solver block is read from the HTML at run time (between the "solver" and "diagnostics"
// banners), so this always runs the explorer's current code. Each case reproduces the page's
// loop: reset (g = 0, A = A0), step(wb > 3 ? 0.02 : 0.04), sample A every DS = 0.2, stop when the
// trapping width 2 omega_b exceeds 0.8 L or A is not finite.
//
// usage: node bb_explorer_harness.js <explorer.html> <cases.json> <out.json>
//   cases.json: [{"id": ..., "gd": ..., "na": ..., "nf": ..., "nd": ..., "T": ..., "A0": ...}, ...]
//   out.json:   [{"id": ..., "t": [...], "Ar": [...], "Ai": [...], "stopped": bool}, ...]
const fs = require("fs");
const [html, casesPath, outPath] = process.argv.slice(2);
const src = fs.readFileSync(html, "utf8");
const a = src.indexOf("/* ---------- solver ---------- */");
const b = src.indexOf("/* ---------- diagnostics ---------- */");
if (a < 0 || b < 0) throw new Error("solver banners not found in " + html);
const solver = new Function(src.slice(a, b) + "\nreturn {S, step, L};")();
const DS = 0.2;

const out = [];
for (const c of JSON.parse(fs.readFileSync(casesPath, "utf8"))) {
  const {S, step, L} = solver;
  S.g.fill(0); S.Ar = c.A0; S.Ai = 0; S.t = 0;
  S.p = {gd: c.gd, na: c.na, nf: c.nf, nd: c.nd};
  const t = [], Ar = [], Ai = [];
  let nextS = DS, stopped = false;          // first sample after the first DS (as A after steps)
  while (S.t < c.T - 1e-9) {
    const wb = Math.sqrt(Math.hypot(S.Ar, S.Ai));
    step(wb > 3 ? 0.02 : 0.04);
    while (S.t >= nextS - 1e-9) { t.push(S.t); Ar.push(S.Ar); Ai.push(S.Ai); nextS += DS; }
    const wb1 = Math.sqrt(Math.hypot(S.Ar, S.Ai));
    if (2 * wb1 > 0.8 * L || !isFinite(wb1)) { stopped = true; t.push(S.t); Ar.push(S.Ar); Ai.push(S.Ai); break; }
  }
  out.push({id: c.id, t, Ar, Ai, stopped});
}
fs.writeFileSync(outPath, JSON.stringify(out));
