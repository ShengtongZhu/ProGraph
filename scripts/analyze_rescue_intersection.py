#!/usr/bin/env python3
"""Intersection analysis: rescue vs residuals-in-context ablations.

For each (scenario, K) tuple, compare which questions are answered correctly by:
  - full          (both mechanisms enabled)
  - no_rescue     (only residuals-in-context)
  - rescue_only   (only rescue retrieval)

Key question: do rescue and residuals-in-context save OVERLAPPING or DISJOINT
sets of questions? If overlap is high, they are substitutes, not complements.
"""

import json
import sys
from pathlib import Path

RESULTS_DIR = Path("results/memhop")


def load_correct_set(path: Path):
    """Return dict: qa_id -> bool(correct)."""
    d = json.load(open(path))
    return {q["qa_id"]: q["judge_score"] >= 0.5 for q in d["qa_results"]}


def analyze(scenario_id: int):
    full_p = RESULTS_DIR / f"memhop_s{scenario_id:02d}_prograph.json"
    nr_p = RESULTS_DIR / f"memhop_s{scenario_id:02d}_prograph_no_rescue.json"
    ro_p = RESULTS_DIR / f"memhop_s{scenario_id:02d}_prograph_rescue_only.json"

    if not (full_p.exists() and nr_p.exists() and ro_p.exists()):
        print(f"[S{scenario_id:02d}] MISSING files:")
        for p in [full_p, nr_p, ro_p]:
            print(f"  {'OK' if p.exists() else 'MISSING':8s} {p.name}")
        return

    full = load_correct_set(full_p)
    nr = load_correct_set(nr_p)
    ro = load_correct_set(ro_p)

    common = set(full.keys()) & set(nr.keys()) & set(ro.keys())

    full_correct = {q for q in common if full[q]}
    nr_correct = {q for q in common if nr[q]}
    ro_correct = {q for q in common if ro[q]}

    total = len(common)

    both = nr_correct & ro_correct
    only_nr = nr_correct - ro_correct
    only_ro = ro_correct - nr_correct
    neither = common - nr_correct - ro_correct

    rescue_unique = only_ro
    residuals_unique = only_nr

    both_correct_also_full = both & full_correct
    either_correct_also_full = (nr_correct | ro_correct) & full_correct
    full_but_neither = full_correct - nr_correct - ro_correct
    neither_but_full = full_correct & neither

    print(f"\n[S{scenario_id:02d}] n={total}")
    print(f"  full accuracy         : {len(full_correct)/total:.2%}")
    print(f"  no_rescue accuracy    : {len(nr_correct)/total:.2%}")
    print(f"  rescue_only accuracy  : {len(ro_correct)/total:.2%}")
    print(f"  ------------------------------")
    print(f"  both correct          : {len(both):3d}/{total}  ({len(both)/total:.1%})")
    print(f"  only residuals (no_rescue only): {len(only_nr):3d}/{total}  ({len(only_nr)/total:.1%})")
    print(f"  only rescue    (rescue_only)  : {len(only_ro):3d}/{total}  ({len(only_ro)/total:.1%})")
    print(f"  neither correct       : {len(neither):3d}/{total}  ({len(neither)/total:.1%})")
    print(f"  ------------------------------")

    union = nr_correct | ro_correct
    if union:
        print(f"  overlap (both / union): {len(both)/len(union):.1%}  "
              f"[<50%: truly complementary; >80%: substitutes]")

    print(f"  full rescues beyond both single-mechanisms: {len(full_but_neither)}")
    print(f"    (these queries need BOTH residuals+rescue to answer)")

    if union:
        print(f"\n  rescue-unique K breakdown:")
        qa_k = {q["qa_id"]: q["k"] for q in json.load(open(full_p))["qa_results"]}
        for mech_name, mech_set in [("residuals_unique", only_nr), ("rescue_unique", only_ro)]:
            by_k = {}
            for q in mech_set:
                k = qa_k.get(q, "?")
                by_k[k] = by_k.get(k, 0) + 1
            print(f"    {mech_name:20s}: {dict(sorted(by_k.items()))}")

    return {
        "scenario": scenario_id,
        "total": total,
        "full_acc": len(full_correct)/total,
        "nr_acc": len(nr_correct)/total,
        "ro_acc": len(ro_correct)/total,
        "both": len(both),
        "only_nr": len(only_nr),
        "only_ro": len(only_ro),
        "neither": len(neither),
        "overlap_ratio": len(both)/len(union) if union else 0,
        "full_beyond_either": len(full_but_neither),
    }


if __name__ == "__main__":
    print("=" * 70)
    print("MemHop Ablation Intersection Analysis")
    print("=" * 70)

    rows = []
    for s in [1, 2, 3]:
        r = analyze(s)
        if r:
            rows.append(r)

    if rows:
        print("\n" + "=" * 70)
        print("SUMMARY")
        print("=" * 70)
        print(f"{'S':>3} {'n':>4} {'full':>7} {'nr':>7} {'ro':>7} {'both':>5} {'nr!':>4} {'ro!':>4} {'~':>4} {'overlap':>9}")
        for r in rows:
            print(f"{r['scenario']:>3} {r['total']:>4} "
                  f"{r['full_acc']:>7.2%} {r['nr_acc']:>7.2%} {r['ro_acc']:>7.2%} "
                  f"{r['both']:>5d} {r['only_nr']:>4d} {r['only_ro']:>4d} {r['neither']:>4d} "
                  f"{r['overlap_ratio']:>9.1%}")
        print("\nLegend: nr=no_rescue (residuals-only)  ro=rescue_only  "
              "nr!/ro!=only one mechanism  ~=neither")
        print("overlap = both / (nr_correct ∪ ro_correct)")
        print("  <50% → complementary  >80% → substitutes")
