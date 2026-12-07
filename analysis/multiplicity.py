"""Multiplicity correction across every hypothesis the project tests.

The stages and wrap-up items report 94 state-clustered tests, 91 of them
distinct. Nothing so far corrects for that, so a reader is entitled to ask how
many of the significant cells would survive if the family of tests were
accounted for, and whether the headline action-resolution penalty is one of
them. It is: 47 of the 53 significant cells survive, and all six casualties are
oracle-belief cells, the channel already identified as a transform artifact.

Two corrections are applied, in the hierarchy the pre-registration's binding
criterion implies:

* Holm-Bonferroni WITHIN each family. A family is one question asked across a
  grid of specifications, so its members are near-replicates of each other and
  controlling the family-wise error rate is the right target. Holm is used
  rather than Bonferroni because it is uniformly more powerful and needs no
  independence assumption, which matters here: the cells share draws, share a
  calibration and are positively dependent by construction.
* Benjamini-Hochberg ACROSS families, on each family's Holm-adjusted minimum.
  Across questions a false-discovery criterion is the honest one -- the families
  are not near-replicates and demanding family-wise control over all of them at
  once would be a criterion no realistic effect could meet.

Two separate limits bound what any correction can show, and both are reported
rather than hidden:

* The state-clustered sign-flip p is floored at 1/(1 + replicates). At the
  published 10,000 replicates that is 9.999e-05, and 44 of the 91 distinct
  tests sit exactly on it, so their true p is unknown and Holm's multiplier
  cannot be assessed on them. For the 22 contrasts whose per-state draws were
  saved, this script re-runs the test at 1,000,000 replicates, pushing the floor
  to 1.0e-06; the refined values stay on the new floor, so those statistics are
  more extreme than a million sign assignments, not merely than ten thousand.
  Stage 3, Stage 2, Item 1 and Item 3 wrote only summary tables, so their 69
  cells keep the 10,000-replicate floor and the correction on them is an upper
  bound on the true p, not a value.
* The draw-level exact sign-flip over 16 paired draws has a floor of
  2/2**16 = 3.052e-05 that no amount of computation can lower: it enumerates,
  it does not sample. That floor is a property of having run 16 draws.

Deduplication matters more than the correction itself, and the two kinds of
repeat are handled differently on purpose.

WITHIN a family, a repeated estimate is collapsed. `base_m0` and `both_ends_m0`
are provably the same function at m = 0 (pre-registration amendment 3), so they
produce bit-identical estimates; letting a mathematical identity count twice
would inflate Holm's multiplier and make the correction look harsher than the
evidence warrants. Collapsed rows are written out for audit.

ACROSS families, a repeated estimate is counted and kept. The m = 0 and
m = 0.4314 action cells recur in Stage 2, Stage 3 and Item 3 because each grid
varies a different axis -- mobility, specification, iteration budget -- around a
shared corner. Deleting that corner from two of the three grids would damage
each grid's own robustness claim, so the repeats stay and are reported instead:
the distinct-hypothesis count is not a count of independent facts, and
`cross_family_repeat` marks every row involved.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

#: The repository root. Defaults to this script's parent directory so the
#: script runs as `python analysis/<name>.py` from anywhere; an explicit path
#: may still be passed as the first argument.
ROOT = (Path(sys.argv[1]).resolve() if len(sys.argv) > 1
        else Path(__file__).resolve().parents[1])
if not (ROOT / "epidemic").is_dir():
    raise SystemExit(f"{ROOT} is not the repository root: no epidemic/ package")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from epidemic.paired_tests import ALPHA, state_sign_flip_randomization  # noqa: E402

OUT = ROOT / "outputs/multiplicity"
REFINED_REPLICATES = 1_000_000

#: Floor of the draw-level exact sign-flip: both tails of 16 paired draws.
EXACT_DRAW_FLOOR = 2 / 2 ** 16

#: Tables holding the primary (state-clustered) p-value, with the family each
#: row belongs to. A family is one question across a grid of specifications.
SOURCES = [
    dict(path="outputs/stage3_specification/inference.csv", source="stage3",
         p_column="state_p", family_from="factor", label_from="cell"),
    dict(path="outputs/item1_mobility_proxy/inference.csv", source="item1",
         p_column="state_p", family_from="factor", label_from="cell"),
    dict(path="outputs/stage2_mobility/inference_by_mobility.csv", source="stage2",
         p_column="state_p", family_from="factor", label_from="mobility_share"),
    dict(path="outputs/item3_convergence/summary.csv", source="item3",
         p_column="action_state_p", family_from=None, label_from="iterations",
         family="action", difference_column="action_penalty",
         contrast="state_action_state_vs_state_mean"),
    dict(path="outputs/phase2_state_resolution/inference.csv", source="phase2",
         p_column="p_value", family_from="factor", label_from="contrast"),
    dict(path="outputs/phase1_clustered/clustered_inference.csv", source="phase1",
         p_column="p_value", family_from=None, label_from="contrast",
         family="planner comparison"),
    dict(path="outputs/phase2_cold_baseline/cold_inference.csv", source="phase2_cold",
         p_column="p_value", family_from=None, label_from="contrast",
         family="planner comparison (cold start)"),
]

#: Saved per-state draw arrays, which are what make a refined re-run possible.
#: Each entry maps an arm name in the .npz to the column used in the contrast.
PER_STATE = {
    "phase1": "outputs/phase1_clustered/per_state_infections.npz",
    "phase2": "outputs/phase2_state_resolution/per_state_infections.npz",
    "phase2_cold": "outputs/phase2_cold_baseline/per_state_infections.npz",
}


def holm(p_values):
    """Holm-Bonferroni adjusted p-values, in the order given.

    Step-down over the sorted p-values: the j-th smallest is multiplied by
    (m - j), then the sequence is made monotone so an adjusted p can never fall
    below a smaller raw one. Capped at 1. Controls the family-wise error rate
    under arbitrary dependence, which is required here because the cells share
    draws and a calibration.
    """
    p_values = np.asarray(p_values, dtype=float)
    m = len(p_values)
    if m == 0:
        return np.array([])
    order = np.argsort(p_values)
    adjusted = np.empty(m)
    running = 0.
    for rank, index in enumerate(order):
        running = max(running, (m - rank) * p_values[index])
        adjusted[index] = min(1., running)
    return adjusted


def benjamini_hochberg(p_values):
    """BH adjusted p-values (q-values), in the order given.

    Step-up over the sorted p-values: the j-th smallest of m is multiplied by
    m / j, then made monotone from the largest down. Controls the false
    discovery rate.
    """
    p_values = np.asarray(p_values, dtype=float)
    m = len(p_values)
    if m == 0:
        return np.array([])
    order = np.argsort(p_values)
    adjusted = np.empty(m)
    running = 1.
    for rank in range(m - 1, -1, -1):
        index = order[rank]
        running = min(running, m * p_values[index] / (rank + 1))
        adjusted[index] = min(1., running)
    return adjusted


def load_registry():
    """One row per reported state-clustered test, before deduplication."""
    rows = []
    for spec in SOURCES:
        frame = pd.read_csv(ROOT / spec["path"])
        if "test" in frame.columns:
            # The battery tables hold five tests per contrast; the pre-registered
            # criterion names the state-clustered one as primary.
            frame = frame[frame["test"] == "state_sign_flip_randomization"]
        difference_column = spec.get("difference_column") or (
            "difference" if "difference" in frame.columns else "mean_difference")
        for _, row in frame.iterrows():
            rows.append(dict(
                source=spec["source"],
                family=(f"{spec['source']}:{row[spec['family_from']]}"
                        if spec["family_from"] else f"{spec['source']}:{spec['family']}"),
                label=str(row[spec["label_from"]]),
                contrast=str(spec.get("contrast")
                              or row.get("contrast", spec.get("family", ""))),
                difference=float(row[difference_column]),
                p_raw=float(row[spec["p_column"]]),
            ))
    return pd.DataFrame(rows)


def deduplicate(registry):
    """Collapse rows that are the same hypothesis reached from different tables.

    Two rows are the same hypothesis when they report a bit-identical estimate
    for the same contrast within the same family. That is a deliberately strict
    rule: two genuinely different specifications do not agree to the last bit of
    a float, so it catches the m = 0 mechanism identity and the repeated base
    cells without ever merging distinct cells.
    """
    key = ["family", "contrast", "difference"]
    first = registry.drop_duplicates(subset=key, keep="first").copy()
    duplicates = registry[registry.duplicated(subset=key, keep="first")].copy()
    if not duplicates.empty:
        survivors = first.set_index(key)["label"]
        duplicates["duplicate_of"] = [
            survivors.loc[(row.family, row.contrast, row.difference)]
            for row in duplicates.itertuples()]
    return first.reset_index(drop=True), duplicates.reset_index(drop=True)


def mark_cross_family_repeats(unique):
    """Flag estimates that recur in more than one family.

    These are kept, not collapsed -- see the module docstring -- but the reader
    needs to know that the distinct-hypothesis count is not a count of
    independent facts. Returns the frame with a boolean column added and the
    list of repeated (contrast, estimate) groups for the manifest.
    """
    sizes = unique.groupby(["contrast", "difference"])["family"].transform("nunique")
    unique["cross_family_repeat"] = sizes > 1
    groups = [dict(contrast=contrast, difference=float(difference),
                   families=sorted(block.family.unique()))
              for (contrast, difference), block
              in unique[unique.cross_family_repeat].groupby(["contrast", "difference"])]
    return unique, groups


def refine(registry):
    """Re-run the state-clustered test at 1,000,000 replicates where possible.

    Only contrasts whose per-state draw arrays were saved can be refined. The
    contrast name encodes the two arms as `<treatment>_vs_<control>`, and both
    must be present in that experiment's .npz.
    """
    refined = {}
    for source, relative in PER_STATE.items():
        path = ROOT / relative
        if not path.exists():
            continue
        with np.load(path, allow_pickle=False) as archive:
            arms = {name: archive[name] for name in archive.files if name != "states"}
        for contrast in registry.loc[registry.source == source, "contrast"].unique():
            if "_vs_" not in contrast:
                continue
            treatment, _, control = contrast.partition("_vs_")
            if treatment not in arms or control not in arms:
                continue
            result = state_sign_flip_randomization(
                arms[treatment], arms[control], replicates=REFINED_REPLICATES)
            refined[(source, contrast)] = result["p_value"]
            print(f"  refined {source:<12} {contrast:<44} "
                  f"p={result['p_value']:.3e}", flush=True)
    return refined


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    registry = load_registry()
    print(f"reported state-clustered tests: {len(registry)}")

    unique, duplicates = deduplicate(registry)
    print(f"distinct hypotheses:            {len(unique)} "
          f"({len(duplicates)} duplicate rows collapsed)")
    at_floor = int((unique.p_raw <= 1 / 10001 + 1e-12).sum())
    print(f"sitting on the 10,000-replicate floor: {at_floor}")

    unique, repeat_groups = mark_cross_family_repeats(unique)
    print(f"estimates recurring across families:   {len(repeat_groups)} "
          f"({int(unique.cross_family_repeat.sum())} rows), kept and reported")

    print(f"\nrefining at {REFINED_REPLICATES:,} replicates "
          f"(floor {1 / (1 + REFINED_REPLICATES):.1e}):", flush=True)
    refined = refine(unique)
    unique["p_refined"] = [
        refined.get((row.source, row.contrast), np.nan) for row in unique.itertuples()]
    unique["refinable"] = unique.p_refined.notna()
    # Where no per-state draws survive, the published floor is the best available
    # value, so the correction on those cells is an upper bound on the true p.
    unique["p_primary"] = unique.p_refined.where(unique.refinable, unique.p_raw)
    unique["floor"] = np.where(unique.refinable,
                               1 / (1 + REFINED_REPLICATES), 1 / 10001)
    unique["on_floor"] = unique.p_primary <= unique.floor + 1e-12

    # Holm within each family.
    unique["p_holm"] = np.nan
    for family, block in unique.groupby("family"):
        unique.loc[block.index, "p_holm"] = holm(block.p_primary.to_numpy())
    unique["family_size"] = unique.groupby("family")["family"].transform("size")
    unique["significant_raw"] = unique.p_primary < ALPHA
    unique["significant_holm"] = unique.p_holm < ALPHA

    # Benjamini-Hochberg across families, on each family's Holm-adjusted minimum.
    families = (unique.groupby("family")
                .agg(tests=("p_holm", "size"), p_family=("p_holm", "min"),
                     significant_holm=("significant_holm", "sum"))
                .reset_index())
    families["q_across_families"] = benjamini_hochberg(families.p_family.to_numpy())
    families["family_significant"] = families.q_across_families < ALPHA

    # Sensitivity: pooled BH over every distinct hypothesis, ignoring families.
    unique["q_pooled"] = benjamini_hochberg(unique.p_primary.to_numpy())
    unique["significant_pooled"] = unique.q_pooled < ALPHA

    columns = ["source", "family", "label", "contrast", "difference", "p_raw",
               "p_refined", "refinable", "p_primary", "on_floor", "family_size",
               "cross_family_repeat", "p_holm", "q_pooled", "significant_raw",
               "significant_holm", "significant_pooled"]
    unique[columns].to_csv(OUT / "hypotheses.csv", index=False)
    families.to_csv(OUT / "families.csv", index=False)
    if not duplicates.empty:
        duplicates.to_csv(OUT / "collapsed_duplicates.csv", index=False)

    print("\n=== families: Holm within, BH across ===")
    print(families.to_string(index=False))

    survived = unique[unique.significant_holm]
    lost = unique[unique.significant_raw & ~unique.significant_holm]
    print(f"\nsignificant before correction: {int(unique.significant_raw.sum())}"
          f" of {len(unique)}")
    print(f"surviving Holm within family:  {len(survived)}")
    print(f"lost to the correction:        {len(lost)}")
    if not lost.empty:
        print(lost[["family", "label", "difference", "p_primary", "p_holm"]]
              .to_string(index=False))

    print("\n=== the action-resolution families ===")
    action = unique[unique.family.str.contains("action")]
    print(action[["family", "label", "difference", "p_primary", "p_holm",
                  "significant_holm"]].to_string(index=False))

    (OUT / "manifest.json").write_text(json.dumps(dict(
        alpha=ALPHA,
        reported_tests=int(len(registry)),
        distinct_hypotheses=int(len(unique)),
        duplicates_collapsed=int(len(duplicates)),
        cross_family_repeats=len(repeat_groups),
        cross_family_repeat_rows=int(unique.cross_family_repeat.sum()),
        cross_family_repeat_detail=repeat_groups,
        refined_replicates=REFINED_REPLICATES,
        refined_floor=1 / (1 + REFINED_REPLICATES),
        published_floor=1 / 10001,
        refinable=int(unique.refinable.sum()),
        not_refinable=int((~unique.refinable).sum()),
        on_floor_after_refinement=int(unique.on_floor.sum()),
        exact_draw_floor=EXACT_DRAW_FLOOR,
        significant_raw=int(unique.significant_raw.sum()),
        significant_holm=int(unique.significant_holm.sum()),
        significant_pooled_bh=int(unique.significant_pooled.sum()),
        families_significant=int(families.family_significant.sum()),
        families=int(len(families)),
        within_family="Holm-Bonferroni, family-wise error rate, arbitrary dependence",
        across_families="Benjamini-Hochberg on each family's Holm-adjusted minimum",
        note="cells from stage2, stage3, item1 and item3 keep the 10,000-replicate "
             "floor because only summary tables were written; their corrected p is "
             "an upper bound. The 16-draw exact sign-flip floor of 3.052e-05 cannot "
             "be lowered by computation.",
    ), indent=2))
    print(f"\nwrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
