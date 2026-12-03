"""Complete participant bootstrap using the normative engine and common-grid TDI."""
from contextlib import ExitStack
import csv
import shutil
import subprocess
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np

from .bootstrap_common import (
    load_presence, percentiles, read_json, reconstruction_weights, threshold_count, write_json,
)


def density(points, reference, dest):
    """Rasterize the validated 24-point polylines, also for the Stratified comparator."""
    from .science import save_tck

    if len(points) == 0:
        grid = nib.load(reference)
        nib.save(nib.Nifti1Image(np.zeros(grid.shape[:3], np.float32), grid.affine), dest)
        return
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        tck = Path(tmp) / "curves.tck"
        save_tck(tck, points)
        subprocess.run(["tckmap", str(tck), str(dest), "-template", str(reference),
                        "-nthreads", "1", "-quiet"], check=True)


def geometry_and_support(normative, variant):
    geometry = np.load(normative / variant / "geometry.npy", mmap_mode="r")
    matrix = load_presence(normative, variant)
    if geometry.shape != (matrix.shape[1], 24, 3):
        raise ValueError(f"Unexpected nominal geometry dimensions for {variant}")
    return geometry, matrix.sum(axis=0, dtype=np.int64), matrix.shape[0]


def filtered_curves(points, support, n, thresholds):
    yield "master", points
    for t in thresholds:
        yield t, points[support >= threshold_count(n, t)]


def reference(args):
    args.out.mkdir()
    for variant in args.variants:
        pts, support, n = geometry_and_support(args.normative, variant)
        for key, subset in filtered_curves(pts, support, n, args.thresholds):
            density(subset, args.reference, args.out / f"{variant}_{key}.nii.gz")


def map_metrics(nominal_file, current):
    grid, new = nib.load(nominal_file), nib.load(current)
    if grid.shape != new.shape or not np.allclose(grid.affine, new.affine, rtol=0, atol=1e-5):
        raise ValueError("Incompatible bootstrap density grids")
    old = np.asarray(grid.dataobj, dtype=np.float32)
    new = np.asarray(new.dataobj, dtype=np.float32)
    a, b = old > 0, new > 0
    size = int(a.sum() + b.sum())
    tv = .5 * np.abs(new / max(1., new.sum(dtype=np.float64)) -
                      old / max(1., old.sum(dtype=np.float64))).sum(dtype=np.float64)
    return dict(tv=float(tv), dice=float(2 * np.count_nonzero(a & b) / size) if size else None)


def match_resample(pop, anchors, weights, geometric, mdf, endpoint):
    from .science import Tree, mean_resample

    n = len(anchors)
    observed = np.zeros(n, np.int64)
    out_of_bag = np.zeros(n, np.int64)
    sums = np.zeros(anchors.shape, np.float64) if geometric else None
    for i, multiplicity in enumerate(weights):
        points = pop.points(i)
        with Tree(points) as tree:
            ids, _, reverse = tree.query(anchors, mdf, endpoint)
        keep = ids >= 0
        if multiplicity == 0:
            out_of_bag += keep
            continue
        observed += multiplicity * keep
        if geometric:
            matches = points[ids[keep]]
            flip = reverse[keep]
            matches[flip] = matches[flip, ::-1]
            sums[keep] += multiplicity * matches
    if (observed == 0).any():
        raise ValueError("A reconstructed anchor did not match its source participant")
    results = {"stratified": (anchors, anchors, observed, out_of_bag)}
    if geometric:
        mean = (sums / observed[:, None, None]).astype(np.float32)
        screen = mean_resample(mean) if n else mean
        present_g = np.zeros(n, np.int64)
        oob_g = np.zeros(n, np.int64)
        for i, multiplicity in enumerate(weights):
            with Tree(pop.points(i)) as tree:
                ids, _, _ = tree.query(screen, mdf, endpoint)
            if multiplicity:
                present_g += multiplicity * (ids >= 0)
            else:
                oob_g += ids >= 0
        results["geometric"] = (mean, screen, present_g, oob_g)
    return results


def reconstruction(args):
    reconstruction_batch(args, [(args.replicate, args.out)])


def reconstruction_batch(args, outputs):
    """Keep the nominal tree and read-only population open throughout this replicate block."""
    from .science import Population, Tree, mean_resample

    pop = Population(args.prepared)
    with ExitStack() as stack:
        targets = {}
        for variant in args.variants:
            nominal = np.load(args.normative / variant / "geometry.npy", mmap_mode="r")
            target = mean_resample(nominal) if variant == "geometric" and len(nominal) else nominal
            targets[variant] = stack.enter_context(Tree(target))
        for replicate, output in outputs:
            reconstruction_report(args, pop, targets, replicate, output)


def reconstruction_report(args, pop, targets, replicate, output):
    n = len(pop.n)
    weights = reconstruction_weights(n, pop.seed, replicate)
    anchor_seed = pop.seed + 5000 + replicate
    no = int(np.count_nonzero(weights == 0))
    if round(int(np.dot(pop.n, weights)) / n) == 0:
        anchor = np.empty((0, 24, 3), dtype=np.float32)
        n_strata = 0
        # An all-empty draw remains a valid quantitative observation.
        empty_counts = np.zeros(0, np.int64)
        data = {v: (anchor, anchor, empty_counts, empty_counts) for v in args.variants}
    else:
        chosen = pop.select(weights, anchor_seed)
        anchor = chosen["z"]
        n_strata = len(np.unique(chosen["keys"]))
        data = match_resample(pop, anchor, weights, "geometric" in args.variants, args.mdf, args.endpoint)
    report = dict(replicate=replicate, participants=n, master_count=len(anchor),
                  unique_subjects_in_bag=n - no, out_of_bag_subjects=no, n_strata=n_strata,
                  seed=pop.seed, resampling_seed=pop.seed + 201, anchor_seed=anchor_seed,
                  weights=weights.tolist(), mdf=args.mdf, endpoint=args.endpoint, variants={})
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        directory = Path(tmp)
        for variant in args.variants:
            pts, screen, support, oob = data[variant]
            if len(screen):
                # Historical proximity validation uses a 6 mm search, independently of screening MDF.
                _, distance, _ = targets[variant].query(screen, 6., args.endpoint)
            else:
                distance = np.empty(0)
            answer = dict(
                nearest_nominal_mdf_p05_p25_p50_p75_p95_mm=percentiles(distance, [.05, .25, .5, .75, .95]),
                unmatched_fraction_to_nominal_mdf6=float(np.mean(~np.isfinite(distance))) if len(pts) else None,
                mean_oob_support=float(oob.mean() / no) if no and len(pts) else None, counts={}, density={})
            for key, subset in filtered_curves(pts, support, n, args.thresholds):
                current = directory / f"{variant}_{key}.nii.gz"
                density(subset, args.reference, current)
                answer["counts"][key] = len(subset)
                answer["density"][key] = map_metrics(args.maps / current.name, current)
            report["variants"][variant] = answer
    write_json(output, report)


def series_stats(values):
    valid = np.array([x for x in values if x is not None], dtype=np.float64)
    p05, p50, p95 = percentiles(valid, [.05, .5, .95])
    return dict(n_valid=len(valid), mean=float(valid.mean()) if len(valid) else None,
                p05=p05, p50=p50, p95=p95,
                mcse=float(valid.std(ddof=1) / len(valid) ** .5) if len(valid) > 1 else None)


def stopping(previous, final, counts):
    """Prespecified criteria for the 40→50 and 90→100 interim evaluations."""
    checks = []
    for key, nominal in counts.items():
        for stat, tolerance in (("mean", .02), ("p50", .02), ("p05", .05), ("p95", .05), ("mcse", .02)):
            metric = "count_" + key
            value = final[metric][stat] if stat == "mcse" else abs(final[metric][stat] - previous[metric][stat])
            # If the observed count is zero, a relative criterion has no denominator.
            ratio = value / nominal if nominal else None
            checks.append(dict(metric=metric, statistic=stat, relative_change_or_mcse=ratio,
                               limit=tolerance, passed=ratio <= tolerance if ratio is not None else None))
    for metric, cap in (("nearest_mdf_median_mm", .03), ("density_tv_master", .005)):
        a, b = previous[metric]["mean"], final[metric]["mean"]
        change = abs(b - a) if a is not None and b is not None else None
        checks.append(dict(metric=metric, statistic="mean", absolute_change=change,
                           limit=cap, passed=change <= cap if change is not None else None))
    return checks


def reconstruction_summary(paths, args):
    records = sorted(((read_json(p), p) for p in paths), key=lambda item: item[0]["replicate"])
    reps = len(records)
    if [r["replicate"] for r, _ in records] != list(range(1, args.reconstruction_count + 1)):
        raise ValueError("Missing, duplicate or out-of-range reconstruction replicates")
    folder = args.out / "reconstruction"
    folder.mkdir()
    checkpoints = folder / "replicates"
    checkpoints.mkdir()
    first = records[0][0]
    keys = ("master", *args.thresholds)
    for r, path in records:
        if (set(r["variants"]) != set(args.variants) or any(r[k] != first[k] for k in ("participants", "seed", "mdf", "endpoint"))
                or any(set(v["counts"]) != set(keys) for v in r["variants"].values())):
            raise ValueError("Incompatible reconstruction checkpoints")
        shutil.copyfile(path, checkpoints / f"rep_{r['replicate']:04}.json")
    prefixes = sorted({p for p in (5, 10, 20, 30, 40, 50, 60, 75, 90, 100, reps) if p <= reps})
    models = {}
    for v in args.variants:
        _, support, n = geometry_and_support(args.normative, v)
        nominal = {"master": len(support), **{t: int((support >= threshold_count(n, t)).sum()) for t in args.thresholds}}
        values = []
        for r, _ in records:
            result = r["variants"][v]
            values.append({**{"count_" + k: result["counts"][k] for k in keys},
                           **{f"density_{m}_{k}": result["density"][k][m] for k in keys for m in ("dice", "tv")},
                           "nearest_mdf_median_mm": result["nearest_nominal_mdf_p05_p25_p50_p75_p95_mm"][2],
                           "mean_oob_support": result["mean_oob_support"]})
        summaries = {str(p): {k: series_stats([row[k] for row in values[:p]]) for k in values[0]} for p in prefixes}
        evaluations = {}
        for b in (50, 100):
            if b <= reps:
                checks = stopping(summaries[str(b - 10)], summaries[str(b)], nominal)
                outcomes = [x["passed"] for x in checks]
                decision = "failed" if False in outcomes else ("indeterminate" if None in outcomes else "passed")
                evaluations[str(b)] = dict(status=decision, checks=checks)
        models[v] = dict(nominal_counts=nominal, prefixes=summaries, evaluations=evaluations)
    write_json(folder / "convergence.json", dict(
        replicates=reps, prefixes=prefixes, nearest_reference_mdf_cap_mm=6.,
        rule="Compare 40 to 50 and 90 to 100 draws. A zero nominal denominator makes a relative criterion indeterminate.",
        variants=models))
    with (folder / "replicate_metrics.tsv").open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["replicate", "variant", "level", "count", "density_tv", "density_dice",
                         "master_median_nearest_mdf_mm", "master_mean_oob_support", "oob_participants"])
        for r, _ in records:
            for v, model in r["variants"].items():
                for k in keys:
                    writer.writerow([r["replicate"], v, k, model["counts"][k], model["density"][k]["tv"],
                                     model["density"][k]["dice"], model["nearest_nominal_mdf_p05_p25_p50_p75_p95_mm"][2],
                                     model["mean_oob_support"], r["out_of_bag_subjects"]])
