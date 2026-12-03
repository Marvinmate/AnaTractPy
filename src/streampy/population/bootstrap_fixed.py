"""Fixed-geometry presence intervals and fixed-anchor local-mean uncertainty."""
import csv
import gzip
import warnings

import numpy as np

from .bootstrap_common import (
    draw_weight_block, draw_weights, load_presence, percentiles, read_json, threshold_count, write_json,
)


def summarize_counts(counts, nominal, n, limits, prefixes):
    replicate_counts = np.empty((len(counts), len(limits)), np.int64)
    agreements = np.empty((len(prefixes), len(limits)), np.int64)
    for j, limit in enumerate(limits):
        retained = counts >= limit
        replicate_counts[:, j] = retained.sum(axis=1)
        equal = retained == (nominal >= limit)
        agreements[:, j] = [equal[:p].sum(dtype=np.int64) for p in prefixes]
    bounds = np.stack([np.quantile(counts[:p] / n, [.025, .975], axis=0) for p in prefixes])
    return bounds.astype(np.float32), replicate_counts, agreements


def geometric_draw_distances(prepared, indices, flips, section, nominal, weights):
    n, m = indices.shape[0], len(nominal)
    points = np.zeros((n, m, 24, 3), dtype=np.float32)
    hit = np.empty((n, m), dtype=bool)
    for i in range(n):
        ids = indices[i, section]
        hit[i] = ids >= 0
        keep = hit[i]
        if keep.any():
            original = np.load(prepared / f"{i:06}" / "points.npy", mmap_mode="r")
            selected = original[ids[keep]]
            reverse = flips[i, section][keep].astype(bool)
            selected[reverse] = selected[reverse, ::-1]
            points[i, keep] = selected
    contributors = weights @ hit.astype(np.float32)
    means = (weights @ points.reshape(n, -1)).reshape(-1, m, 24, 3)
    means /= np.maximum(contributors, 1)[:, :, None, None]
    gaps = np.linalg.norm(means - nominal, axis=3)
    empty = contributors == 0
    distances = np.stack((gaps.mean(axis=2), gaps[:, :, [0, -1]].max(axis=2)))
    distances[:, empty] = np.nan
    return distances


def displacement_percentiles(distances, prefixes):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)
        return np.stack([np.nanquantile(distances[:, :p], .95, axis=1) for p in prefixes])


def fixed(args):
    methods = args.variants
    presence = [load_presence(args.normative, m) for m in methods]
    n, m = presence[0].shape
    if any(h.shape != (n, m) for h in presence):
        raise ValueError("Variant shapes disagree")
    seed = read_json(args.prepared / "seed.json")["seed"]
    weights = draw_weight_block(n, seed + 401, args.first, args.replicates).astype(np.float32)
    args.out.mkdir()
    metadata = dict(variants=methods, participants=n, master=m, seed=seed,
                    first=args.first, replicates=args.replicates)
    counts = np.lib.format.open_memmap(args.out / "counts.npy", mode="w+", dtype=np.min_scalar_type(n),
                                        shape=(len(methods), args.replicates, m))
    has_geometry = "geometric" in methods
    if has_geometry:
        indices = np.load(args.normative / "fit_indices.npy", mmap_mode="r")
        flips = np.load(args.normative / "fit_reverse.npy", mmap_mode="r")
        mean = np.load(args.normative / "geometric" / "geometry.npy", mmap_mode="r")
        if indices.shape != (n, m) or flips.shape != (n, m) or mean.shape != (m, 24, 3):
            raise ValueError("Nominal geometric caches have inconsistent dimensions")
        distances = np.lib.format.open_memmap(args.out / "distances.npy", mode="w+", dtype=np.float32,
                                               shape=(2, args.replicates, m))
    # Keep per-subject original points and resampled local means within the memory budget.
    bytes_per_curve = 288 * (n + 4 * args.replicates) if has_geometry else 16 * (n + args.replicates)
    block = max(1, min(2048, (160 << 20) // bytes_per_curve))
    for begin in range(0, m, block):
        section = slice(begin, min(begin + block, m))
        for j, matrix in enumerate(presence):
            counts[j, :, section] = weights @ matrix[:, section].astype(np.float32)
        if has_geometry:
            distances[:, :, section] = geometric_draw_distances(
                args.prepared, indices, flips, section, mean[section], weights)
    counts.flush()
    if has_geometry:
        distances.flush()
    write_json(args.out / "block.json", metadata)


def fixed_summary(paths, args):
    blocks = sorted(((read_json(p / "block.json"), p) for p in paths), key=lambda item: item[0]["first"])
    meta = blocks[0][0]
    n, m, reps = meta["participants"], meta["master"], args.fixed_count
    prefixes = sorted({p for p in (64, 128, 256, 512, 1000, reps) if p <= reps})
    if list(args.variants) != meta["variants"]:
        raise ValueError("Fixed bootstrap variants disagree")
    previous = 0
    method_count = len(args.variants)
    geometric = "geometric" in args.variants
    for item, path in blocks:
        if (any(item[k] != meta[k] for k in ("variants", "participants", "master", "seed"))
                or item["first"] != previous + 1 or item["replicates"] < 1):
            raise ValueError("Overlapping, missing or incompatible fixed bootstrap draws")
        previous += item["replicates"]
        shape = (method_count, item["replicates"], m)
        if np.load(path / "counts.npy", mmap_mode="r").shape != shape:
            raise ValueError("Incomplete fixed bootstrap counts")
        if geometric and np.load(path / "distances.npy", mmap_mode="r").shape != (2, *shape[1:]):
            raise ValueError("Incomplete fixed bootstrap geometric displacements")
    if previous != reps or reps < 1:
        raise ValueError("Incomplete fixed bootstrap replicate coverage")
    presence = [load_presence(args.normative, v) for v in args.variants]
    if any(h.shape != (n, m) for h in presence):
        raise ValueError("Fixed bootstrap disagrees with nominal population")
    labels = args.thresholds
    limits = [threshold_count(n, t) for t in labels]
    totals = np.zeros((method_count, reps, len(labels)), dtype=np.int64)
    retention = np.empty((method_count, len(labels), m), dtype=np.float32)
    agreement = np.zeros((method_count, len(prefixes), len(labels)), dtype=np.int64)
    bounds = np.empty((method_count, len(prefixes), 2, m), dtype=np.float32)
    geometry = np.empty((len(prefixes), 2, m if geometric else 0), dtype=np.float32)
    empty = np.empty(m if geometric else 0, dtype=np.float32)
    # Read contiguous anchor ranges from all draw blocks with only one file open at a time.
    stride = max(1, min(1024, (96 << 20) // (40 * reps + n)))
    for begin in range(0, m, stride):
        end = min(m, begin + stride)
        section = slice(begin, end)
        for j, matrix in enumerate(presence):
            counts = np.empty((reps, end - begin), np.float32)
            for item, path in blocks:
                start = item["first"] - 1
                counts[start:start + item["replicates"]] = np.load(path / "counts.npy", mmap_mode="r")[j, :, section]
            nominal = matrix[:, section].sum(axis=0, dtype=np.int64)
            for level, minimum in enumerate(limits):
                retention[j, level, section] = np.mean(counts >= minimum, axis=0)
            b, rc, ag = summarize_counts(counts, nominal, n, limits, prefixes)
            bounds[j, :, :, section] = b
            totals[j] += rc
            agreement[j] += ag
        if geometric:
            distances = np.empty((2, reps, end - begin), np.float32)
            for item, path in blocks:
                start = item["first"] - 1
                distances[:, start:start + item["replicates"]] = np.load(path / "distances.npy", mmap_mode="r")[:, :, section]
            geometry[:, :, section] = displacement_percentiles(distances, prefixes)
            empty[section] = (~np.isfinite(distances[0])).mean(axis=0)
    folder = args.out / "fixed"
    folder.mkdir()
    np.savez_compressed(folder / "participant_weights.npz",
                        weights=draw_weights(n, meta["seed"] + 401, reps))
    result = {"participants": n, "replicates": prefixes[-1], "seed": meta["seed"] + 401,
              "participant_order": "same as the normative presence matrix", "prefixes": {}}
    for pidx, p in enumerate(prefixes):
        variants = {}
        for j, variant in enumerate(args.variants):
            sample = totals[j, :p]
            discrepancy = np.abs(bounds[j, -1] - bounds[j, pidx]).max(axis=0)
            variants[variant] = dict(
                frequency_interval_max_bound_change_vs_final_pp_p50_p95=percentiles(100 * discrepancy, [.50, .95]),
                frequency_interval_median_width_pp=float(100 * np.median(bounds[j, pidx, 1] - bounds[j, pidx, 0])) if m else None,
                per_threshold={t: dict(
                    mean_passing=float(sample[:, k].mean()),
                    count_percentiles_025_50_975=percentiles(sample[:, k], [.025, .5, .975]),
                    mean_mcse=float(sample[:, k].std(ddof=1) / p ** .5) if p > 1 else None,
                    membership_agreement=float(agreement[j, pidx, k] / (p * m)) if m else None)
                    for k, t in enumerate(args.thresholds)})
        if "geometric" in args.variants:
            for k, label in enumerate(("mean_displacement", "maximum_endpoint_displacement")):
                variants["geometric"][label + "_p95_across_anchors_p50_p95_mm"] = percentiles(geometry[pidx, k], [.5, .95])
        result["prefixes"][str(p)] = variants
    write_json(folder / "convergence.json", result)
    with gzip.open(folder / "per_streamline_intervals.tsv.gz", "wt", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        columns = ["master_index_0", *(f"{v}_frequency_{q}" for v in args.variants for q in ("p025", "p975"))]
        vectors = [bounds[j, -1, k] for j in range(len(args.variants)) for k in (0, 1)]
        columns.extend(f"{v}_probability_retained_{t}" for v in args.variants for t in labels)
        vectors.extend(retention[j, k] for j in range(method_count) for k in range(len(labels)))
        if "geometric" in args.variants:
            columns += ["geometry_mean_displacement_p95_mm", "geometry_max_endpoint_displacement_p95_mm", "fraction_without_contributor"]
            vectors += [*geometry[-1], empty]
        writer.writerow(columns)
        writer.writerows(zip(range(m), *vectors))
    with (folder / "per_replicate_counts.tsv").open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["replicate", *(f"{v}_{t}" for v in args.variants for t in args.thresholds)])
        writer.writerows(zip(range(1, prefixes[-1] + 1), *(totals[j, :, k] for j in range(len(args.variants))
                                                            for k in range(len(args.thresholds)))))
