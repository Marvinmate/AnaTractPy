"""NeuroLines microstructure operations."""
from __future__ import annotations
from .io import read_tsv_records, manifest_inputs

import csv
import json
import shutil
import subprocess
from pathlib import Path
from functools import lru_cache
import nibabel as nib
import numpy as np
import pandas as pd
import math


BUNDLES = ["ATR", "STR", "PTR", "ITR", "OTHER"]


METRICS = ["FA", "MD", "RD", "AD"]


def load_image(path: Path, reference=None) -> np.ndarray:
    image = nib.load(str(path))
    if len(image.shape) != 3 or not np.isfinite(image.affine).all():
        raise ValueError(f"Invalid native image geometry: {path}")
    if reference is not None and (
        image.shape != reference.shape or not np.allclose(
            image.affine, reference.affine, atol=1e-5, rtol=0
        )
    ):
        raise ValueError(f"Native image grid differs from reference: {path}")
    return image.get_fdata(dtype=np.float32)


def tck_count(path: Path | None) -> float:
    if path is None or not path.exists():
        return np.nan
    try:
        output = subprocess.check_output(
            ["tckinfo", str(path)],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return np.nan

    for line in output.splitlines():
        if "count:" not in line:
            continue
        try:
            return int(line.split("count:")[-1].strip())
        except ValueError:
            return np.nan
    return np.nan


def safe_mean(values: np.ndarray) -> float:
    return float(np.mean(values)) if values.size else np.nan


def safe_median(values: np.ndarray) -> float:
    return float(np.median(values)) if values.size else np.nan


def safe_std(values: np.ndarray) -> float:
    return float(np.std(values)) if values.size else np.nan


def safe_weighted(values: np.ndarray, weights: np.ndarray) -> float:
    if not values.size:
        return np.nan
    denominator = np.sum(weights)
    if denominator == 0:
        return np.nan
    return float(np.sum(values * weights) / denominator)


def bundle_name_from_path(path: Path) -> str | None:
    name = path.name
    for bundle in BUNDLES:
        if f"_tract-thalamus_{bundle}" in name:
            return bundle
    return None


def add_structure(
    rows: list[dict[str, object]],
    metric_data: dict[str, np.ndarray],
    subject: str,
    session: str,
    structure: str,
    structure_type: str,
    density_path: Path | None,
    tck_path: Path | None = None,
    anatomical_mask_path: Path | None = None,
    anatomical_mask_data: np.ndarray | None = None,
    known_count: int | None = None,
    reference=None,
) -> None:
    if density_path is None or not density_path.exists():
        return

    density = load_image(density_path, reference)
    if not np.isfinite(density).all() or np.any(density < 0):
        raise ValueError(f"Non-finite or negative native density: {density_path}")
    projection_mask = density > 0

    row: dict[str, object] = {
        "subject": subject,
        "session": session,
        "structure": structure,
        "structure_type": structure_type,
        "source_tck_file": str(tck_path) if tck_path is not None else "",
        "source_density_file": str(density_path),
        "source_anatomical_mask_file": str(anatomical_mask_path) if anatomical_mask_path is not None else "",
        "streamline_count": known_count if known_count is not None else tck_count(tck_path),
        "anatomical_voxel_count": np.nan,
        "nucleus_visited_voxels": np.nan,
        "nucleus_density_sum": np.nan,
        "nucleus_max_density": np.nan,
        "projection_visited_voxels": int(np.count_nonzero(projection_mask)),
        "projection_density_sum": float(np.sum(density[projection_mask])),
        "projection_max_density": float(np.max(density)) if density.size else np.nan,
    }

    if anatomical_mask_data is not None:
        anatomical_mask = anatomical_mask_data > 0
        row["anatomical_voxel_count"] = int(np.count_nonzero(anatomical_mask))
        nucleus_density_values = density[anatomical_mask]
        row["nucleus_visited_voxels"] = int(np.count_nonzero(nucleus_density_values > 0))
        row["nucleus_density_sum"] = float(np.sum(nucleus_density_values))
        row["nucleus_max_density"] = float(np.max(nucleus_density_values)) if nucleus_density_values.size else np.nan
    else:
        anatomical_mask = None

    projection_weights = density[projection_mask]
    for metric_name, metric_image in metric_data.items():
        projection_values = metric_image[projection_mask]
        row[f"{metric_name}_projection_mean"] = safe_mean(projection_values)
        row[f"{metric_name}_projection_median"] = safe_median(projection_values)
        row[f"{metric_name}_projection_std"] = safe_std(projection_values)
        row[f"{metric_name}_projection_weighted_mean"] = safe_weighted(projection_values, projection_weights)

        if anatomical_mask is not None:
            nucleus_values = metric_image[anatomical_mask]
            row[f"{metric_name}_nucleus_mean"] = safe_mean(nucleus_values)
            row[f"{metric_name}_nucleus_median"] = safe_median(nucleus_values)
            row[f"{metric_name}_nucleus_std"] = safe_std(nucleus_values)
            row[f"{metric_name}_nucleus_density_weighted_mean"] = safe_weighted(nucleus_values, nucleus_density_values)
        else:
            row[f"{metric_name}_nucleus_mean"] = np.nan
            row[f"{metric_name}_nucleus_median"] = np.nan
            row[f"{metric_name}_nucleus_std"] = np.nan
            row[f"{metric_name}_nucleus_density_weighted_mean"] = np.nan

    rows.append(row)


def write_map_plan(
    metric_paths: dict[str, Path],
    structures: dict[str, dict[str, Path | None]],
    output_dir: Path,
    map_workdir: Path,
) -> None:
    projection_dir = output_dir / "maps_projection"
    nucleus_dir = output_dir / "maps_nucleus"
    final_dir = output_dir / "MAP_for_connectome"

    projection_dir.mkdir(parents=True, exist_ok=True)
    nucleus_dir.mkdir(parents=True, exist_ok=True)
    for category in ("total_tractogram", "radiations", "thalamic_nuclei"):
        (final_dir / category).mkdir(parents=True, exist_ok=True)

    map_workdir.mkdir(parents=True, exist_ok=True)
    batches = {}
    with (map_workdir / "maps.tsv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["mask", "metric", "raw", "output", "published"])
        index = 0
        for metric_name, metric_path in metric_paths.items():
            for structure, files in structures.items():
                density_path = files.get("density")
                if not isinstance(density_path, Path) or not density_path.exists():
                    continue
                projection = projection_dir / f"{structure}_{metric_name}_projection_map.nii.gz"
                category = "total_tractogram" if structure.startswith("GLOBAL_") else (
                    "radiations" if structure.startswith("TRACT_") else "thalamic_nuclei"
                )
                published = final_dir / category / projection.name.replace("_projection_map", "_map")
                writer.writerow([density_path, metric_path, map_workdir / f"{index:04d}.nii.gz", projection, published])
                batches.setdefault(str(density_path), []).append([index, list(metric_paths).index(metric_name)])
                index += 1
                mask_path = files.get("mask_path")
                if isinstance(mask_path, Path) and mask_path.exists():
                    nucleus = nucleus_dir / f"{structure}_{metric_name}_nucleus_map.nii.gz"
                    writer.writerow([mask_path, metric_path, map_workdir / f"{index:04d}.nii.gz", nucleus, ""])
                    batches.setdefault(str(mask_path), []).append([index, list(metric_paths).index(metric_name)])
                    index += 1
    # One native 4-D mask operation per distinct mask, rather than four launches.
    # maps.tsv remains the public per-metric plan (and supports older workdirs).
    plan = {}
    with (map_workdir / "batches.tsv").open("w", encoding="utf-8") as handle:
        handle.write("mask\traw\n")
        for batch, (mask, members) in enumerate(batches.items()):
            raw = str(map_workdir / f"batch_{batch:04d}.nii")
            handle.write(f"{mask}\t{raw}\n")
            plan.update({f"{index:04d}.nii.gz": [raw, metric] for index, metric in members})
    (map_workdir / "batches.json").write_text(json.dumps(plan), encoding="utf-8")


def finalize_map_plan(map_workdir: Path) -> None:
    plan_path = map_workdir / "batches.json"
    batches = json.loads(plan_path.read_text()) if plan_path.exists() else {}
    # Cache proxies for four template headers and the current uncompressed batch.
    template_image = lru_cache(maxsize=4)(nib.load)
    batch_image = lru_cache(maxsize=1)(nib.load)
    for row in read_tsv_records(map_workdir / "maps.tsv"):
        template = template_image(row["metric"])
        raw = Path(row["raw"])
        if raw.exists():
            computed = nib.load(raw)
            data = computed.get_fdata(dtype=np.float32)
        else:
            batch, index = batches[raw.name]
            computed = batch_image(batch, mmap=True)
            # Uncompressed native outputs permit bounded, per-volume reads.
            data = np.asarray(computed.dataobj[..., index], dtype=np.float32)
        if data.shape != template.shape or not np.allclose(
            computed.affine, template.affine, rtol=0, atol=1e-5
        ):
            raise ValueError(f"MRtrix map geometry differs from metric: {row['raw']}")
        output = Path(row["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(data, template.affine,
                                template.header), str(output))
        if row["published"]:
            published = Path(row["published"])
            published.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(output, published)


def write_html_report(csv_path: Path, html_path: Path) -> None:
    df = pd.read_csv(csv_path)
    subject = df["subject"].iloc[0]
    session = df["session"].iloc[0]

    for column in df.columns:
        if column not in [
            "subject",
            "session",
            "structure",
            "structure_type",
            "source_tck_file",
            "source_density_file",
            "source_anatomical_mask_file",
        ]:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    for column in df.select_dtypes(include="number").columns:
        df[column] = df[column].round(6)

    global_df = df[df["structure_type"] == "global"].copy()
    tracts = df[df["structure_type"] == "tract"].copy()
    nuclei = df[df["structure_type"] == "nucleus"].copy()

    html = f"""
<html>
<head>
<meta charset="utf-8">
<title>{subject} Microstructure Report</title>
<style>
body {{ font-family: Arial, sans-serif; margin: 40px; background: #f7f7f7; color: #222; }}
h1, h2 {{ color: #1f3a5f; }}
table {{ border-collapse: collapse; width: 100%; margin-bottom: 30px; background: white; font-size: 12px; }}
th, td {{ border: 1px solid #ddd; padding: 7px; text-align: center; }}
th {{ background: #1f3a5f; color: white; }}
td {{ max-width: 420px; word-break: break-word; }}
.section {{ background: white; padding: 22px; margin-bottom: 25px; border-radius: 10px; }}
</style>
</head>
<body>
<h1>{subject} Microstructure Report</h1>
<div class="section">
<h2>Global Thalamus-to-Brain Tractogram</h2>
{global_df.to_html(index=False)}
</div>
<div class="section">
<h2>Thalamic Radiations</h2>
{tracts.to_html(index=False)}
</div>
<div class="section">
<h2>Thalamic Nuclei</h2>
{nuclei.to_html(index=False)}
</div>
</body>
</html>
"""
    html_path.write_text(html, encoding="utf-8")


def subject(args):
    if args.map_phase == "finalize":
        finalize_map_plan(args.map_workdir.resolve())
        return 0
    subject = args.subject
    session = args.session
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    metric_paths = {
        "FA": Path(args.fa).resolve(),
        "MD": Path(args.md).resolve(),
        "RD": Path(args.rd).resolve(),
        "AD": Path(args.ad).resolve(),
    }
    for path in metric_paths.values():
        if not path.exists():
            raise FileNotFoundError(path)
    reference = nib.load(str(metric_paths["FA"]))
    metric_data = {name: load_image(path, reference) for name, path in metric_paths.items()}
    segmentation_dwi = Path(args.segmentation_dwi).resolve()
    segmentation_data = load_image(segmentation_dwi, reference)
    cleaned_source_tck = Path(args.cleaned_source_tck).resolve()
    nuclei_root = Path(args.nuclei_root).resolve()
    global_density = output_dir / f"{subject}_{session}_tract-thalamus_to_brain_density_native.nii.gz"
    if getattr(args, "global_density", None):
        global_density = Path(args.global_density).resolve(strict=True)
    else:
        subprocess.run(["tckmap", str(cleaned_source_tck), str(global_density), "-template", str(metric_paths["FA"]), "-force"], check=True)
    global_mask_data = (segmentation_data > 0).astype(np.uint8)
    bundle_tractograms: dict[str, Path] = {}
    bundle_density_maps: dict[str, Path] = {}
    for value in args.bundle_tractograms:
        path = Path(value).resolve()
        bundle = bundle_name_from_path(path)
        if bundle:
            bundle_tractograms[bundle] = path
    for value in args.bundle_density_maps:
        path = Path(value).resolve()
        bundle = bundle_name_from_path(path)
        if bundle:
            bundle_density_maps[bundle] = path
    rows: list[dict[str, object]] = []
    structures_for_maps: dict[str, dict[str, Path | None]] = {}
    add_structure(
        rows,
        metric_data,
        subject,
        session,
        structure="GLOBAL_thalamus_to_brain",
        structure_type="global",
        density_path=global_density,
        tck_path=cleaned_source_tck,
        anatomical_mask_path=segmentation_dwi,
        anatomical_mask_data=global_mask_data,
        reference=reference,
    )
    structures_for_maps["GLOBAL_thalamus_to_brain"] = {
        "density": global_density, "mask_path": segmentation_dwi,
    }
    for bundle in BUNDLES:
        add_structure(
            rows,
            metric_data,
            subject,
            session,
            structure=f"TRACT_{bundle}",
            structure_type="tract",
            density_path=bundle_density_maps.get(bundle),
            tck_path=bundle_tractograms.get(bundle),
            anatomical_mask_path=None,
            anatomical_mask_data=None,
            reference=reference,
        )
        structures_for_maps[f"TRACT_{bundle}"] = {"density": bundle_density_maps.get(bundle)}
    if getattr(args, "nucleus_inputs", None):
        # Paths are supplied by the upstream producer; the CLI accepts any layout.
        records = json.loads(Path(args.nucleus_inputs).read_text())
        nuclei = []
        for item in records:
            count = item["streamline_count"]
            if type(count) is not int or count < 0:
                raise ValueError("Invalid upstream nucleus streamline count")
            nuclei.append((item["name"], (nuclei_root/item["density"]).resolve(strict=True),
                          (nuclei_root/item["mask"]).resolve(strict=True),
                          (nuclei_root/item["tractogram"]).resolve(strict=True), count))
        if len({item[0] for item in nuclei}) != len(nuclei):
            raise ValueError("Duplicate nucleus input")
    else:
        # Standalone compatibility with the 2.0 directory layout.
        nuclei = []
        for density in (nuclei_root/"density_maps").glob("*_density.nii.gz"):
            name = density.name.removesuffix("_density.nii.gz")
            nuclei.append((name, density, nuclei_root/"masks"/f"{name}_mask.nii.gz",
                          nuclei_root/"tractograms"/f"{name}_tracts.tck", None))
    for name, density_path, mask_path, tck_path, count in sorted(nuclei, key=lambda item: item[1].name):
        mask_data = load_image(mask_path, reference) if mask_path.exists() else None

        add_structure(
            rows,
            metric_data,
            subject,
            session,
            structure=f"NUCLEUS_{name}",
            structure_type="nucleus",
            density_path=density_path,
            tck_path=tck_path if tck_path.exists() else None,
            anatomical_mask_path=mask_path if mask_path.exists() else None,
            anatomical_mask_data=mask_data,
            known_count=count,
            reference=reference,
        )
        structures_for_maps[f"NUCLEUS_{name}"] = {
            "density": density_path, "mask_path": mask_path if mask_path.exists() else None,
        }
    df = pd.DataFrame(rows)
    global_row = df[df["structure_type"] == "global"].iloc[0]
    global_streamlines = global_row["streamline_count"]
    global_density_sum = global_row["projection_density_sum"]
    df["streamline_fraction_of_global"] = (df["streamline_count"] / global_streamlines) * 100
    df["projection_density_index"] = (df["projection_density_sum"] / global_density_sum) * 100
    df["nucleus_density_index"] = (df["nucleus_density_sum"] / global_density_sum) * 100
    csv_path = output_dir / f"{subject}_{session}_microstructure.csv"
    html_path = output_dir / f"{subject}_{session}_microstructure_report.html"
    json_path = output_dir / "microstructure_summary.json"
    df.to_csv(csv_path, index=False)
    write_map_plan(metric_paths, structures_for_maps, output_dir,
                   args.map_workdir.resolve())
    write_html_report(csv_path, html_path)
    summary = {
        "meta": {
            "id": f"{subject}_{session}" if session else subject,
            "subject": subject,
            "session": session,
        },
        "inputs": {
            "fa": str(metric_paths["FA"]),
            "md": str(metric_paths["MD"]),
            "rd": str(metric_paths["RD"]),
            "ad": str(metric_paths["AD"]),
            "cleaned_source_tck": str(cleaned_source_tck),
            "segmentation_dwi": str(segmentation_dwi),
            "nuclei_root": str(nuclei_root),
        },
        "outputs": {
            "csv": str(csv_path),
            "html": str(html_path),
            "global_density": str(global_density),
        },
        "summary": {
            "row_count": int(df.shape[0]),
            "structure_type_counts": {key: int(value) for key, value in df["structure_type"].value_counts().to_dict().items()},
            "bundle_density_count": len(bundle_density_maps),
            "nucleus_density_count": len(nuclei),
        },
    }
    json_path.write_text(json.dumps(summary, indent=2) + "\n")
    return 0


COHORT_METRICS = ("fa", "md", "rd", "ad")


def validate_observation_sets(files_by_metric):
    """The producer encodes the full observation before _model-tensor_.

    Equal counts are insufficient: FA from visit A and MD from visit B must
    never be presented as measurements from the same contributing population.
    """
    populations = {}
    for metric, paths in files_by_metric.items():
        keys = []
        for path in paths:
            prefix, separator, _ = Path(path).name.partition('_model-tensor_')
            if not separator or not prefix:
                raise ValueError(f'Missing observation identity in DTI map: {path}')
            keys.append(prefix)
        if len(keys) != len(set(keys)):
            raise ValueError(f'Duplicate observation for {metric}')
        populations[metric] = set(keys)
    if any(value != populations['fa'] for value in populations.values()):
        raise ValueError(f'Different observations across DTI metrics: {populations}')
    return sorted(populations['fa'])


def metric_from_name(path: Path) -> str | None:
    """
    Identify FA / MD / RD / AD from the NeuroLines BIDS-like filename.

    Expected examples:
        *_param-fa_space-NIHPD_dwimap.nii.gz
        *_param-md_space-NIHPD_dwimap.nii.gz
        *_param-rd_space-NIHPD_dwimap.nii.gz
        *_param-ad_space-NIHPD_dwimap.nii.gz

    Detection deliberately does not depend on subject/session naming.
    """
    name = path.name.lower()

    if "_space-nihpd_" not in name:
        return None

    for metric in COHORT_METRICS:
        token = f"_param-{metric}_"

        if token in name:
            return metric

    return None


def validate_geometry(
    img: nib.spatialimages.SpatialImage,
    reference: nib.spatialimages.SpatialImage,
    path: Path,
):
    if img.shape != reference.shape:
        raise RuntimeError(
            f"{path}: shape {img.shape} != "
            f"reference {reference.shape}"
        )

    if not np.allclose(
        img.affine,
        reference.affine,
        rtol=0.0,
        atol=1e-4,
    ):
        raise RuntimeError(
            f"{path}: affine differs from NIHPD reference"
        )


def prepare_accumulation(files_by_metric, reference, workdir, min_subjects, subject_count):
    """Check observation geometry and stage stable input order for MRtrix3."""
    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / "min_subjects.txt").write_text(f"{min_subjects}\n")
    (workdir / "subject_count.txt").write_text(f"{subject_count}\n")
    for metric in COHORT_METRICS:
        folder = workdir / metric
        folder.mkdir(parents=True, exist_ok=True)
        paths = sorted(files_by_metric[metric])
        for path in paths:
            validate_geometry(nib.load(str(path)), reference, path)
        (folder / "inputs.txt").write_text("\n".join(str(path) for path in paths) + "\n")


def load_derived_voxels(folder):
    return nib.load(str(folder / "count.nii.gz")).get_fdata(dtype=np.float64).astype(np.uint32)


def cohort(args):
    if not (0.0 < args.min_coverage <= 1.0):
        args._parser.error("--min-coverage must be in the interval (0, 1].")
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )
    reference = nib.load(
        str(args.reference)
    )
    files_by_metric = {
        metric: []
        for metric in COHORT_METRICS
    }
    unknown = []
    for value in manifest_inputs(args):
        path = Path(value)
        metric = metric_from_name(path)

        if metric is None:
            unknown.append(str(path))
            continue

        files_by_metric[metric].append(
            path
        )
    if unknown:
        raise RuntimeError(
            "Unrecognized DTI map filenames:\n"
            + "\n".join(unknown)
        )
    observations = validate_observation_sets(files_by_metric)
    counts_per_metric = {
        metric: len(files_by_metric[metric])
        for metric in COHORT_METRICS
    }
    if len(set(counts_per_metric.values())) != 1:
        raise RuntimeError(
            "Different subject counts across DTI metrics: "
            f"{counts_per_metric}"
        )
    subject_count = counts_per_metric["fa"]
    min_subjects = int(
        math.ceil(
            subject_count
            * args.min_coverage
        )
    )
    if subject_count == 0:
        raise RuntimeError(
            "No NIHPD DTI maps supplied."
        )
    workdir = args.workdir.resolve()
    if args.phase == "prepare":
        prepare_accumulation(files_by_metric, reference, workdir, min_subjects, subject_count)
        return
    report = {
        "observation_unit": "subject/session",
        "observations": observations,
        "n_observations": len(observations),
        "space": "NIHPD",
        "reference": str(args.reference),
        "reference_shape": list(reference.shape),
        "metrics": {},
        "subject_count": subject_count,
        "valid_voxel_policy": (
            "subject-level values must be finite and strictly greater "
            "than zero; cohort-level mean additionally requires the "
            "configured minimum subject coverage"
        ),
        "minimum_coverage_fraction": float(args.min_coverage),
        "minimum_coverage_subjects": int(min_subjects),
    }
    for metric in COHORT_METRICS:

        paths = sorted(
            files_by_metric[metric]
        )

        print()
        print(
            "============================================"
        )
        print(
            f"{metric.upper()} : {len(paths)} subjects"
        )
        print(
            "============================================"
        )

        voxel_count = load_derived_voxels(workdir / metric)
        valid_cohort = voxel_count >= min_subjects

        out_path = (
            output_dir
            / f"cohort_{metric.upper()}_mean_space-NIHPD.nii.gz"
        )

        count_path = (
            output_dir
            / f"cohort_{metric.upper()}_subject-count_space-NIHPD.nii.gz"
        )

        coverage_path = (
            output_dir
            / f"cohort_{metric.upper()}_coverage-fraction_space-NIHPD.nii.gz"
        )

        report["metrics"][metric.upper()] = {
            "subject_count": len(paths),
            "input_files": [
                str(path)
                for path in paths
            ],
            "output": out_path.name,
            "subject_count_map": count_path.name,
            "coverage_fraction_map": coverage_path.name,
            "minimum_coverage_fraction": float(args.min_coverage),
            "minimum_coverage_subjects": int(min_subjects),
            "voxels_with_any_data": int(
                np.count_nonzero(voxel_count > 0)
            ),
            "voxels_meeting_minimum_coverage": int(
                np.count_nonzero(valid_cohort)
            ),
            "max_voxel_contributors": int(
                voxel_count.max()
            ),
        }

        print(
            f"Output: {out_path}"
        )
    report_path = (
        output_dir
        / "cohort_microstructure_summary.json"
    )
    report_path.write_text(
        json.dumps(
            report,
            indent=2,
        )
        + "\n"
    )
    print()
    print(
        "============================================"
    )
    print(
        "COHORT MICROSTRUCTURE COMPLETE"
    )
    print(
        "============================================"
    )
    print(
        f"Subjects: {subject_count}"
    )
    print(
        f"Output: {output_dir}"
    )
