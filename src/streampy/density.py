"""NeuroLines density operations."""
from __future__ import annotations
from .io import manifest_inputs

import json
from collections import defaultdict
from pathlib import Path
import nibabel as nib
import numpy as np


def parse_input(spec: str):
    parts = spec.split("|", 3)

    if len(parts) != 4:
        raise ValueError(
            "Invalid input specification. Expected "
            "subject|session|bundle|path"
        )

    subject, session, bundle, path = parts

    if not subject:
        raise ValueError("Missing subject")

    if not bundle:
        raise ValueError("Missing bundle")

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(path)

    return {
        "subject": subject,
        "session": session,
        "bundle": bundle,
        "path": path,
    }


def geometry_signature(img):
    return (
        tuple(img.shape),
        np.asarray(img.affine),
    )


def verify_geometry(reference, candidate, path):
    ref_shape, ref_affine = geometry_signature(reference)
    cur_shape, cur_affine = geometry_signature(candidate)

    if ref_shape != cur_shape:
        raise ValueError(
            f"{path}: geometry shape differs: "
            f"{cur_shape} versus {ref_shape}"
        )

    if not np.allclose(
        ref_affine,
        cur_affine,
        rtol=0.0,
        atol=1e-5,
    ):
        raise ValueError(
            f"{path}: affine differs from cohort reference"
        )


def cohort(args):
    entries = [
        parse_input(spec)
        for spec in manifest_inputs(args)
    ]
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )
    keys = [(entry['subject'], entry['session'], entry['bundle']) for entry in entries]
    if len(keys) != len(set(keys)):
        raise ValueError('Duplicate subject/session/bundle density input')
    by_bundle = defaultdict(list)
    for entry in entries:
        by_bundle[entry["bundle"]].append(entry)
    if not by_bundle:
        raise RuntimeError("No density maps supplied")
    reference = None
    report = {
        "observation_unit": "subject/session",
        "n_observations": len({(e["subject"], e["session"]) for e in entries}),
        "subjects": sorted(
            {
                entry["subject"]
                for entry in entries
            }
        ),
        "bundles": {},
    }
    for bundle in sorted(by_bundle):
        bundle_entries = sorted(
            by_bundle[bundle],
            key=lambda x: (
                x["subject"],
                x["session"],
            ),
        )

        subjects = []
        paths = []

        for entry in bundle_entries:
            img = nib.load(str(entry["path"]))

            if reference is None:
                reference = img
            else:
                verify_geometry(
                    reference,
                    img,
                    entry["path"],
                )

            paths.append(entry["path"])
            subjects.append({"subject": entry["subject"], "session": entry["session"]})

        if not subjects:
            raise RuntimeError(
                f"No density maps available for bundle {bundle}"
            )

        bundle_dir = (
            output_dir
            / "bundles"
            / bundle
        )

        bundle_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        if args.phase == "prepare":
            plan = args.workdir / "bundles" / bundle / "inputs.txt"
            plan.parent.mkdir(parents=True, exist_ok=True)
            plan.write_text("\n".join(str(path) for path in paths) + "\n")
            continue
        mean_map = nib.load(str(bundle_dir / "density_mean.nii.gz")).get_fdata(dtype=np.float32)

        report["bundles"][bundle] = {
            "subjects": subjects,
            "n_subjects": len(subjects),
            "n_observations": len(subjects),
            "shape": list(mean_map.shape),
            "mean_nonzero_voxels": int(
                np.count_nonzero(mean_map)
            ),
            "mean_sum": float(
                mean_map.sum(
                    dtype=np.float64
                )
            ),
        }
    expected_bundles = sorted(by_bundle)
    subject_entries = defaultdict(dict)
    for entry in entries:
        key = (
            entry["subject"],
            entry["session"],
        )

        if entry["bundle"] in subject_entries[key]:
            raise ValueError(
                "Duplicate bundle for subject/session: "
                f"{key} / {entry['bundle']}"
            )

        subject_entries[key][
            entry["bundle"]
        ] = entry
    global_subjects = []
    global_missing = []
    complete_observations = []
    for key in sorted(subject_entries):
        bundles = subject_entries[key]

        if sorted(bundles) != expected_bundles:
            global_missing.append({'subject': key[0], 'session': key[1], 'missing_bundles': sorted(set(expected_bundles) - set(bundles)), 'status': 'NOT_EVALUABLE'})
            continue

        for bundle in expected_bundles:
            entry = bundles[bundle]
            img = nib.load(str(entry["path"]))

            verify_geometry(
                reference,
                img,
                entry["path"],
            )

        complete_observations.append([bundles[bundle]["path"] for bundle in expected_bundles])

        global_subjects.append(
            {
                "subject": key[0],
                "session": key[1],
            }
        )
    if not global_subjects:
        raise RuntimeError(
            "No subject contains the complete "
            "set of cohort bundles"
        )
    global_dir = output_dir / "global"
    global_dir.mkdir(
        parents=True,
        exist_ok=True,
    )
    if args.phase == "prepare":
        plan_dir = args.workdir / "global"
        plan_dir.mkdir(parents=True, exist_ok=True)
        for index, paths in enumerate(complete_observations):
            (plan_dir / f"observation-{index:06d}.txt").write_text(
                "\n".join(str(path) for path in paths) + "\n"
            )
        return
    global_mean = nib.load(str(global_dir / "density_mean.nii.gz")).get_fdata(dtype=np.float32)
    report["global"] = {
        "bundles": expected_bundles,
        "subjects": global_subjects,
        "n_subjects": len(global_subjects),
        "n_observations": len(global_subjects),
        "non_contributing_observations": global_missing,
        "denominator_policy": "observations with the complete observed bundle set; missing is not zero",
        "shape": list(global_mean.shape),
        "mean_nonzero_voxels": int(
            np.count_nonzero(global_mean)
        ),
        "mean_sum": float(
            global_mean.sum(
                dtype=np.float64
            )
        ),
    }
    (
        output_dir
        / "density_maps_summary.json"
    ).write_text(
        json.dumps(
            report,
            indent=2,
        )
        + "\n"
    )
    print("DONE")
    print(
        "Bundles: "
        + ", ".join(expected_bundles)
    )
    print(
        "Global subjects: "
        f"{len(global_subjects)}"
    )
