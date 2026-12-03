"""Small, file-oriented reports created at the boundary of native tools."""
import csv
import json
from pathlib import Path


def mask_ids(args):
    """Emit the ordered space-separated label IDs consumed by scilpy."""
    with args.input.open(encoding="utf-8") as stream:
        values = json.load(stream)
    print(" ".join(map(str, values[args.side])))


def nucleus_record(args):
    """Write voxel counts and positive density mass for one segmented nucleus."""
    if args.stub:
        data = dict(label_id=args.label_id, nucleus_name=args.name, mask_voxel_count=1,
                    streamline_count=1, density_voxel_count=1, density_sum=1.0,
                    status="success", reason="")
        indent = None
    else:
        import nibabel as nib
        import numpy as np
        mask = np.asarray(nib.load(str(args.folder / "mask.nii.gz")).get_fdata(dtype=np.float32))
        density = (np.asarray(nib.load(str(args.folder / "density.nii.gz")).get_fdata(dtype=np.float32))
                   if args.status == "success" else None)
        positive = density > 0 if density is not None else None
        data = dict(label_id=args.label_id, nucleus_name=args.name,
                    mask_voxel_count=int(np.count_nonzero(mask)),
                    streamline_count=int(args.count) if args.status == "success" else None,
                    density_voxel_count=int(np.count_nonzero(positive)) if positive is not None else None,
                    density_sum=float(np.sum(density[positive])) if positive is not None else None,
                    status=args.status, reason=args.reason)
        indent = 2
    (args.folder / "record.json").write_text(json.dumps(data, indent=indent) + "\n")


COUNTS = ("input_streamlines", "left_before", "right_before", "left_after", "right_after",
          "left_removed", "right_removed", "final_streamlines", "total_removed",
          "partition_difference", "left_residual_endpoints", "right_residual_endpoints")
FIELDS = ("id", "subject", "session", "analysis_region", "loop_angle", "midline_tolerance_mm",
          "input_streamlines", "left_before", "left_after", "left_removed", "right_before",
          "right_after", "right_removed", "final_streamlines", "total_removed", "removed_percentage",
          "partition_difference", "left_residual_endpoints", "right_residual_endpoints", "qc_pass")


def hemisphere_report(args):
    """Export the original ipsilateral endpoint QC JSON and flat TSV schema."""
    meta = dict(id=args.id, subject=args.subject, session=args.session, analysis_region=args.region)
    parameters = dict(loop_angle=args.angle, midline_tolerance_mm=args.tolerance)
    counts = {field: getattr(args, field) for field in COUNTS}
    report = dict(meta=meta, parameters=parameters,
                  inputs=dict(loop_cleaned_tck=args.loop_cleaned_tck, reference_b0=args.reference_b0,
                              left_region=args.left_region, right_region=args.right_region),
                  outputs=dict(filtered_tck=args.filtered_tck, removed_tck=args.removed_tck,
                               left_halfspace=args.left_halfspace, right_halfspace=args.right_halfspace,
                               midline_report="qc/midline_geometry.tsv"),
                  counts=counts, removed_percentage=args.removed_percentage, qc_pass=True)
    args.report_json.write_text(json.dumps(report, indent=2) + "\n")
    with args.report_tsv.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, delimiter="\t")
        writer.writeheader()
        writer.writerow(dict(**meta, **parameters, **counts,
                             removed_percentage=args.removed_percentage, qc_pass=True))
