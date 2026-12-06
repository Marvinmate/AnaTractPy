"""High-level tractogram inspection and statistics."""

from __future__ import annotations

from array import array
from functools import cached_property
from pathlib import Path

import nibabel as nib
import numpy as np


class Tractogram:
    """Inspect TCK and TRK tractograms in RAS+ millimetres."""

    def __init__(self, path, *, lazy=True):
        self.path = Path(path).expanduser().resolve()
        self.lazy = bool(lazy)

        if not self.path.is_file():
            raise FileNotFoundError(self.path)

        self.format = self.path.suffix.lower().lstrip(".")

        if self.format not in {"tck", "trk"}:
            raise ValueError("Supported formats: TCK and TRK")

        self._file = nib.streamlines.load(
            str(self.path),
            lazy_load=self.lazy
        )

        header = self._file.header

        if self.format == "tck":
            declared = header.get("count")
        else:
            declared = header.get("nb_streamlines")

        self.header_count = (
            int(declared) if declared is not None else None
        )

        # A zero TRK header count may indicate an unknown count.
        if self.format == "trk" and self.header_count == 0:
            self.header_count = None

    @property
    def streamlines(self):
        """Return the underlying iterable of streamlines."""
        return self._file.tractogram.streamlines

    @cached_property
    def _scan(self):
        """Scan once and cache lengths and geometric statistics."""

        lengths = array("d")

        invalid = 0
        degenerate = 0
        vertices = 0

        lower = np.full(3, np.inf)
        upper = np.full(3, -np.inf)

        for streamline in self.streamlines:

            points = np.asarray(
                streamline,
                dtype=np.float64
            )

            if points.ndim != 2 or points.shape[1] != 3:
                invalid += 1
                lengths.append(float("nan"))
                continue

            vertices += len(points)

            if not np.isfinite(points).all():
                invalid += 1
                lengths.append(float("nan"))
                continue

            if len(points) < 2:
                degenerate += 1
                lengths.append(0.0)
                continue

            length = float(
                np.linalg.norm(
                    np.diff(points, axis=0),
                    axis=1
                ).sum()
            )

            if not np.isfinite(length):
                invalid += 1
                lengths.append(float("nan"))
                continue

            if length <= 0:
                degenerate += 1
                lengths.append(0.0)
                continue

            lengths.append(length)

            lower = np.minimum(
                lower, points.min(axis=0)
            )

            upper = np.maximum(
                upper, points.max(axis=0)
            )

        lengths = np.asarray(lengths, dtype=np.float64)
        lengths.setflags(write=False)

        valid = lengths[
            np.isfinite(lengths) & (lengths > 0)
        ]

        stats = {
            "file": str(self.path),
            "format": self.format.upper(),
            "coordinate_system": "RAS+",
            "units": "mm",
            "file_size_bytes": self.path.stat().st_size,
            "header_count": self.header_count,
            "streamline_count": len(lengths),
            "header_count_matches": (
                self.header_count == len(lengths)
                if self.header_count is not None
                else None
            ),
            "valid_streamlines": len(valid),
            "invalid_streamlines": invalid,
            "degenerate_streamlines": degenerate,
            "total_vertices": vertices,
            "min_length_mm": (
                float(valid.min()) if valid.size else None
            ),
            "max_length_mm": (
                float(valid.max()) if valid.size else None
            ),
            "mean_length_mm": (
                float(valid.mean()) if valid.size else None
            ),
            "median_length_mm": (
                float(np.median(valid)) if valid.size else None
            ),
            "std_length_mm": (
                float(valid.std(ddof=0)) if valid.size else None
            ),
            "bounding_box_min": (
                lower.tolist() if valid.size else None
            ),
            "bounding_box_max": (
                upper.tolist() if valid.size else None
            ),
        }

        return lengths, stats

    @property
    def lengths(self):
        """One length per streamline; invalid values are NaN."""
        return self._scan[0]

    @property
    def count(self):
        """Actual number of streamlines."""
        return self._scan[1]["streamline_count"]

    @property
    def mean_length(self):
        return self._scan[1]["mean_length_mm"]

    @property
    def median_length(self):
        return self._scan[1]["median_length_mm"]

    @property
    def min_length(self):
        return self._scan[1]["min_length_mm"]

    @property
    def max_length(self):
        return self._scan[1]["max_length_mm"]

    @property
    def std_length(self):
        return self._scan[1]["std_length_mm"]

    def summary(self, *, detailed=False):
        """Return tractogram metadata and length statistics."""

        result = dict(self._scan[1])

        if detailed:
            valid = self.lengths[
                np.isfinite(self.lengths)
                & (self.lengths > 0)
            ]

            for percentile in (5, 25, 75, 95):
                key = f"length_p{percentile}_mm"

                result[key] = (
                    float(np.percentile(valid, percentile))
                    if valid.size else None
                )

        return result

    def save(self, output, *, force=False):
        """Save TCK geometry to a new TCK file."""
        from .tractography import save
        return save(self, output, force=force)

    def __len__(self):
        return self.count

    def __repr__(self):
        return (
            f"Tractogram(path={str(self.path)!r}, "
            f"format={self.format!r}, lazy={self.lazy})"
        )


def load(path, *, lazy=True):
    """Load a TCK or TRK tractogram."""
    return Tractogram(path, lazy=lazy)
