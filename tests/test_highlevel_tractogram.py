"""High-level tractogram API regression tests."""

import json
import subprocess
import sys

import numpy as np
import pytest

import anatractpy as atp

from anatractpy.population.science import save_tck


@pytest.fixture
def tractogram_path(tmp_path):

    path = tmp_path / "synthetic.tck"

    curves = [
        np.array([
            [0, 0, 0],
            [3, 4, 0]
        ], dtype=np.float32),

        np.array([
            [0, 0, 0],
            [0, 0, 12]
        ], dtype=np.float32),
    ]

    save_tck(path, curves)

    return path


def test_load_and_count(tractogram_path):

    tractogram = atp.load(tractogram_path)

    assert tractogram.count == 2
    assert len(tractogram) == 2
    assert tractogram.header_count == 2


def test_exact_lengths(tractogram_path):

    tractogram = atp.load(tractogram_path)

    np.testing.assert_allclose(
        tractogram.lengths,
        [5.0, 12.0]
    )


def test_length_statistics(tractogram_path):

    tractogram = atp.load(tractogram_path)

    assert tractogram.min_length == 5.0
    assert tractogram.max_length == 12.0
    assert tractogram.mean_length == 8.5
    assert tractogram.median_length == 8.5
    assert tractogram.std_length == 3.5


def test_summary(tractogram_path):

    result = atp.load(tractogram_path).summary()

    assert result["streamline_count"] == 2
    assert result["total_vertices"] == 4
    assert result["valid_streamlines"] == 2
    assert result["invalid_streamlines"] == 0
    assert result["degenerate_streamlines"] == 0
    assert result["header_count_matches"] is True

    assert result["bounding_box_min"] == [0, 0, 0]
    assert result["bounding_box_max"] == [3, 4, 12]


def test_lazy_and_eager_equivalence(tractogram_path):

    lazy = atp.load(tractogram_path, lazy=True)
    eager = atp.load(tractogram_path, lazy=False)

    np.testing.assert_array_equal(
        lazy.lengths,
        eager.lengths
    )

    assert lazy.summary() == eager.summary()


def test_missing_file(tmp_path):

    with pytest.raises(FileNotFoundError):
        atp.load(tmp_path / "missing.tck")


def test_empty_tractogram(tmp_path):

    path = tmp_path / "empty.tck"

    save_tck(path, [])

    result = atp.load(path).summary()

    assert result["streamline_count"] == 0
    assert result["mean_length_mm"] is None


def test_degenerate_streamline(tmp_path):

    path = tmp_path / "degenerate.tck"

    save_tck(
        path,
        [np.array([[1, 1, 1], [1, 1, 1]])]
    )

    result = atp.load(path).summary()

    assert result["streamline_count"] == 1
    assert result["degenerate_streamlines"] == 1
    assert result["valid_streamlines"] == 0
    assert result["mean_length_mm"] is None


def test_cli_json(tractogram_path):

    result = subprocess.run(
        [
            sys.executable,
            "-m", "anatractpy",
            "info",
            str(tractogram_path),
            "--format", "json"
        ],
        capture_output=True,
        text=True,
        check=True
    )

    data = json.loads(result.stdout)

    assert data["streamline_count"] == 2
    assert data["mean_length_mm"] == 8.5


def test_detailed_stats(tractogram_path):

    result = atp.load(
        tractogram_path
    ).summary(detailed=True)

    assert result["length_p25_mm"] == 6.75
    assert result["length_p75_mm"] == 10.25
