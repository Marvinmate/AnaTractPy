"""General command-line interface for AnaTractPy."""

import argparse
from collections import defaultdict
from importlib.metadata import distribution


def main():
    import sys

    from .highlevel_cli import COMMANDS

    if len(sys.argv) > 1 and sys.argv[1] in COMMANDS:
        from .highlevel_cli import main as highlevel_main
        return highlevel_main(sys.argv[1:])

    dist = distribution("anatractpy")

    commands = sorted(
        entry.name
        for entry in dist.entry_points.select(
            group="console_scripts"
        )
        if entry.name.startswith("anatractpy_")
    )

    groups = defaultdict(list)

    for command in commands:
        category = command.removeprefix(
            "anatractpy_"
        ).split("_", 1)[0]

        groups[category].append(command)

    labels = {
        "qc": "Quality control",
        "tool": "Tools",
    }

    sections = []

    for category, entries in sorted(groups.items()):
        title = labels.get(
            category, category.capitalize()
        )

        sections.append(
            f"\n{title} ({len(entries)} command{'s' if len(entries) != 1 else ''})"
        )

        sections.extend(
            f"  {entry}" for entry in entries
        )

    epilog = (
        "\nAvailable scientific commands:\n"
        + "\n".join(sections)
        + f"\n\nTotal: {len(commands)} scientific commands."
        + "\n\nUse <command> --help for detailed arguments."
        + "\n\nGitHub: https://github.com/Marvinmate/AnaTractPy"
        + "\nPyPI: https://pypi.org/project/anatractpy/"
        + "\nDocumentation: https://anatractpy.readthedocs.io/"
    )

    parser = argparse.ArgumentParser(
        prog="anatractpy",
        description=(
            f"AnaTractPy {dist.version}\n"
            "Tractography Analysis in Python\n"
            f"Author: {dist.metadata['Author']}\n"
            f"License: {dist.metadata['License-Expression']}"
        ),
        epilog=(
            "\nHigh-level commands:\n"
            "  anatractpy info INPUT.tck\n"
            "  anatractpy stats INPUT.tck\n"
            "  anatractpy extract INPUT.tck OUTPUT.tck --mask ROI.nii.gz\n"
            "  anatractpy filter INPUT.tck OUTPUT.tck --min-length MM\n"
            "  anatractpy resample INPUT.tck OUTPUT.tck --points N\n"
            "  anatractpy merge A.tck B.tck OUTPUT.tck\n"
            "  anatractpy split INPUT.tck OUTPUT_DIR --size N\n"
            "  anatractpy convert INPUT OUTPUT [--reference IMAGE]\n"
            "  anatractpy transform INPUT.tck OUTPUT.tck --affine MATRIX\n"
            "  anatractpy match A.tck B.tck [--mdf MM --endpoint MM]\n"
            "  anatractpy compare A.tck B.tck\n"
            "  anatractpy cluster INPUT.tck OUTPUT_DIR --distance MM\n"
            "  anatractpy density INPUT.tck OUTPUT.nii.gz --reference IMAGE\n"
            "  anatractpy endpoints INPUT.tck OUTPUT.nii.gz --reference IMAGE\n"
            "  anatractpy occurrence SUBJECTS_DIR OUTPUT.nii.gz --reference IMAGE\n"
            "  anatractpy sample INPUT.tck IMAGE OUTPUT.tsv\n"
            "  anatractpy connectome INPUT.tck ATLAS.nii.gz MATRIX.csv\n"
            "  anatractpy connectome-mean MATRICES_DIR OUTPUT_DIR\n"
            "  anatractpy connectogram MATRIX.csv OUTPUT.png\n"
            "  anatractpy microstructure METRIC.nii.gz DENSITY.nii.gz\n"
            "  anatractpy microstructure-mean INPUT_DIR OUTPUT_DIR --reference IMAGE\n"
            "  anatractpy density-mean INPUT_DIR OUTPUT_DIR --reference IMAGE\n"
            "  anatractpy nuclei INPUT.tck ATLAS.nii.gz OUTPUT.tsv --labels IDS\n"
            "  anatractpy classify INPUT.tck ATLAS.nii.gz OUTPUT.tsv\n"
            "  anatractpy population-mean SUBJECTS_DIR OUTPUT_DIR --reference IMAGE --mask MASK\n"
            "  anatractpy consensus SUBJECTS_DIR OUTPUT_DIR --reference IMAGE\n"
            "  anatractpy centroid CONSENSUS_DIR OUTPUT_DIR\n"
            "  anatractpy bootstrap POPULATION_DIR OUTPUT_DIR\n"
            "  anatractpy qc INPUT.tck [--reference IMAGE]\n"
            "  anatractpy render INPUT.tck OUTPUT.png\n"
            "  anatractpy streamfa INPUT.tck FA.nii.gz OUTPUT_DIR\n"
            "\nUse anatractpy <command> --help for details.\n"
            + epilog
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--version",
        action="version",
        version=f"AnaTractPy {dist.version}",
    )

    parser.add_argument(
        "--list",
        action="store_true",
        help="List all installed scientific commands.",
    )

    args = parser.parse_args()

    if args.list:
        print("\n".join(commands))
    else:
        parser.print_help()

    return 0
