"""User-friendly AnaTractPy command-line interface."""

import argparse
import csv
import json
import sys


from .manipulation_cli import COMMANDS as MANIPULATION_COMMANDS

from .advanced_cli import COMMANDS as ADVANCED_COMMANDS

from .geometry_cli import COMMANDS as GEOMETRY_COMMANDS

from .spatial_cli import COMMANDS as SPATIAL_COMMANDS

from .connectivity_cli import COMMANDS as CONNECTIVITY_COMMANDS

from .quantitative_cli import COMMANDS as QUANTITATIVE_COMMANDS

from .final_cli import COMMANDS as FINAL_COMMANDS

from .streamfa_cli import COMMANDS as STREAMFA_COMMANDS

COMMANDS = ("info", "stats") + MANIPULATION_COMMANDS + ADVANCED_COMMANDS + GEOMETRY_COMMANDS + SPATIAL_COMMANDS + CONNECTIVITY_COMMANDS + QUANTITATIVE_COMMANDS + FINAL_COMMANDS + STREAMFA_COMMANDS


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in STREAMFA_COMMANDS:
        from .streamfa_cli import main as streamfa_main
        return streamfa_main(argv)
    if argv and argv[0] in FINAL_COMMANDS:
        from .final_cli import main as final_main
        return final_main(argv)
    if argv and argv[0] in QUANTITATIVE_COMMANDS:
        from .quantitative_cli import main as quantitative_main
        return quantitative_main(argv)
    if argv and argv[0] in CONNECTIVITY_COMMANDS:
        from .connectivity_cli import main as connectivity_main
        return connectivity_main(argv)
    if argv and argv[0] in SPATIAL_COMMANDS:
        from .spatial_cli import main as spatial_main
        return spatial_main(argv)
    if argv and argv[0] in GEOMETRY_COMMANDS:
        from .geometry_cli import main as geometry_main
        return geometry_main(argv)
    if argv and argv[0] in ADVANCED_COMMANDS:
        from .advanced_cli import main as advanced_main
        return advanced_main(argv)
    if argv and argv[0] in MANIPULATION_COMMANDS:
        from .manipulation_cli import main as manipulation_main
        return manipulation_main(argv)

    parser = argparse.ArgumentParser(
        prog="anatractpy",
        description="High-level tractography analysis."
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True
    )

    descriptions = {
        "info": "Inspect tractogram metadata and geometry.",
        "stats": "Compute detailed streamline statistics.",
    }

    for command, description in descriptions.items():

        sub = subparsers.add_parser(
            command,
            help=description,
            description=description
        )

        sub.add_argument(
            "input",
            help="Input TCK or TRK tractogram."
        )

        sub.add_argument(
            "--format",
            choices=["text", "json", "tsv"],
            default="text",
            help="Output format (default: text)."
        )

        sub.add_argument(
            "--eager",
            action="store_true",
            help="Load all streamlines into memory."
        )

    args = parser.parse_args(argv)

    from .api.tractogram import load

    try:
        tractogram = load(
            args.input,
            lazy=not args.eager
        )

        result = tractogram.summary(
            detailed=args.command == "stats"
        )

    except (OSError, ValueError, EOFError) as exc:
        parser.exit(1, f"Error: {exc}\n")

    if args.format == "json":

        print(json.dumps(
            result,
            indent=2,
            allow_nan=False
        ))

    elif args.format == "tsv":

        writer = csv.writer(
            sys.stdout,
            delimiter="\t",
            lineterminator="\n"
        )

        writer.writerow(["metric", "value"])

        for key, value in result.items():
            writer.writerow([
                key,
                json.dumps(value, allow_nan=False)
            ])

    else:

        print(f"\nAnaTractPy — {args.command}")
        print("=" * 65)

        for key, value in result.items():

            label = key.replace("_", " ").capitalize()

            if value is None:
                value = "N/A"

            elif isinstance(value, float):
                value = f"{value:.6f}"

            print(f"{label:<30} : {value}")

        print("=" * 65)

    return 0
