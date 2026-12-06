"""High-level geometry command parsers."""
import argparse
import json

COMMANDS = ('extract', 'filter', 'resample')


def main(argv):
    parser = argparse.ArgumentParser(prog='anatractpy')
    subs = parser.add_subparsers(dest='command', required=True)
    for name in COMMANDS:
        sub = subs.add_parser(name)
        sub.add_argument('input', help='Input TCK in RAS+ mm')
        sub.add_argument('output', help='Output TCK')
        sub.add_argument('--force', action='store_true', help='Replace an existing output (never the input)')
        if name == 'extract':
            sub.add_argument('--mask', required=True, help='Positive 3D NIfTI mask, already in the same physical space')
            sub.add_argument('--mode', choices=('intersection', 'endpoint', 'both-endpoints'), default='intersection')
        elif name == 'filter':
            sub.add_argument('--min-length', type=float, help='Inclusive minimum length, mm')
            sub.add_argument('--max-length', type=float, help='Inclusive maximum length, mm')
        else:
            sub.add_argument('--points', type=int, default=24, help='Number of arclength samples (default: 24)')
    args = parser.parse_args(argv)
    from .api import tractography as tr
    from nibabel.filebasedimages import ImageFileError
    from nibabel.streamlines.tractogram_file import DataError
    try:
        if args.command == 'extract':
            result = tr.extract(args.input, mask=args.mask, mode=args.mode)
        elif args.command == 'filter':
            result = tr.filter_length(args.input, min_length=args.min_length, max_length=args.max_length)
        else:
            result = tr.resample(args.input, points=args.points)
        print(json.dumps(result.save(args.output, force=args.force), indent=2))
    except (OSError, ValueError, EOFError, ImageFileError, DataError) as exc:
        parser.exit(1, f'Error: {exc}\n')
    return 0

