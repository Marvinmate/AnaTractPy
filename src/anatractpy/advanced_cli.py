"""High-level advanced geometry command parsers."""
import argparse
import json

COMMANDS = ('merge', 'split', 'convert', 'transform')


def main(argv):
    parser = argparse.ArgumentParser(prog='anatractpy')
    subs = parser.add_subparsers(dest='command', required=True)
    p = subs.add_parser('merge', help='Concatenate TCK files in the same physical space')
    p.add_argument('inputs', nargs='+')
    p.add_argument('output')
    p.add_argument('--force', action='store_true')
    p = subs.add_parser('split', help='Split TCK into consecutive chunks')
    p.add_argument('input')
    p.add_argument('output', help='New output directory')
    p.add_argument('--size', type=int, required=True, help='Maximum streamlines per chunk')
    p = subs.add_parser('convert', help='Convert between TCK and TRK')
    p.add_argument('input')
    p.add_argument('output')
    p.add_argument('--reference', help='Reference NIfTI for TCK to TRK; already in same space')
    p.add_argument('--drop-metadata', action='store_true', help='Allow loss of TRK point/streamline scalars')
    p.add_argument('--force', action='store_true')
    p = subs.add_parser('transform', help='Apply a RAS+ mm affine to TCK')
    p.add_argument('input')
    p.add_argument('output')
    p.add_argument('--affine', required=True, help='Plain text 4x4 source RAS mm to target RAS mm matrix')
    p.add_argument('--inverse', action='store_true')
    p.add_argument('--force', action='store_true')
    args = parser.parse_args(argv)
    from .api import advanced as api
    from nibabel.filebasedimages import ImageFileError
    from nibabel.streamlines.tractogram_file import DataError
    try:
        if args.command == 'merge':
            result = api.merge(args.inputs).save(args.output, force=args.force)
        elif args.command == 'split':
            result = api.split(args.input, args.output, size=args.size)
        elif args.command == 'convert':
            result = api.convert(args.input, args.output, reference=args.reference,
                                 drop_metadata=args.drop_metadata, force=args.force)
        else:
            result = api.transform(args.input, affine=args.affine, inverse=args.inverse).save(args.output, force=args.force)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, ValueError, EOFError, ImageFileError, DataError) as exc:
        parser.exit(1, f'Error: {exc}\n')
    return 0
