"""Command-line access to geometric analyses."""
import argparse
import json

COMMANDS = ('match', 'compare', 'cluster')


def main(argv):
    parser = argparse.ArgumentParser(prog='anatractpy')
    subs = parser.add_subparsers(dest='command', required=True)
    for name in ('match','compare'):
        p = subs.add_parser(name, description='Tractograms must already share physical RAS+ mm space')
        p.add_argument('a', help='Query tractogram (TCK)')
        p.add_argument('b', help='Reference tractogram (TCK)')
        p.add_argument('--mdf', type=float, default=4., help='Exclusive MDF threshold in mm (default: 4)')
        p.add_argument('--endpoint', type=float, default=6., help='Inclusive cap for each endpoint in mm (default: 6)')
        p.add_argument('--batch-size', type=int, default=16384, help='Query block size (default: 16384)')
        if name == 'match':
            p.add_argument('--output', help='Optional TSV with one row per query')
            p.add_argument('--force', action='store_true', help='Replace existing TSV, never an input')
    p = subs.add_parser('cluster', description='QuickBundles geometric clustering, input order')
    p.add_argument('input'); p.add_argument('output', help='New output directory')
    p.add_argument('--distance', type=float, default=4., help='QuickBundles threshold in mm (default: 4)')
    p.add_argument('--points', type=int, default=24, help='Arclength samples (default: 24)')
    args = parser.parse_args(argv)
    from .api import geometry as api
    from nibabel.filebasedimages import ImageFileError
    from nibabel.streamlines.tractogram_file import DataError
    try:
        if args.command == 'match':
            if args.force and args.output is None: raise ValueError('--force requires --output')
            result = api.match(args.a,args.b,mdf=args.mdf,endpoint=args.endpoint,batch_size=args.batch_size)
            if args.output: result.save(args.output,force=args.force)
            report = result.summary()
        elif args.command == 'compare':
            report = api.compare(args.a,args.b,mdf=args.mdf,endpoint=args.endpoint,batch_size=args.batch_size)
        else:
            report = api.cluster(args.input,args.output,distance=args.distance,points=args.points)
        print(json.dumps(report,indent=2,allow_nan=False))
    except (OSError, ValueError, RuntimeError, EOFError, ImageFileError, DataError) as exc:
        parser.exit(1,f'Error: {exc}\n')
    return 0
