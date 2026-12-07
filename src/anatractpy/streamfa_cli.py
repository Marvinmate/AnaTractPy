"""Command-line interface for individual streamline FA."""
import argparse
import json

COMMANDS = ('streamfa',)


def main(argv=None):
    p = argparse.ArgumentParser(prog='anatractpy')
    sub = p.add_subparsers(dest='command', required=True)
    q = sub.add_parser('streamfa', description='Sample an aligned FA map along each streamline and export classes, TSF, TSV and PNG views.')
    q.add_argument('input', help='Input TCK in RAS+ mm')
    q.add_argument('fa', help='Aligned 3D FA NIfTI')
    q.add_argument('output', help='New output directory')
    q.add_argument('--reference', help='Optional aligned anatomical NIfTI for the PNG background')
    q.add_argument('--points', type=int, default=24, help='Uniform arclength samples per streamline (default 24)')
    q.add_argument('--no-png', action='store_true', help='Only export quantitative and tractogram products')
    args = p.parse_args(argv)
    from .api.streamfa import streamfa
    report = streamfa(args.input,args.fa,args.output,reference=args.reference,points=args.points,png=not args.no_png)
    print(json.dumps(report,indent=2,allow_nan=False))
    return 0
