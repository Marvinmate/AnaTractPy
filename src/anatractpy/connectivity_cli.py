"""CLI for generic labeled structural connectivity."""
import argparse
import json

COMMANDS=('connectome','connectome-mean','connectogram')


def main(argv=None):
    parser=argparse.ArgumentParser(prog='anatractpy')
    subs=parser.add_subparsers(dest='command',required=True)
    p=subs.add_parser('connectome',description='Count both-endpoint assignments in an aligned integer atlas; no radial search')
    p.add_argument('input',help='Input TCK'); p.add_argument('atlas',help='3D integer label NIfTI, same RAS+ mm space')
    p.add_argument('output',help='Labeled symmetric CSV'); p.add_argument('--force',action='store_true')
    p=subs.add_parser('connectome-mean',description='Equal-participant mean and connection prevalence; same atlas and matrix definitions')
    p.add_argument('input',help='Directory containing one labeled CSV per participant'); p.add_argument('output',help='New output directory')
    p.add_argument('--pattern',default='*.csv'); p.add_argument('--thresholds',default='0.5,0.75,0.9',help='Comma-separated inclusive prevalence fractions')
    p.add_argument('--positive-threshold',type=float,default=0.,help='Connection must exceed this value to count as present')
    p=subs.add_parser('connectogram',description='Render positive undirected edges; self connections omitted')
    p.add_argument('matrix'); p.add_argument('output',help='PNG, SVG or PDF')
    p.add_argument('--top-k',type=int,default=12,help='Union of strongest K edges per node; 0 displays all (default: 12)')
    p.add_argument('--labels',help='Optional TSV with id and name columns'); p.add_argument('--force',action='store_true')
    args=parser.parse_args(argv)
    from .api import structural_connectivity as api
    from nibabel.filebasedimages import ImageFileError
    from nibabel.streamlines.tractogram_file import DataError
    try:
        if args.command=='connectome':
            report=api.connectome(args.input,args.atlas,args.output,force=args.force)
        elif args.command=='connectome-mean':
            report=api.connectome_mean(args.input,args.output,pattern=args.pattern,thresholds=tuple(float(t) for t in args.thresholds.split(',')),positive_threshold=args.positive_threshold)
        else:
            report=api.connectogram(args.matrix,args.output,top_k=args.top_k,labels=args.labels,force=args.force)
        print(json.dumps(report,indent=2,allow_nan=False))
    except (OSError,ValueError,RuntimeError,EOFError,ImageFileError,DataError) as exc:
        parser.exit(1,f'Error: {exc}\n')
    return 0
