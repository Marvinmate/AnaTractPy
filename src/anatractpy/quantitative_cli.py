"""CLI for quantitative map statistics."""
import argparse
import json
COMMANDS=('microstructure','microstructure-mean','density-mean')

def main(argv=None):
    parser=argparse.ArgumentParser(prog='anatractpy')
    sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('microstructure',description='Statistics on an aligned scalar and density map')
    p.add_argument('metric'); p.add_argument('density'); p.add_argument('--mask',help='Optional aligned binary mask')
    p.add_argument('--missing',choices=['strict','omit'],default='strict')
    for name in ('microstructure-mean','density-mean'):
        p=sub.add_parser(name,description='One aligned map per participant; no registration or harmonization')
        p.add_argument('input'); p.add_argument('output',help='New output directory'); p.add_argument('--reference',required=True)
        p.add_argument('--pattern',default='*.nii*')
        if name=='microstructure-mean':
            p.add_argument('--min-coverage',type=float,default=.9,help='Minimum valid fraction (default: 0.9)')
            p.add_argument('--positive-only',action='store_true',help='Treat nonpositive scalar values as missing')
    a=parser.parse_args(argv)
    from .api import quantitative as q
    from nibabel.filebasedimages import ImageFileError
    try:
        if a.command=='microstructure': r=q.microstructure_stats(a.metric,a.density,mask=a.mask,missing=a.missing)
        elif a.command=='microstructure-mean': r=q.microstructure_mean(a.input,a.output,reference=a.reference,pattern=a.pattern,min_coverage=a.min_coverage,positive_only=a.positive_only)
        else: r=q.density_mean(a.input,a.output,reference=a.reference,pattern=a.pattern)
        print(json.dumps(r,indent=2,allow_nan=False))
    except (OSError,ValueError,RuntimeError,ImageFileError) as exc:
        parser.exit(1,f'Error: {exc}\n')
    return 0
