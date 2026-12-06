"""Spatial maps and image sampling CLI."""
import argparse
import json

COMMANDS=('density','endpoints','occurrence','sample')


def main(argv):
    parser=argparse.ArgumentParser(prog='anatractpy')
    subs=parser.add_subparsers(dest='command',required=True)
    for name in ('density','endpoints','occurrence'):
        p=subs.add_parser(name,description='Input TCK and reference must already share physical RAS+ mm space')
        p.add_argument('input',help='Directory of one TCK per participant' if name=='occurrence' else 'Input TCK')
        p.add_argument('output',help='Output NIfTI (.nii or .nii.gz)')
        p.add_argument('--reference',required=True,help='3D reference NIfTI')
        p.add_argument('--force',action='store_true')
        if name=='occurrence': p.add_argument('--pattern',default='*.tck',help='File selection pattern (default: *.tck)')
    p=subs.add_parser('sample',description='Sample stored streamline vertices from aligned 3D NIfTI maps')
    p.add_argument('input'); p.add_argument('files',nargs='+',help='IMAGE OUTPUT.tsv or OUTPUT.tsv with named metrics')
    for name in ('fa','md','rd','ad'): p.add_argument('--'+name)
    p.add_argument('--interpolation',choices=('linear','nearest'),default='linear')
    p.add_argument('--stat',choices=('mean','median','std','min','max','pointwise'),default='mean')
    p.add_argument('--missing',choices=('strict','omit'),default='strict')
    p.add_argument('--force',action='store_true')
    args=parser.parse_args(argv)
    from .api import spatial as api
    from nibabel.filebasedimages import ImageFileError
    from nibabel.streamlines.tractogram_file import DataError
    try:
        if args.command=='sample':
            maps={name:getattr(args,name) for name in ('fa','md','rd','ad') if getattr(args,name) is not None}
            if maps and len(args.files)==1:
                report=api.sample(args.input,output=args.files[0],maps=maps,interpolation=args.interpolation,stat=args.stat,missing=args.missing,force=args.force)
            elif not maps and len(args.files)==2:
                report=api.sample(args.input,*args.files,interpolation=args.interpolation,stat=args.stat,missing=args.missing,force=args.force)
            else: raise ValueError('Use IMAGE OUTPUT.tsv or OUTPUT.tsv with --fa/--md/--rd/--ad')
        else:
            kw={'reference':args.reference,'force':args.force}
            if args.command=='occurrence': kw['pattern']=args.pattern
            report=getattr(api,args.command)(args.input,args.output,**kw)
        print(json.dumps(report,indent=2,allow_nan=False))
    except (OSError,ValueError,RuntimeError,EOFError,ImageFileError,DataError) as exc:
        parser.exit(1,f'Error: {exc}\n')
    return 0
