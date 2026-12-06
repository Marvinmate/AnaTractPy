"""Final high-level anatomical, population and QC commands."""
import argparse
import json
import subprocess
COMMANDS=('nuclei','classify','population-mean','consensus','centroid','bootstrap','qc','render')


def main(argv=None):
    p=argparse.ArgumentParser(prog='anatractpy'); subs=p.add_subparsers(dest='command',required=True)
    for name in ('nuclei','classify'):
        q=subs.add_parser(name,description='Direct atlas endpoint assignment in shared RAS+ mm; no radial search')
        q.add_argument('input'); q.add_argument('atlas'); q.add_argument('output'); q.add_argument('--force',action='store_true')
        if name=='nuclei': q.add_argument('--labels',required=True,help='Comma-separated positive nucleus label IDs')
    for name in ('population-mean','consensus'):
        q=subs.add_parser(name,description='One TCK per participant, already in common template space; external MRtrix tools required')
        q.add_argument('input'); q.add_argument('output'); q.add_argument('--reference',required=True); q.add_argument('--pattern',default='*.tck'); q.add_argument('--seed',type=int,default=42)
        if name=='population-mean':
            q.add_argument('--mask',required=True,help='Aligned binary brain mask'); q.add_argument('--method',choices=('stratified','geometric','both'),default='stratified')
            q.add_argument('--thresholds',default='0.5,0.75,0.9'); q.add_argument('--mdf',type=float,default=4.); q.add_argument('--endpoint',type=float,default=6.)
            q.add_argument('--workers',type=int,default=1)
    q=subs.add_parser('centroid',description='Historical equal-participant centroids from a consensus run'); q.add_argument('input'); q.add_argument('output')
    q=subs.add_parser('bootstrap',description='Historical fixed and reconstruction bootstrap from a stratified population-mean run'); q.add_argument('input'); q.add_argument('output'); q.add_argument('--fixed',type=int,default=1000); q.add_argument('--reconstruction',type=int,default=50); q.add_argument('--block-size',type=int,default=100)
    q=subs.add_parser('qc',description='Geometric QC; optional FOV check, not anatomical validation'); q.add_argument('input'); q.add_argument('--reference')
    q=subs.add_parser('render',description='Three orthogonal RAS projections, not slice intersections'); q.add_argument('input'); q.add_argument('output'); q.add_argument('--reference'); q.add_argument('--max-streamlines',type=int,default=2000); q.add_argument('--seed',type=int,default=42); q.add_argument('--force',action='store_true')
    a=p.parse_args(argv)
    from .api import final_workflows as f
    from nibabel.filebasedimages import ImageFileError
    from nibabel.streamlines.tractogram_file import DataError
    try:
        if a.command=='nuclei': r=f.nuclei_connections(a.input,a.atlas,a.output,labels=[int(x) for x in a.labels.split(',')],force=a.force)
        elif a.command=='classify': r=f.classify_streamlines(a.input,a.atlas,a.output,force=a.force)
        elif a.command=='population-mean': r=f.population_mean(a.input,a.output,reference=a.reference,mask=a.mask,method=a.method,thresholds=a.thresholds,mdf=a.mdf,endpoint=a.endpoint,workers=a.workers,seed=a.seed,pattern=a.pattern)
        elif a.command=='consensus': r=f.consensus_spatial(a.input,a.output,reference=a.reference,pattern=a.pattern,seed=a.seed)
        elif a.command=='centroid': r=f.centroid_population(a.input,a.output)
        elif a.command=='bootstrap': r=f.bootstrap_population(a.input,a.output,fixed=a.fixed,reconstruction=a.reconstruction,block_size=a.block_size)
        elif a.command=='qc': r=f.qc_tractogram(a.input,reference=a.reference)
        else: r=f.render_tractogram(a.input,a.output,reference=a.reference,max_streamlines=a.max_streamlines,seed=a.seed,force=a.force)
        print(json.dumps(r,indent=2,allow_nan=False))
    except (ValueError,OSError,RuntimeError,EOFError,ImageFileError,DataError,subprocess.CalledProcessError) as exc:
        p.exit(1,f'Error: {exc}\n')
    return 0
