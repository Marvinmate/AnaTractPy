import csv
import json
import subprocess
import sys

import nibabel as nib
import numpy as np
import pytest

from anatractpy.api.streamfa import streamfa, _sample_points
from anatractpy.population.science import save_tck
from anatractpy.population.products import COLORS


def test_arclength():
    np.testing.assert_allclose(_sample_points(np.array([[0,0,0],[0,0,0],[1,0,0],[3,0,0]]),4),[[0,0,0],[1,0,0],[2,0,0],[3,0,0]])
    assert _sample_points(np.zeros((2,3)),24) is None


def fixture(tmp):
    affine = np.array([[0,-2,0,30],[1.5,0,0,-5],[0,0,1.25,3],[0,0,0,1.]])
    data = np.zeros((14,8,6),np.float64)
    curves=[]
    vals=[.25,.38,.41,.43,.48]
    for k,v in enumerate(vals):
        data[2*k+1:2*k+3,:,:]=v
        curves.append(nib.affines.apply_affine(affine,[[2*k+1,1,2],[2*k+1,3,2],[2*k+1,5,2]]).astype(np.float32))
    curves.append(nib.affines.apply_affine(affine,[[1,1,2],[1,20,2]]).astype(np.float32))
    fa=tmp/'fa.nii.gz'; img=nib.Nifti1Image(data,affine); img.header.set_xyzt_units('mm'); nib.save(img,fa)
    src=tmp/'input.tck'; save_tck(src,curves)
    return src,fa,curves,vals


def test_exports(tmp_path):
    src,fa,curves,vals=fixture(tmp_path)
    out=tmp_path/'out'
    report=streamfa(src,fa,out,png=False)
    assert report['classes']==dict.fromkeys(COLORS,1)
    assert report['valid_streamlines']==5 and report['missing_streamlines']==1
    assert (out/'streamfa.tck').read_bytes()==src.read_bytes()
    with (out/'streamfa.tsv').open() as f: rows=list(csv.DictReader(f,delimiter='\t'))
    np.testing.assert_allclose([float(r['fa_raw_mean']) for r in rows[:5]],vals,atol=1e-7)
    assert rows[-1]['fa_raw_mean']=='NA'
    assert [r['fa_class'] for r in rows]==list(COLORS)
    for r,curve in zip(rows,curves):
        tracks=nib.streamlines.load(str(out/'classes'/f"streamfa_{r['fa_class']}.tck")).streamlines
        assert len(tracks)==1
        np.testing.assert_array_equal(tracks[0],curve)
    scalars=np.fromfile(out/'streamfa.tsf',dtype='<f4',offset=128)
    np.testing.assert_allclose(scalars[:3],[.25]*3)
    assert scalars[-4]==-1 and scalars[-3]==-1 and np.isnan(scalars[-2]) and np.isinf(scalars[-1])
    with pytest.raises(FileExistsError): streamfa(src,fa,out,png=False)


def test_cli_and_png(tmp_path):
    src,fa,_,_=fixture(tmp_path)
    out=tmp_path/'out'
    run=subprocess.run([sys.executable,'-m','anatractpy','streamfa',str(src),str(fa),str(out),'--reference',str(fa)],capture_output=True,text=True,check=True)
    assert json.loads(run.stdout)['streamline_count']==6
    from PIL import Image
    for name in ('axial','coronal','sagittal'):
        with Image.open(out/f'streamfa_{name}.png') as im:
            assert im.width>500 and im.height>500
            a=np.asarray(im)
            assert np.any(a[:,:,0]!=a[:,:,1])
