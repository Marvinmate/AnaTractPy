import csv
import json
import subprocess
import sys

import nibabel as nib
import numpy as np
import pytest
import anatractpy as atp
from anatractpy.population.science import save_tck


def tck(path, curves):
    save_tck(path,[np.asarray(c,dtype=np.float32) for c in curves])
    return path


def nii(path, data=None, affine=None):
    if data is None: data=np.zeros((5,4,3),dtype=np.float32)
    if affine is None: affine=np.eye(4)
    image=nib.Nifti1Image(data,affine)
    image.header.set_xyzt_units('mm')
    nib.save(image,path)
    return path


def read(path):
    return np.asanyarray(nib.load(path).dataobj)


def rows(path):
    with path.open() as f: return list(csv.DictReader(f,delimiter='\t'))


def test_density_crossing_and_revisit(tmp_path):
    ref=nii(tmp_path/'ref.nii.gz')
    source=tck(tmp_path/'a.tck',[[[0,0,0],[4,0,0],[0,0,0]],[[2,0,0],[2,2,0]]])
    out=tmp_path/'d.nii.gz'
    report=atp.density_map(source,out,reference=ref)
    assert report['streamline_count']==2
    np.testing.assert_array_equal(read(out)[:,0,0],[1,1,2,1,1])
    assert read(out).sum()==8


def test_density_clips_outside(tmp_path):
    ref=nii(tmp_path/'ref.nii.gz')
    src=tck(tmp_path/'a.tck',[[[-10,0,0],[10,0,0]],[[0,10,0],[4,10,0]]])
    out=tmp_path/'d.nii'
    r=atp.density_map(src,out,reference=ref)
    assert r['streamlines_without_grid_overlap']==1
    np.testing.assert_array_equal(read(out)[:,0,0],np.ones(5))


def test_density_oblique(tmp_path):
    affine=np.array([[0,-2,0,20],[2,0,0,-10],[0,0,3,7],[0,0,0,1.]])
    ref=nii(tmp_path/'ref.nii.gz',affine=affine)
    src=tck(tmp_path/'a.tck',[nib.affines.apply_affine(affine,[[0,1,1],[4,1,1]])])
    out=tmp_path/'d.nii.gz'; atp.density_map(src,out,reference=ref)
    assert read(out).sum()==5
    np.testing.assert_allclose(nib.load(out).affine,affine)
    np.testing.assert_array_equal(read(out)[:,1,1],np.ones(5))


def test_endpoints(tmp_path):
    ref=nii(tmp_path/'ref.nii.gz')
    src=tck(tmp_path/'a.tck',[[[0,0,0],[4,0,0]],[[0,0,0],[.1,0,0]],[[-2,0,0],[2,0,0]]])
    out=tmp_path/'e.nii.gz'; r=atp.endpoints(src,out,reference=ref)
    np.testing.assert_array_equal(read(out)[:,0,0],[3,0,1,0,1])
    assert r['out_of_grid_endpoints']==1


def test_occurrence_empty_denominator(tmp_path):
    ref=nii(tmp_path/'ref.nii.gz')
    a=tck(tmp_path/'sub-A.tck',[[[0,0,0],[4,0,0]]]*3)
    b=tck(tmp_path/'sub-B.tck',[[[2,0,0],[4,0,0]]])
    c=tck(tmp_path/'sub-C.tck',[])
    out=tmp_path/'o.nii.gz'; r=atp.occurrence([a,b,c],out,reference=ref)
    assert r['participant_count']==3 and r['empty_participants']==1
    np.testing.assert_allclose(read(out)[:,0,0],[1/3,1/3,2/3,2/3,2/3])


def test_occurrence_duplicate_subject(tmp_path):
    ref=nii(tmp_path/'ref.nii.gz')
    a=tck(tmp_path/'sub-A_ses-1.tck',[]); b=tck(tmp_path/'sub-A_ses-2.tck',[])
    with pytest.raises(ValueError,match='Duplicate participant'):
        atp.occurrence([a,b],tmp_path/'o.nii',reference=ref)


def test_sample_linear(tmp_path):
    ref=nii(tmp_path/'FA.nii.gz',np.indices((5,4,3),dtype=np.float32)[0]/4)
    a=tck(tmp_path/'a.tck',[[[.5,0,0],[1.5,0,0],[3.5,0,0]]])
    out=tmp_path/'s.tsv'; atp.sample(a,ref,out)
    r=rows(out)[0]
    assert float(r['value_mean'])==pytest.approx((.125+.375+.875)/3)
    assert r['value_valid_points']=='3'


def test_sample_missing(tmp_path):
    ref=nii(tmp_path/'FA.nii.gz',np.ones((5,4,3),dtype=np.float32))
    a=tck(tmp_path/'a.tck',[[[-1,0,0],[2,0,0]]])
    out=tmp_path/'s.tsv'; atp.sample(a,ref,out)
    assert rows(out)[0]['value_mean']=='' and rows(out)[0]['value_valid_points']=='1'
    atp.sample(a,ref,out,missing='omit',force=True)
    assert float(rows(out)[0]['value_mean'])==1


def test_sample_nearest_and_zero(tmp_path):
    ref=nii(tmp_path/'FA.nii.gz',np.indices((5,4,3),dtype=np.float32)[0])
    a=tck(tmp_path/'a.tck',[[[.49,0,0],[.51,0,0]]])
    out=tmp_path/'s.tsv'; atp.sample(a,ref,out,interpolation='nearest',stat='pointwise')
    assert [float(r['value']) for r in rows(out)]==[0,1]


def test_sample_multiple_maps(tmp_path):
    fa=nii(tmp_path/'FA.nii.gz',np.ones((5,4,3),dtype=np.float32)*.5)
    md=nii(tmp_path/'MD.nii.gz',np.ones((5,4,3),dtype=np.float32)*.001)
    a=tck(tmp_path/'a.tck',[[[1,1,1],[2,1,1]]])
    out=tmp_path/'s.tsv'; atp.sample(a,output=out,maps={'fa':fa,'md':md})
    assert float(rows(out)[0]['fa_mean'])==pytest.approx(.5)
    assert float(rows(out)[0]['md_mean'])==pytest.approx(.001)


def test_protect_reference(tmp_path):
    ref=nii(tmp_path/'ref.nii.gz'); a=tck(tmp_path/'a.tck',[])
    before=ref.read_bytes()
    with pytest.raises(ValueError): atp.density_map(a,ref,reference=ref,force=True)
    assert ref.read_bytes()==before


def test_invalid_grid(tmp_path):
    ref=nii(tmp_path/'ref.nii.gz',np.zeros((5,4,3,2),dtype=np.float32)); a=tck(tmp_path/'a.tck',[])
    with pytest.raises(ValueError): atp.density_map(a,tmp_path/'d.nii',reference=ref)


def test_cli(tmp_path):
    ref=nii(tmp_path/'ref.nii.gz'); a=tck(tmp_path/'a.tck',[[[0,0,0],[4,0,0]]]); out=tmp_path/'d.nii.gz'
    result=subprocess.run([sys.executable,'-m','anatractpy','density',str(a),str(out),'--reference',str(ref)],capture_output=True,text=True,check=True)
    assert json.loads(result.stdout)['streamline_count']==1 and read(out).sum()==5
