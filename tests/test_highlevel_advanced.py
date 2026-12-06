import json
import subprocess
import sys

import nibabel as nib
import numpy as np
import pytest

import anatractpy as atp
from anatractpy.population.science import save_tck


@pytest.fixture
def data(tmp_path):
    a, b = tmp_path/'a.tck', tmp_path/'b.tck'
    curves = [np.array([[1,1,1],[4,1,1]]), np.array([[1,2,1],[1,6,1]]), np.array([[2,2,2],[2,2,7]])]
    save_tck(a, curves[:2]); save_tck(b, curves[2:])
    return a,b,curves


def assert_curves(path, expected):
    actual = list(atp.load(path).streamlines)
    assert len(actual) == len(expected)
    for x,y in zip(actual, expected):
        np.testing.assert_allclose(x,y,atol=1e-5,rtol=0)


def test_merge(data,tmp_path):
    a,b,curves = data
    out = tmp_path/'out.tck'
    assert atp.merge([a,b]).save(out)['streamline_count'] == 3
    assert_curves(out,curves)


def test_merge_protect_all_sources(data,tmp_path):
    a,b,_ = data
    original = b.read_bytes()
    with pytest.raises(ValueError): atp.merge([a,b]).save(b,force=True)
    assert b.read_bytes() == original
    with pytest.raises(ValueError): atp.merge([a,a])


def test_split(data,tmp_path):
    a,b,curves = data
    joined = tmp_path/'joined.tck'
    atp.merge([a,b]).save(joined)
    out = tmp_path/'parts'
    result = atp.split(joined,out,size=2)
    assert result['part_count'] == 2
    assert result['streamline_count'] == 3
    assert_curves(out/'part_000001.tck',curves[:2])
    assert_curves(out/'part_000002.tck',curves[2:])
    with pytest.raises(FileExistsError): atp.split(joined,out,size=2)


def test_split_empty(tmp_path):
    a = tmp_path/'empty.tck'; save_tck(a,[])
    result = atp.split(a,tmp_path/'parts',size=2)
    assert result['streamline_count'] == result['part_count'] == 0


def test_split_invalid(tmp_path):
    a = tmp_path/'bad.tck'; save_tck(a,[np.array([[0,0,0],[1,0,0]]),np.array([[0,0,0],[0,0,0]])])
    out = tmp_path/'parts'
    with pytest.raises(ValueError): atp.split(a,out,size=1)
    assert not out.exists()
    with pytest.raises(ValueError): atp.split(a,out,size=0)


def test_transform(data,tmp_path):
    a,_,curves = data
    mat = np.array([[0,-2,0,10],[1,0,0,20],[0,0,3,30],[0,0,0,1]],float)
    out = tmp_path/'transformed.tck'
    atp.transform(a,affine=mat).save(out)
    assert_curves(out,[nib.affines.apply_affine(mat,s) for s in curves[:2]])
    restored = tmp_path/'restored.tck'
    atp.transform(out,affine=mat,inverse=True).save(restored)
    assert_curves(restored,curves[:2])


def test_transform_invalid(data):
    with pytest.raises(ValueError): atp.transform(data[0],affine=np.zeros((4,4)))
    with pytest.raises(ValueError): atp.transform(data[0],affine=np.diag([1,1,0,1]))


def test_convert_roundtrip(data,tmp_path):
    a,_,curves = data
    # Oblique, anisotropic grid; conversion does not alter world coordinates.
    theta = .3
    aff = np.array([[2*np.cos(theta),-3*np.sin(theta),0,-20],[2*np.sin(theta),3*np.cos(theta),0,-20],[0,0,1.5,-10],[0,0,0,1]])
    ref = tmp_path/'ref.nii.gz'; nib.save(nib.Nifti1Image(np.zeros((30,30,30),np.uint8),aff),ref)
    trk = tmp_path/'out.trk'
    assert atp.convert(a,trk,reference=ref)['streamline_count'] == 2
    assert_curves(trk,curves[:2])
    hdr = nib.streamlines.load(str(trk),lazy_load=True).header
    np.testing.assert_allclose(hdr['voxel_to_rasmm'],aff,atol=1e-5)
    out = tmp_path/'back.tck'
    atp.convert(trk,out)
    assert_curves(out,curves[:2])
    with pytest.raises(FileExistsError): atp.convert(a,trk,reference=ref)


def test_convert_requires_reference(data,tmp_path):
    with pytest.raises(ValueError): atp.convert(data[0],tmp_path/'out.trk')


def test_convert_metadata_guard(tmp_path):
    trk = tmp_path/'meta.trk'
    curves = [np.array([[1,1,1],[2,2,2]],np.float32)]
    tr = nib.streamlines.Tractogram(curves,data_per_point={'FA':[np.array([[.4],[.5]],np.float32)]},affine_to_rasmm=np.eye(4))
    nib.streamlines.TrkFile(tr).save(str(trk))
    out = tmp_path/'out.tck'
    with pytest.raises(ValueError): atp.convert(trk,out)
    assert not out.exists()
    assert atp.convert(trk,out,drop_metadata=True)['dropped_trk_metadata']
    assert_curves(out,curves)


def test_cli(data,tmp_path):
    a,b,curves = data
    out = tmp_path/'out.tck'
    run = subprocess.run([sys.executable,'-m','anatractpy','merge',str(a),str(b),str(out)],capture_output=True,text=True,check=True)
    assert json.loads(run.stdout)['streamline_count'] == 3
    assert_curves(out,curves)
