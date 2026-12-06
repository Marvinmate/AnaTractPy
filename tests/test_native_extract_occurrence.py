"""Strict output parity for the final two performance-only changes."""
import numpy as np
import nibabel as nib
import pytest
from anatractpy.api import tractography as tr, spatial as sp
from anatractpy.population.science import save_tck


@pytest.mark.parametrize('seed', [12, 42, 99])
def test_intersection_random(seed):
    rng=np.random.default_rng(seed)
    support=np.ascontiguousarray(rng.random((9,8,7))<.035)
    for _ in range(160):
        p=rng.uniform(-5,14,(rng.integers(2,25),3))
        assert tr._intersection_native(p,support)==tr._intersection_python(p,support)


def test_intersection_boundaries():
    shape=(6,6,6)
    curves=[[[0,0,0],[6,6,6]],[[6,6,6],[0,0,0]],
            [[-2,1.5,1.5],[8,1.5,1.5]],[[6,0,0],[6,3,0]],
            [[0,0,0],[0,0,0],[4,0,0]],[[1,1,1],[1,1,1]],
            [[0,1-1e-12,1],[5,1+1e-12,1]],[[6,6,0],[7,7,0]],
            [[0,1,0],[2,1,0],[0,1,0]],[[0,0,0],[6,6,0]]]
    for idx in np.ndindex(shape):
        mask=np.zeros(shape,bool); mask[idx]=True
        for points in curves:
            p=np.array(points,dtype=float)
            assert tr._intersection_native(p,mask)==tr._intersection_python(p,mask)


@pytest.mark.parametrize('mode',['intersection','endpoint','both-endpoints'])
def test_extract_exact_file(tmp_path,monkeypatch,mode):
    affine=np.array([[1.3,.2,.1,4],[-.2,2.,.3,-5],[.1,-.1,.8,2],[0,0,0,1.]])
    rng=np.random.default_rng(42); shape=(9,8,7)
    mask=np.zeros(shape,np.uint8); mask[2:4,2:5,2:4]=1
    ref=tmp_path/'roi.nii.gz'; nib.save(nib.Nifti1Image(mask,affine),ref)
    actual_affine=nib.load(ref).affine
    curves=[rng.uniform(-3,12,(rng.integers(2,18),3)) for _ in range(150)]
    curves.extend([np.array([[0.,3,3],[7,3,3]]),np.array([[2,3,3],[3,3,3]]),np.array([[0,0,0],[1,0,0]])])
    source=tmp_path/'input.tck'; save_tck(source,[nib.affines.apply_affine(actual_affine,c).astype(np.float32) for c in curves])
    out=tmp_path/'native.tck'; actual=tr.extract(source,mask=ref,mode=mode).save(out)
    monkeypatch.setattr(tr,'_intersection_native',tr._intersection_python)
    before=tmp_path/'python.tck'; expected=tr.extract(source,mask=ref,mode=mode).save(before)
    assert actual['streamline_count']==expected['streamline_count']
    assert out.read_bytes()==before.read_bytes()


@pytest.mark.parametrize('oblique',[False,True])
def test_occurrence_exact_map(tmp_path,monkeypatch,oblique):
    affine=np.array([[1.3,.2,.1,4],[-.2,2.,.3,-5],[.1,-.1,.8,2],[0,0,0,1.]]) if oblique else np.eye(4)
    shape=(9,8,7); ref=tmp_path/'ref.nii.gz'; nib.save(nib.Nifti1Image(np.zeros(shape,np.uint8),affine),ref)
    affine=nib.load(ref).affine; rng=np.random.default_rng(123); paths=[]
    for i,n in enumerate((30,17,0,8)):
        path=tmp_path/f'sub-{i}.tck'; paths.append(path)
        curves=[nib.affines.apply_affine(affine,rng.uniform(-4,12,(rng.integers(2,18),3))).astype(np.float32) for _ in range(n)]
        save_tck(path,curves)
    out=tmp_path/'native.nii.gz'; actual=sp.occurrence(paths,out,reference=ref)
    monkeypatch.setattr(sp,'_density_counts',sp._counts)
    before=tmp_path/'python.nii.gz'; expected=sp.occurrence(paths,before,reference=ref)
    a,b=nib.load(out),nib.load(before)
    np.testing.assert_array_equal(np.asanyarray(a.dataobj),np.asanyarray(b.dataobj))
    np.testing.assert_array_equal(a.affine,b.affine)
    assert a.header.binaryblock==b.header.binaryblock
    actual.pop('output'); expected.pop('output'); assert actual==expected
    assert actual['participant_count']==4 and actual['empty_participants']==1
