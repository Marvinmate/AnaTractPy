"""Density-only native backend parity with the unmodified Python oracle."""
from types import SimpleNamespace
import numpy as np
import pytest
import nibabel as nib
from anatractpy.api import spatial
from anatractpy.api import _density
from anatractpy.population.science import save_tck


def check(curves, shape, affine):
    obj = SimpleNamespace(streamlines=curves)
    image = SimpleNamespace(shape=shape)
    inverse = np.linalg.inv(affine)
    before, n0, o0 = spatial._counts(obj, image, inverse)
    after, n1, o1 = spatial._density_counts(obj, image, inverse)
    np.testing.assert_array_equal(after, before)
    assert (n0, o0) == (n1, o1)


@pytest.mark.parametrize('affine', [np.eye(4), np.array([[1.3,.2,.1,4],[-.2,2.,.3,-5],[.1,-.1,.8,2],[0,0,0,1.]])])
def test_native_density_random(affine):
    rng = np.random.default_rng(20261206)
    curves = [nib.affines.apply_affine(affine, rng.uniform(-4, 13, (rng.integers(2,22),3))) for _ in range(150)]
    check(curves, (9,8,7), affine)


def test_native_density_boundaries():
    curves = [np.asarray(c,float) for c in [
        [[-.5,-.5,-.5],[5.5,5.5,5.5]], [[5.5,5.5,5.5],[-.5,-.5,-.5]],
        [[-2,0,0],[8,0,0],[-2,0,0]], [[0,0,0],[0,0,0],[4,0,0]],
        [[-2,-2,-2],[-1,-1,-1]], [[5.5,0,0],[5.5,3,0]],
        [[-.5,0,0],[-.5,3,0]], [[0,.5,0],[5,.5,0]],
        [[0,.5-1e-12,0],[5,.5+1e-12,0]], [[0,0,0],[3.5,3.5,0]]]]
    check(curves, (6,6,6), np.eye(4))
    check([], (6,6,6), np.eye(4))


@pytest.mark.parametrize('curve', [np.zeros((2,3)), np.ones((1,3)), np.array([[0.,0,0],[np.nan,1,1]])])
def test_native_density_rejects_invalid_geometry(curve):
    obj=SimpleNamespace(streamlines=[curve]); img=SimpleNamespace(shape=(4,4,4))
    with pytest.raises(ValueError): spatial._counts(obj,img,np.eye(4))
    with pytest.raises(ValueError): spatial._density_counts(obj,img,np.eye(4))


def test_native_density_public_map(tmp_path):
    ref=tmp_path/'ref.nii.gz'; src=tmp_path/'input.tck'; out=tmp_path/'out.nii.gz'
    affine=np.diag([2.,3.,1.,1.]); nib.save(nib.Nifti1Image(np.zeros((6,6,6),np.float32),affine),ref)
    save_tck(src,[np.array([[0.,0,0],[8,9,0],[0,0,0]],np.float32)])
    obj=spatial._source(src); image,inverse=spatial._grid(ref)
    data,n,outside=spatial._counts(obj,image,inverse)
    report=spatial.density(src,out,reference=ref)
    actual=nib.load(out)
    np.testing.assert_array_equal(np.asanyarray(actual.dataobj),data)
    np.testing.assert_array_equal(actual.affine,image.affine)
    assert actual.get_data_dtype()==np.dtype('int32')
    assert report['streamline_count']==n and report['streamlines_without_grid_overlap']==outside
    assert report['nonzero_voxels']==int(np.count_nonzero(data))
