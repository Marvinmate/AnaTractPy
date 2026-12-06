import json
import subprocess
import sys
import nibabel as nib
import numpy as np
import pytest
import anatractpy as atp


def image(path,values,affine=None):
    img=nib.Nifti1Image(np.array(values,dtype=np.float32).reshape(-1,1,1),np.eye(4) if affine is None else affine)
    img.header.set_xyzt_units('mm'); nib.save(img,path); return path


def read(path): return nib.load(path).get_fdata().ravel()


def test_weighted(tmp_path):
    f=image(tmp_path/'fa.nii',[.5,.3,.2]); d=image(tmp_path/'d.nii',[10,2,1]); r=atp.microstructure_stats(f,d)
    assert r['mean']==pytest.approx(1/3); assert r['density_weighted_mean']==pytest.approx(5.8/13)


def test_mask_zero(tmp_path):
    f=image(tmp_path/'fa.nii',[0,.5]); d=image(tmp_path/'d.nii',[0,2]); m=image(tmp_path/'mask.nii',[1,1]); r=atp.microstructure_stats(f,d,mask=m)
    assert r['mean']==pytest.approx(.25) and r['density_weighted_mean']==pytest.approx(.5)


def test_missing(tmp_path):
    f=image(tmp_path/'fa.nii',[np.nan,.5]); d=image(tmp_path/'d.nii',[1,1]); assert atp.microstructure_stats(f,d)['mean'] is None
    r=atp.microstructure_stats(f,d,missing='omit'); assert r['mean']==.5 and r['coverage']==.5


def test_empty(tmp_path):
    f=image(tmp_path/'fa.nii',[.4]); d=image(tmp_path/'d.nii',[0]); assert atp.microstructure_stats(f,d)['mean'] is None


def test_invalid_density(tmp_path):
    f=image(tmp_path/'fa.nii',[.4]); d=image(tmp_path/'d.nii',[-1]);
    with pytest.raises(ValueError): atp.microstructure_stats(f,d)


def test_grid(tmp_path):
    f=image(tmp_path/'fa.nii',[.4]); a=np.eye(4); a[0,3]=1; d=image(tmp_path/'d.nii',[1],a)
    with pytest.raises(ValueError,match='grid mismatch'): atp.microstructure_stats(f,d)


def test_mean_coverage(tmp_path):
    a=image(tmp_path/'sub-A.nii',[0,.4,np.nan]); b=image(tmp_path/'sub-B.nii',[.6,.8,.2]); o=tmp_path/'out'
    atp.microstructure_mean([a,b],o,reference=a,min_coverage=.75)
    np.testing.assert_allclose(read(o/'mean.nii.gz'),[.3,.6,np.nan],atol=1e-6)
    np.testing.assert_allclose(read(o/'std.nii.gz'),[.3,.2,np.nan],atol=1e-6)
    np.testing.assert_allclose(read(o/'coverage.nii.gz'),[1,1,.5])


def test_positive_only(tmp_path):
    a=image(tmp_path/'sub-A.nii',[0]); b=image(tmp_path/'sub-B.nii',[.4]); o=tmp_path/'out'
    atp.microstructure_mean([a,b],o,reference=a,min_coverage=.5,positive_only=True)
    assert read(o/'mean.nii.gz')[0]==pytest.approx(.4); assert read(o/'coverage.nii.gz')[0]==.5


def test_density_mean(tmp_path):
    a=image(tmp_path/'sub-A.nii',[0,2]); b=image(tmp_path/'sub-B.nii',[4,2]); o=tmp_path/'out'
    atp.density_mean([a,b],o,reference=a)
    np.testing.assert_allclose(read(o/'mean.nii.gz'),[2,2]); np.testing.assert_allclose(read(o/'occurrence.nii.gz'),[.5,1])


def test_duplicate(tmp_path):
    a=image(tmp_path/'sub-A_ses-1.nii',[1]); b=image(tmp_path/'sub-A_ses-2.nii',[2]);
    with pytest.raises(ValueError,match='Duplicate'): atp.density_mean([a,b],tmp_path/'out',reference=a)


def test_no_overwrite(tmp_path):
    a=image(tmp_path/'sub-A.nii',[1]); out=tmp_path/'out'; out.mkdir()
    with pytest.raises(FileExistsError): atp.density_mean([a],out,reference=a)


def test_cli(tmp_path):
    f=image(tmp_path/'fa.nii',[.4]); d=image(tmp_path/'d.nii',[1]); r=subprocess.run([sys.executable,'-m','anatractpy','microstructure',str(f),str(d)],capture_output=True,text=True,check=True)
    assert json.loads(r.stdout)['mean']==pytest.approx(.4)
