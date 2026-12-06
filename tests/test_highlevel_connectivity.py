import csv
import json
import subprocess
import sys

import nibabel as nib
import numpy as np
import pytest
import anatractpy as atp
from anatractpy.population.science import save_tck
from anatractpy.api.structural_connectivity import _read_matrix,_write_matrix,_selected_edges


def fixture(tmp_path, affine=None):
    if affine is None: affine=np.eye(4)
    data=np.zeros((6,3,3),dtype=np.int16); data[0:2]=2; data[3:5]=9
    atlas=tmp_path/'atlas.nii.gz'; nib.save(nib.Nifti1Image(data,affine),atlas)
    curves=[[[0,0,0],[4,0,0]],[[4,1,0],[0,1,0]],[[0,0,0],[1,0,0]],[[0,0,0],[2,0,0]],[[0,0,0],[8,0,0]]]
    src=tmp_path/'a.tck'; save_tck(src,[nib.affines.apply_affine(affine,c) for c in curves])
    return src,atlas


def test_connectome_counts(tmp_path):
    src,atlas=fixture(tmp_path); out=tmp_path/'m.csv'
    r=atp.connectome(src,atlas,out)
    assert r['assigned_streamlines']==3 and r['self_connections']==1
    assert r['unassigned_background']==1 and r['unassigned_outside_grid']==1
    labels,m=_read_matrix(out); assert labels==(2,9)
    np.testing.assert_array_equal(m,[[1,2],[2,0]])


def test_connectome_affine(tmp_path):
    a=np.array([[0,-2,0,20],[3,0,0,-10],[0,0,4,8],[0,0,0,1.]])
    src,atlas=fixture(tmp_path,a); out=tmp_path/'m.csv'; atp.connectome(src,atlas,out)
    np.testing.assert_array_equal(_read_matrix(out)[1],[[1,2],[2,0]])


def test_invalid_atlas(tmp_path):
    src,atlas=fixture(tmp_path)
    nib.save(nib.Nifti1Image(np.full((6,3,3),1.5),np.eye(4)),atlas)
    out=tmp_path/'m.csv'
    with pytest.raises(ValueError): atp.connectome(src,atlas,out)
    assert not out.exists()


def test_empty_tractogram(tmp_path):
    src,atlas=fixture(tmp_path); save_tck(src,[]); out=tmp_path/'m.csv'
    assert atp.connectome(src,atlas,out)['assigned_streamlines']==0
    np.testing.assert_array_equal(_read_matrix(out)[1],np.zeros((2,2)))


def test_overwrite(tmp_path):
    src,atlas=fixture(tmp_path); out=tmp_path/'m.csv'; atp.connectome(src,atlas,out)
    old=out.read_bytes()
    with pytest.raises(FileExistsError): atp.connectome(src,atlas,out)
    assert out.read_bytes()==old
    atp.connectome(src,atlas,out,force=True)


def matrices(tmp_path):
    paths=[tmp_path/f'sub-{x}.csv' for x in ('A','B','C')]
    for p,m in zip(paths,[[[1,4],[4,0]],[[0,2],[2,0]],[[0,0],[0,0]]]):
        _write_matrix(p,[2,9],np.array(m))
    return paths


def test_cohort_mean(tmp_path):
    paths=matrices(tmp_path); out=tmp_path/'out'
    r=atp.connectome_mean(paths,out)
    assert r['participant_count']==3
    np.testing.assert_allclose(_read_matrix(out/'mean.csv')[1],[[1/3,2],[2,0]])
    np.testing.assert_allclose(_read_matrix(out/'presence.csv')[1],[[1/3,2/3],[2/3,0]])
    np.testing.assert_array_equal(_read_matrix(out/'consensus_0.5.csv')[1],[[0,2],[2,0]])
    assert not _read_matrix(out/'consensus_0.75.csv')[1].any()


def test_presence_boundary(tmp_path):
    paths=matrices(tmp_path); out=tmp_path/'out'
    atp.connectome_mean(paths,out,thresholds=[1/3],positive_threshold=2)
    np.testing.assert_array_equal(_read_matrix(out/'presence.csv')[1],[[0,1/3],[1/3,0]])
    np.testing.assert_array_equal(_read_matrix(out/f'consensus_{1/3}.csv')[1],[[0,2],[2,0]])


def test_mismatched_ids(tmp_path):
    paths=matrices(tmp_path); _write_matrix(paths[1],[9,2],np.zeros((2,2)))
    with pytest.raises(ValueError,match='ordering'): atp.connectome_mean(paths,tmp_path/'out')
    assert not (tmp_path/'out').exists()


def test_duplicate(tmp_path):
    paths=matrices(tmp_path)
    with pytest.raises(ValueError,match='Duplicate'): atp.connectome_mean([paths[0],paths[0]],tmp_path/'out')


def test_matrix_validation(tmp_path):
    p=tmp_path/'m.csv'; _write_matrix(p,[2,9],np.array([[0,1],[2,0]]))
    with pytest.raises(ValueError,match='symmetric'): _read_matrix(p)


def test_top_k():
    m=np.array([[100,4,2],[4,0,3],[2,3,0]])
    assert _selected_edges(m,1)==[(0,1),(1,2)]
    assert _selected_edges(m,0)==[(0,1),(0,2),(1,2)]


def test_render(tmp_path):
    p=matrices(tmp_path)[0]; out=tmp_path/'fig.png'
    names=tmp_path/'labels.tsv'; names.write_text('id\tname\n2\tA\n9\tB\n')
    result=atp.connectogram(p,out,labels=names)
    assert result['edge_count']==1 and out.read_bytes().startswith(b'\x89PNG')


def test_cli(tmp_path):
    src,atlas=fixture(tmp_path); out=tmp_path/'m.csv'
    r=subprocess.run([sys.executable,'-m','anatractpy','connectome',str(src),str(atlas),str(out)],capture_output=True,text=True,check=True)
    assert json.loads(r.stdout)['assigned_streamlines']==3
