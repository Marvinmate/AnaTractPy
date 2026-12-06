import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import anatractpy as atp
from anatractpy.population.science import save_tck
from anatractpy.api import final_workflows as f


def tck(path,curves):
    save_tck(path,[np.asarray(c,dtype=np.float32) for c in curves]); return path


def image(path,data,affine=None):
    img=nib.Nifti1Image(np.asarray(data,dtype=np.float32),np.eye(4) if affine is None else affine)
    img.header.set_xyzt_units('mm'); nib.save(img,path); return path


def read_tsv(path):
    with path.open() as h: return list(csv.DictReader(h,delimiter='\t'))


@pytest.fixture
def atlas_case(tmp_path):
    data=np.zeros((12,4,4)); data[0:3]=10; data[7:]=30
    atlas=image(tmp_path/'atlas.nii.gz',data)
    curves=[[[1,1,1],[8,1,1]],[[8,1,1],[1,1,1]],[[1,1,1],[2,1,1]],[[1,1,1],[5,1,1]],[[1,1,1],[20,1,1]]]
    return tck(tmp_path/'tracks.tck',curves),atlas


def test_classify(atlas_case,tmp_path):
    src,atlas=atlas_case; out=tmp_path/'class.tsv'
    r=atp.classify_streamlines(src,atlas,out); rows=read_tsv(out)
    assert r['assigned_streamlines']==3
    assert rows[0]['label_low']==rows[1]['label_low']=='10'
    assert rows[1]['endpoint_1']=='30'
    assert [x['status'] for x in rows]==['assigned']*3+['background','outside_grid']


def test_nuclei(atlas_case,tmp_path):
    src,atlas=atlas_case; out=tmp_path/'nuc.tsv'
    r=atp.nuclei_connections(src,atlas,out,labels=[10,30]); rows=read_tsv(out)
    assert r['nucleus_connected_streamlines']==3
    assert [int(x['streamline_count']) for x in rows]==[1,2,2,0]


def test_nuclei_unknown_label(atlas_case,tmp_path):
    src,atlas=atlas_case
    with pytest.raises(ValueError): atp.nuclei_connections(src,atlas,tmp_path/'bad.tsv',labels=[999])


def test_classify_protect(atlas_case,tmp_path):
    src,atlas=atlas_case; before=src.read_bytes()
    with pytest.raises(ValueError): atp.classify_streamlines(src,atlas,src,force=True)
    assert src.read_bytes()==before


def test_qc(atlas_case):
    src,atlas=atlas_case; r=atp.qc_tractogram(src,reference=atlas)
    assert r['streamline_count']==5 and r['outside_vertices']==1 and not r['geometry_pass']


def test_render(atlas_case,tmp_path):
    src,atlas=atlas_case; out=tmp_path/'render.png'
    r=atp.render_tractogram(src,out,reference=atlas,max_streamlines=2)
    assert r['displayed_streamlines']==2 and out.read_bytes().startswith(b'\x89PNG')


def test_duplicate_population(tmp_path):
    a=tck(tmp_path/'sub-A_ses-1.tck',[]); b=tck(tmp_path/'sub-A_ses-2.tck',[])
    with pytest.raises(ValueError,match='Duplicate'): f._rows([a,b],'*.tck')


def test_thresholds():
    assert f._thresholds([.75,.5,.701],100)=='0.5,0.701,0.75'
    with pytest.raises(ValueError): f._thresholds([0],2)


@pytest.fixture
def population_case(tmp_path):
    ref=image(tmp_path/'ref.nii.gz',np.ones((32,12,12)))
    folder=tmp_path/'subjects'; folder.mkdir()
    for i in range(3):
        tck(folder/f'sub-{i}.tck',[[[2,4+i*.1,4],[25,4+i*.1,4]]]*2)
    return folder,ref


@pytest.mark.skipif(not shutil.which('tckmap'),reason='MRtrix3 tckmap required')
def test_population_and_bootstrap(population_case,tmp_path):
    folder,ref=population_case; out=tmp_path/'pop'
    r=atp.population_mean(folder,out,reference=ref,mask=ref,thresholds=[.5,1],seed=7)
    assert r['participant_count']==3
    presence=np.load(out/'normative/stratified/presence.npy')
    assert presence.shape==(3,2) and presence.all()
    assert (out/'normative/stratified/presence-1.tck').exists()
    boot=tmp_path/'boot'; atp.bootstrap_population(out,boot,fixed=4,reconstruction=2,block_size=2)
    assert len(list((boot/'reconstruction_blocks').glob('*.json')))==2
    assert (boot/'summary/reconstruction/convergence.json').is_file()


@pytest.mark.skipif(not shutil.which('tckmap'),reason='MRtrix3 tckmap required')
def test_population_both(population_case,tmp_path):
    folder,ref=population_case; out=tmp_path/'both'
    atp.population_mean(folder,out,reference=ref,mask=ref,method='both')
    for method in ('stratified','geometric'):
        assert np.load(out/f'normative/{method}/presence.npy').shape==(3,2)


@pytest.mark.skipif(any(not shutil.which(x) for x in ('scil_tractogram_compute_density_map','scil_tractogram_project_map_to_streamlines','mrmath','mrconvert','mrcalc')),reason='Scilpy and MRtrix3 commands required')
def test_consensus_centroid(population_case,tmp_path):
    folder,ref=population_case; out=tmp_path/'cons'
    r=atp.consensus_spatial(folder,out,reference=ref)
    assert r['participant_count']==3
    assert (out/'consensus/Consensus_Geomean_50.tck').is_file()
    cent=tmp_path/'cent'; atp.centroid_population(out,cent)
    assert (cent/'centroids/Consensus_Centroid_50.tck').is_file()


def test_cli_help():
    from anatractpy.final_cli import COMMANDS
    for command in COMMANDS:
        proc=subprocess.run([sys.executable,'-m','anatractpy',command,'--help'],capture_output=True,text=True,check=True)
        assert 'usage:' in proc.stdout and 'Available scientific commands:' not in proc.stdout
