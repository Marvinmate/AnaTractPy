import csv
import json
import subprocess
import sys

import numpy as np
import pytest
import anatractpy as atp
from anatractpy.population.science import save_tck


def line(y=0, reverse=False, x=0):
    p = np.array([[x,y,0],[x+12,y,0]],dtype=np.float32)
    return p[::-1].copy() if reverse else p


@pytest.fixture
def inputs(tmp_path):
    a,b = tmp_path/'a.tck',tmp_path/'b.tck'
    save_tck(a,[line(0),line(4),line(10),line(0,True)])
    save_tck(b,[line(0),line(10)])
    return a,b


def test_match_directions_and_cutoff(inputs):
    result = atp.match(*inputs,mdf=4,endpoint=6,batch_size=1)
    np.testing.assert_array_equal(result.indices,[0,-1,1,0])
    np.testing.assert_array_equal(result.flipped,[False,False,False,True])
    np.testing.assert_allclose(result.distances[[0,2,3]],0)
    assert np.isinf(result.distances[1])
    assert result.summary()['coverage'] == .75


def test_endpoint_cap(tmp_path):
    a,b = tmp_path/'a.tck',tmp_path/'b.tck'
    save_tck(a,[line(0,x=2)]); save_tck(b,[line(0)])
    assert atp.match(a,b,mdf=3,endpoint=2).indices[0] == 0
    assert atp.match(a,b,mdf=3,endpoint=1.99).indices[0] == -1


def test_many_to_one(inputs):
    r = atp.compare(*inputs)
    assert r['a_to_b']['coverage'] == .75
    assert r['b_to_a']['coverage'] == 1
    assert r['harmonic_coverage'] == pytest.approx(6/7)


def test_empty(tmp_path,inputs):
    empty = tmp_path/'empty.tck'; save_tck(empty,[])
    assert atp.match(empty,inputs[0]).summary()['coverage'] is None
    assert atp.match(inputs[0],empty).summary()['coverage'] == 0
    assert atp.compare(empty,inputs[0])['harmonic_coverage'] is None


def test_table_and_protection(inputs,tmp_path):
    result = atp.match(*inputs)
    out = tmp_path/'matches.tsv'; result.save(out)
    with out.open() as f: rows = list(csv.DictReader(f,delimiter='\t'))
    assert rows[1]['reference_index'] == rows[1]['mdf_mm'] == ''
    assert rows[3]['flipped'] == '1'
    with pytest.raises(FileExistsError): result.save(out)
    with pytest.raises(ValueError): result.save(inputs[1],force=True)


@pytest.mark.parametrize('kwargs',[{'mdf':0},{'endpoint':-1},{'batch_size':0},{'mdf':float('nan')}])
def test_invalid(inputs,kwargs):
    with pytest.raises(ValueError): atp.match(*inputs,**kwargs)


def test_cluster(tmp_path):
    a=tmp_path/'a.tck'; save_tck(a,[line(0),line(.2,True),line(20),line(20.2)])
    out=tmp_path/'clusters'
    result=atp.cluster(a,out,distance=2,points=24)
    assert result['cluster_count']==2
    assert result['cluster_sizes']==[2,2]
    with (out/'assignments.tsv').open() as f: rows=list(csv.DictReader(f,delimiter='\t'))
    assert [int(x['cluster_id']) for x in rows]==[0,0,1,1]
    curves=list(atp.load(out/'centroids.tck').streamlines)
    assert len(curves)==2
    np.testing.assert_allclose(curves[0][:,1],.1,atol=1e-5)
    with pytest.raises(FileExistsError): atp.cluster(a,out)


def test_cluster_empty(tmp_path):
    a=tmp_path/'empty.tck'; save_tck(a,[])
    r=atp.cluster(a,tmp_path/'clusters')
    assert r['cluster_count']==0
    assert atp.load(tmp_path/'clusters'/'centroids.tck').count==0


def test_cli(inputs,tmp_path):
    out=tmp_path/'matches.tsv'
    run=subprocess.run([sys.executable,'-m','anatractpy','match',*map(str,inputs),'--output',str(out)],capture_output=True,text=True,check=True)
    assert json.loads(run.stdout)['matched_count']==3
    assert out.is_file()
