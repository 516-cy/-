
import pytest
from scripts.verify_release import train_source,prove_train
from src.common import hash_obj

def test_train_vs_holdout():
    s=dict(dataset_id='D01',dataset_version='v',split='train',sha256='a',group_id='b',sample_id='c')
    m=dict(dataset_id='D01',dataset_version='v',train_count=1,train_signature=hash_obj(['c']))
    held=dict(sample_id='d',group_id='e',sha256='f')
    assert prove_train(['c'],m,{'c':s},[held],'train')==hash_obj([('c','a','b')])
    for key in ('sample_id','group_id','sha256'):
        with pytest.raises(ValueError,match='held-out'):
            prove_train(['c'],m,{'c':s},[held|{key:s[key]}],'train')
    for ids in (['z'],['c','c'],[]):
        with pytest.raises(ValueError):prove_train(ids,m,{'c':s},[held],'train')
    for change in (dict(dataset_version='old'),dict(dataset_id='D02'),dict(split='test')):
        with pytest.raises(ValueError):prove_train(['c'],m,{'c':s|change},[held],'train')
    assert train_source('D04','baseline')=='splits'
    assert train_source('D04','pilot')=='inventory_full/development'
    assert train_source('D02','pilot')==train_source('D03','pilot')=='isolated'
