"""Release inventory guards. No data assets needed."""
import pytest
from scripts.replay_delivery import rows
from src.common import ROOT,read

def example():
    assets=read(ROOT/'experiments/release.json')['experiments']
    items=[]
    for label,entry in assets.items():
        v,d,s=label.split('/')
        items.append((v,s,d,entry['id']))
    return assets,items

def test_frozen_coverage():
    assets,items=example()
    assert len(list(rows(assets,items)))==33
    with pytest.raises(ValueError):list(rows(assets,items[:-1]))

def test_rejects_extra_registry_entry_even_with_existing_key():
    assets,items=example()
    with pytest.raises(ValueError,match='33 unique'):list(rows(assets,iter(items+[items[0]])))

def test_rejects_mislabeled_and_swapped_runs():
    assets,items=example()
    a,b=items[:2]
    group=[(*a[:3],b[-1]),(*b[:3],a[-1]),*items[2:]]
    with pytest.raises(ValueError,match='identifier'):list(rows(assets,group))
    assets[next(iter(assets))]['n']+=1
    with pytest.raises(ValueError,match='count'):list(rows(assets,items))
