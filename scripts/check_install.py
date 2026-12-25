"""Offline installation check. Neither an Internet connection nor training libraries are used."""
from __future__ import annotations
import os,sys,json,platform
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import ROOT,HOME,REGISTRY,RUNS,read,now,revision,sha,ddir,lines
from src.api import app as service,state
from src.evaluation import runner,review
from src.inference import verify_model
import src
import onnxruntime as ort
import numpy as np

def check_install(fast=False):
    if Path(src.__file__).resolve().parent.parent!=ROOT or ROOT!=Path(__file__).resolve().parents[1]:
        raise RuntimeError('imported code outside checkout')
    checks=[]
    with TemporaryDirectory(prefix='qc-selftest-') as tmp:
        out=Path(tmp)
        with patch.object(state,'DB',out/'test.db'),patch.object(runner,'RUNS',out/'runs'):
            state.setup()
            overview=service.overview()
            if len(overview['datasets'])!=len(REGISTRY):raise ValueError('registry size')
            candidates=review.candidates()
            if not candidates or len({c['case_id'] for c in candidates})!=len(candidates):
                raise ValueError('missing or duplicate candidates')
            for ds in REGISTRY:
                info=service.dataset(ds)
                splits=ddir(ds)/'splits'
                if sha(splits/'manifest.jsonl')!=info['manifest_sha256']:raise ValueError('manifest checksum mismatch')
                cases=runner.inputs(ds,'candidate')[0]
                item=cases[0]
                for variant in info['models']:
                    card=verify_model(ds,variant)
                    if fast:continue
                    meta=runner.execute(ds,case_ids=[item['case_id']],variant=variant)
                    if not meta['succeeded']==1 or not runner.recompute(meta['run_id'])['ok']:raise ValueError('runtime failed')
                    r=runner.read_record(runner.run_path(meta['run_id']),item['case_id'])
                    if not np.isfinite(r['prediction']['score']):raise ValueError('non-finite output')
                    checks.append(dict(dataset=ds,variant=variant,model=card['model_version'],case_id=r['case_id'],
                        label=r['prediction']['label'],score=r['prediction']['score'],recomputed=True))
                scope='candidate' if overview['portable'] else 'test'
                frozen=overview['baseline'][scope][ds]
                if not (RUNS/frozen/'run.json').is_file():raise ValueError('missing frozen data '+frozen)
    return dict(time=now(),git=revision(),python=platform.python_version(),platform=platform.system(),engine=ort.__version__,
                datasets=len(REGISTRY),candidates=len(candidates),portable=overview['portable'],service=service.health()['status'],
                code_from_checkout=True,checks=checks,success=True)

if __name__=='__main__':
    print(json.dumps(check_install('--fast' in sys.argv),ensure_ascii=False,indent=2))
