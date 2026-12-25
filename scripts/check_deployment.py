"""Static Compose inspection and isolated Windows exercise of the container service entry.

No Docker engine is started. Use a development Python with PyYAML and a clean QC directory.
"""
from __future__ import annotations
import argparse,hashlib,json,os,re,shutil,subprocess,sys,tempfile,time,urllib.request,socket
from pathlib import Path
import yaml
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.common import ROOT,now,revision,sha,dump

MOUNTS=['datasets','models','golden_test_set','experiments','runtime','badcases']
COPIES=['requirements.txt','configs','src','web']
def require(condition,detail):
    if not condition:raise ValueError(detail)

def check_config():
    service=yaml.safe_load((ROOT/'compose.yaml').read_text('utf-8'))['services']['workbench']
    require(service['build']=={'context':'.','args':{'QC_RELEASE':'${QC_RELEASE:-source-copy}'}},'build context')
    require(service['ports']==['127.0.0.1:${QC_PORT:-8765}:8765'],'loopback port')
    require(service['init'] and service['volumes']==[
        './'+k+':/app/'+k+(':ro' if k in ('datasets','models') else '') for k in MOUNTS],'mounts')
    hc=service['healthcheck']['test']
    require(hc[:3]==['CMD','python','-c'] and 'http://127.0.0.1:8765/api/health' in hc[3],'health check')
    compile(hc[3],'<healthcheck>','exec')
    docker=(ROOT/'Dockerfile').read_text('utf-8').strip().splitlines()
    require(docker[0]=='FROM python:3.13-slim' and 'WORKDIR /app' in docker and 'EXPOSE 8765' in docker,'container base')
    require(json.loads(docker[-1].removeprefix('CMD '))==['python','-m','src.api.container'],'entry point')
    require([l for l in docker if l.startswith(('COPY','ADD'))]==['COPY requirements.txt ./','COPY configs ./configs','COPY src ./src','COPY web ./web'],'copy list')
    rules=(ROOT/'.dockerignore').read_text('utf-8').strip().splitlines()
    require(rules[0]=='**' and set(r[1:] for r in rules if r.startswith('!'))==
            {'requirements.txt','configs/','configs/**','src/','src/**','web/','web/**'},'build whitelist')
    refs=re.findall(r'<(?:script|link)\b[^>]*?(?:src|href)="([^"]+)"',(ROOT/'web/index.html').read_text('utf8'))
    require(refs and all(u.startswith('/assets/') and (ROOT/'web'/u[8:]).is_file() for u in refs),'front-end sources')
    return dict(published=service['ports'][0],mounts=service['volumes'],copies=COPIES,healthcheck=hc,local_assets=refs,
       sha256={f:sha(ROOT/f) for f in ['Dockerfile','compose.yaml','.dockerignore','requirements.txt','src/api/container.py']})

# Inspect actual arguments, then substitute a loopback port for the isolated host test.
ENTRY=r"""
from pathlib import Path
import sys,json,importlib.metadata,uvicorn
from src.api.container import main
from src.common import ROOT,HOME,DATA
base=Path.cwd().resolve()
if not ROOT==HOME==base or DATA!=base/'datasets':raise ValueError('isolated application root')
req=dict(line.strip().split('==') for line in Path('requirements.txt').read_text().splitlines() if '==' in line)
installed={p:importlib.metadata.version(p) for p in req}
if installed!=req:raise ValueError((installed,req))
serve=uvicorn.run
def local_run(entry,**kw):
    if entry!='src.api.app:app' or kw['host']!='0.0.0.0' or kw['port']!=8765 or kw['workers']!=1 or kw['proxy_headers']:
        raise ValueError('unexpected container entry')
    Path('entry.json').write_text(json.dumps(dict(app=entry,original=kw,python=sys.version.split()[0],installed=installed)),encoding='utf8')
    kw.update(host='127.0.0.1',port=int(sys.argv[1]))
    serve(entry,**kw)
uvicorn.run=local_run
main()
"""
def run(qc:Path,out:Path):
    report=dict(started=now(),commit=revision(),compose=check_config(),container_ran=False,
        method='Static Compose and Dockerfile checks plus an isolated Windows launch. Only Uvicorn bind address and port are substituted. Candidate assets only.')
    require((qc/'PORTABLE').is_file() and (qc/'.runtime/python.exe').is_file(),'supply the extracted Windows QC directory')
    require(not (qc/'golden_test_set/review/events.jsonl').exists(),'use a clean package with no review history')
    report['assets_commit']=(qc/'RELEASE').read_text('utf8').strip()
    with tempfile.TemporaryDirectory(prefix='qc-build-') as td:
        root=Path(td)
        for k in [*COPIES,*MOUNTS,'.runtime']:
            if k in ('runtime','badcases'):
                (root/k).mkdir()
                continue
            src=(ROOT if k in COPIES else qc)/k
            require(not src.is_symlink(),k)
            if src.is_dir():shutil.copytree(src,root/k,ignore=shutil.ignore_patterns('__pycache__','*.pyc','*.tmp'))
            else:shutil.copyfile(src,root/k)
        (root/'RELEASE').write_text(report['commit']+'\n',encoding='ascii')
        shutil.copyfile(qc/'PORTABLE',root/'PORTABLE')
        env={k:v for k,v in os.environ.items() if not k.startswith(('QC_','PYTHON','VIRTUAL_ENV','GIT_'))}
        env.update(QC_THREADS='3',OMP_NUM_THREADS='3',OPENBLAS_NUM_THREADS='2')
        with socket.socket() as s:
            s.bind(('127.0.0.1',0))
            port=s.getsockname()[1]
        base=f'http://127.0.0.1:{port}'
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        def get(uri,body=None,raw=False):
            req=urllib.request.Request(base+uri,data=json.dumps(body).encode() if body is not None else None,
                                      headers={'Content-Type':'application/json'} if body is not None else {})
            with opener.open(req,timeout=20) as r:return r.read() if raw else json.load(r)
        p=subprocess.Popen([str(root/'.runtime/python.exe'),'-I','-B','-X','utf8','-c',ENTRY,str(port)],
                 env=env,cwd=root,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        try:
            for j in range(120):
                if p.poll() is not None:raise RuntimeError('staged service exited')
                try:
                    health=get('/api/health')
                    break
                except OSError:time.sleep(.15)
            else:raise TimeoutError('service did not start')
            require(health['git']==report['commit'] and health['status']=='ok','release identity')
            report['health']=health
            report['entry']=json.loads((root/'entry.json').read_text('utf8'))
            require((root/'runtime/tasks.sqlite3').is_file(),'database not initialized')
            require(get('/',raw=True)==(ROOT/'web/index.html').read_bytes(),'web index')
            for asset in report['compose']['local_assets']:
                require(get(asset,raw=True)==(ROOT/'web'/asset[8:]).read_bytes(),asset)
            schema=get('/openapi.json')
            report['paths']=len(schema['paths'])
            report['operations']=sum(1 for x in schema['paths'].values() for k in x if k in ('get','post','patch','delete','put'))
            data=get('/api/datasets')
            report['datasets']={d['dataset_id']:sorted(d['models']) for d in data}
            require(len(data)==5 and all(len(d['models'])==3 for d in data),'model mapping')
            require(get('/api/overview')['review']['total']==570,'manifest')
            sample=get('/api/cases?dataset_id=D03')['items'][0]
            m=next(d['models']['baseline'] for d in data if d['dataset_id']=='D03')
            key=get('/api/tasks',dict(dataset_id='D03',model_version=m['model_version'],case_ids=[sample['case_id']]))['task_id']
            for i in range(300):
                row=get('/api/tasks/'+key)
                if row['status'] in ('failed','completed'):break
                time.sleep(.1)
            require(row['status']=='completed' and row['done']==1,'real inference')
            run=get('/api/runs/'+key)
            export=get('/api/runs/'+key+'/files/report.html',raw=True)
            require(get('/api/runs/'+key+'/recompute',{})['ok'],'metric replay')
            report['test']=dict(case=sample['case_id'],model=m['model_version'],task=key,metrics=run['meta']['metrics'],
                exported_bytes=len(export),export_sha256=hashlib.sha256(export).hexdigest(),recomputed=True)
            dump(out/'openapi.json',schema)
            (out/'example.html').write_bytes(export)
        finally:
            if p.poll() is None:p.terminate()
            p.wait(timeout=15)
    report.update(finished=now(),passed=True)
    dump(out/'compose_check.json',report)
    print('PASS',report['paths'],'paths',report['operations'],'operations',report['test']['task'],flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('qc',type=Path)
    ap.add_argument('--out',type=Path,default=ROOT/'reports/generated/deployment')
    args=ap.parse_args()
    run(args.qc.resolve(),args.out.resolve())
