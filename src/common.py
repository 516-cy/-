from __future__ import annotations
from datetime import datetime, timezone
from pathlib import Path
import csv, hashlib, json, os, subprocess, tempfile

ROOT = Path(__file__).resolve().parents[1]
HOME = Path(os.getenv('QC_HOME', str(ROOT))).resolve()
DATA = Path(os.getenv('QC_DATA', str(HOME / 'datasets'))).resolve()
MODELS = HOME / 'models'
GOLD = HOME / 'golden_test_set'
RUNS = HOME / 'experiments' / 'runs'
RUNTIME = HOME / 'runtime'
REGISTRY = json.loads((ROOT / 'configs/sources.json').read_text(encoding='utf-8'))
SEED = 20261224

def now():
    return datetime.now(timezone.utc).astimezone().isoformat(timespec='seconds')

def ddir(ds):
    return DATA / REGISTRY[ds]['folder']

def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def hash_obj(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True,
                                      separators=(',',':'),allow_nan=False).encode()).hexdigest()

def rank(name):
    return hashlib.sha256(f'{SEED}:{name}'.encode()).hexdigest()

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def lines(path):
    with Path(path).open(encoding='utf-8-sig') as f:
        return [json.loads(s) for s in f if s.strip()]

def save_text(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    handle, name = tempfile.mkstemp(dir=path.parent, suffix='.tmp')
    try:
        with os.fdopen(handle, 'w', encoding='utf-8', newline='\n') as f:
            f.write(content)
        os.replace(name,path)
    finally:
        Path(name).unlink(missing_ok=True)

def dump(path, obj):
    save_text(path,json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+'\n')

def write_lines(path, rows):
    save_text(path,''.join(json.dumps(r,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n' for r in rows))

def write_csv(path, rows, columns=None):
    import io
    buffer = io.StringIO(newline='')
    w=csv.DictWriter(buffer,fieldnames=columns or list(rows[0]),extrasaction='ignore')
    w.writeheader()
    w.writerows(rows)
    save_text(path,'\ufeff'+buffer.getvalue())

def revision():
    if not (ROOT/'.git').exists() and (ROOT/'RELEASE').is_file():
        return (ROOT/'RELEASE').read_text(encoding='utf-8').strip()
    try:
        return subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT,
            stderr=subprocess.DEVNULL,text=True,timeout=4).strip()
    except (OSError, subprocess.SubprocessError):
        p = ROOT / 'RELEASE'
        return p.read_text(encoding='utf-8').strip() if p.exists() else 'source-copy'

def safe_child(root, relative):
    root=Path(root).resolve()
    p=(root/relative).resolve()
    if p==root or not p.is_relative_to(root):
        raise ValueError('路径超出项目数据目录')
    return p

def real_path(rel):
    return safe_child(HOME,rel)

def samples(ds, split=None):
    rows=lines(ddir(ds)/'splits'/'manifest.jsonl')
    return [r for r in rows if split is None or r['split']==split]

def raw_path(row):
    return safe_child(ddir(row['dataset_id'])/'raw',row['source_path'])
