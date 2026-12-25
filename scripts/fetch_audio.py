"""Obtain a reproducible, CRC-checked slice of the public Zenodo pump archives.
Supply a full ZIP in --cache for offline extraction. The original paths are kept.
"""
from __future__ import annotations
import http.client
import argparse, concurrent.futures, hashlib, io, json, os, re, time, urllib.request, urllib.error
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
ARCHIVES = {
    '6_dB_pump.zip': (3384388, 7659077508, 'a09ba6060c10fc09cd4c8770213b0b9f'),
    '0_dB_pump.zip': (3384388, 7869431302, '488748295c3f60b25de07b58fe75b049'),
    '-6_dB_pump.zip': (3384388, 8236951723, 'd20b783a0ff9c93d58f452f98c37b112'),
    'dev_data_pump.zip': (4740355, 1077021452, '8c7090f0974336404070315a1e1445f4'),
}

class PartReader(io.RawIOBase):
    def __init__(self, name, cache):
        rec, size, _ = ARCHIVES[name]
        self.url = f'https://zenodo.org/records/{rec}/files/{name}?download=1'
        self.name, self.size, self.pos = name, size, 0
        self.cache = cache / 'parts' / name
        self.cache.mkdir(parents=True, exist_ok=True)
        self.blocks = []
        self.get(size - 1048576, size)

    def transfer(self, start, end):
        path = self.cache / f'{start}_{end}.block'
        if path.is_file() and path.stat().st_size == end-start:
            return path
        tmp = path.with_suffix('.part')
        attempt = 0
        while True:
            offset = tmp.stat().st_size if tmp.exists() else 0
            if offset == end-start:
                tmp.replace(path)
                return path
            if offset > end-start:
                raise OSError('invalid partial file')
            a, b = start + offset, min(start + offset + 4*1024**2, end)
            try:
                req = urllib.request.Request(self.url, headers={
                    'Range': f'bytes={a}-{b-1}', 'User-Agent':'QC-MVP/1.0 educational dataset processing'})
                with urllib.request.urlopen(req, timeout=75) as r:
                    if r.status != 206 or r.getheader('Content-Range') != f'bytes {a}-{b-1}/{self.size}':
                        raise OSError('unexpected byte range')
                    with tmp.open('ab') as f:
                        while block := r.read1(65536):
                            f.write(block)
                    if tmp.stat().st_size != b-start:
                        raise OSError('incomplete transfer')
                attempt = 0
            except (OSError, TimeoutError, http.client.HTTPException) as exc:
                attempt += 1
                if attempt >= 9: raise
                pause = min(120, 3 * 2**(attempt-1))
                if isinstance(exc, urllib.error.HTTPError):
                    wait = exc.headers.get('Retry-After', '60')
                    pause = max(pause, int(wait) if wait.isdigit() else 60)
                print(time.strftime('%H:%M:%S'), 'retry', self.name, a, b, exc, pause, flush=True)
                time.sleep(pause)

    def get(self, start, end):
        path = self.transfer(start, end)
        self.blocks = self.blocks[:1]
        self.blocks.append((start, path.read_bytes()))

    def seekable(self): return True
    def tell(self): return self.pos
    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, self.size)[whence] + offset
        if self.pos < 0: raise OSError('invalid offset')
        return self.pos
    def read(self, n=-1):
        a = self.pos
        b = self.size if n < 0 else min(self.size, a + n)
        if b <= a: return b''
        for start, data in reversed(self.blocks):
            if start <= a and b <= start + len(data):
                self.pos = b
                return data[a-start:b-start]
        raise OSError(f'unplanned ZIP read {a}:{b}')

def choose(name, member):
    if name == 'dev_data_pump.zip':
        return bool(re.fullmatch(r'pump/(source|target)_test/section_0[012]_\1_test_(anomaly|normal)_\d+(?:_.*)?\.wav',member))
    m = re.fullmatch(r'(?:.*/)?pump/(id_\d\d)/(normal|abnormal)/(\d+)\.wav', member)
    if not m: return False
    unit, label, i = m.groups()
    if name != '6_dB_pump.zip' and unit != 'id_06': return False
    # The split is determined entirely by machine ID. Contiguous clips never cross sets.
    cap = {'id_00': (192, 112), 'id_02': (192, 111), 'id_04': (80, 80), 'id_06': (96, 96)}
    return unit in cap and int(i) < cap[unit][label == 'abnormal']

def plan(name, cache, out, limit):
    rec, size, md5 = ARCHIVES[name]
    dest = out / ('D04_MIMII_Pump' if rec == 3384388 else 'D05_MIMII_DUE') / 'raw' / name[:-4]
    local = cache / name
    if local.is_file():
        with local.open('rb') as f:
            if hashlib.file_digest(f, 'md5').hexdigest() != md5:
                raise ValueError(f'archive checksum failed: {name}')
        data = local
    else:
        data = PartReader(name, cache)
    import zlib
    with ZipFile(data) as z:
        sel = sorted((x for x in z.infolist() if choose(name, x.filename)), key=lambda x:x.header_offset)
        if not sel: raise ValueError(f'ZIP structure not recognized: {name}')
        all_rows, chunks = [], []
        for x in sel:
            rel = PurePosixPath(x.filename)
            if '..' in rel.parts or rel.is_absolute() or ':' in x.filename or '\\' in x.filename:
                raise ValueError(x.filename)
            p = dest / rel
            all_rows.append(dict(member=x.filename, bytes=x.file_size, crc32=f'{x.CRC:08x}'))
            a, b = x.header_offset, min(size, x.header_offset + x.compress_size + 2048)
            if not chunks or a > chunks[-1][1]+4096 or b-chunks[-1][0] > limit:
                chunks.append([a,b,[]])
            chunks[-1][1] = b
            if not p.exists() or p.stat().st_size != x.file_size or zlib.crc32(p.read_bytes()) != x.CRC:
                chunks[-1][2].append((x,p))
        dest.mkdir(parents=True, exist_ok=True)
        (dest/'selection.json').write_text(json.dumps(dict(record=rec, archive=name, published_md5=md5,
            archive_verified=local.is_file(), selected=all_rows), indent=2),encoding='utf-8')
        print(name, 'selected', len(sel), 'blocks', len(chunks), 'MB', sum(b-a for a,b,_ in chunks)//1000000, flush=True)
        return [(data,name,j,len(chunks),a,b,items) for j,(a,b,items) in enumerate(chunks,1) if items]

def obtain(job):
    data,name,j,total,a,b,items=job
    t=time.monotonic()
    if isinstance(data, PartReader):
        # Keep seek cursors local to each worker, share only immutable directory bytes.
        data=PartReader(name, data.cache.parents[1])
        data.get(a,b)
    with ZipFile(data) as z:
        for x,p in items:
            raw=z.read(x.filename)
            p.parent.mkdir(parents=True,exist_ok=True)
            tmp=p.with_suffix('.part')
            tmp.write_bytes(raw)
            tmp.replace(p)
    print(time.strftime('%H:%M:%S'), name, f'{j}/{total}', len(items), f'{(b-a)/1e6/(time.monotonic()-t):.3f} MB/s', flush=True)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache',type=Path,default=ROOT/'cache'/'audio')
    ap.add_argument('--out',type=Path,default=ROOT/'datasets')
    ap.add_argument('--workers',type=int,default=2)
    ap.add_argument('--mb',type=int,default=16)
    ap.add_argument('--names',type=lambda s: s.split(','),default=list(ARCHIVES))
    a = ap.parse_args()
    plans=[plan(n,a.cache,a.out,a.mb*1024**2) for n in a.names]
    all_jobs=[job for group in plans for job in group]
    all_jobs.sort(key=lambda job: (not (a.cache/'parts'/job[1]/f'{job[4]}_{job[5]}.part').exists(),job[2]/job[3],job[1]))
    failed=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
        jobs={pool.submit(obtain,job):job for job in all_jobs}
        for f in concurrent.futures.as_completed(jobs):
            if (exc:=f.exception()):
                job=jobs[f]
                failed.append((job[1],job[2],str(exc)))
                print('failed',failed[-1],flush=True)
    if failed: raise RuntimeError(failed)
    print('all archives verified at member level',flush=True)
