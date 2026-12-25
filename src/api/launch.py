"""Windows entry point with a loopback-only server and optional browser startup."""
from __future__ import annotations
import argparse,os,socket,threading,time,webbrowser,json,urllib.request,sys
import uvicorn
from src.common import RUNTIME,HOME
from contextlib import contextmanager

@contextmanager
def local_lock():
    """Single active local server per asset root. OS closes the lock on exit."""
    RUNTIME.mkdir(parents=True,exist_ok=True)
    lock=RUNTIME/'server.lock'
    with lock.open('a+b') as f:
        if not f.tell():f.write(b'0');f.flush()
        f.seek(0)
        try:
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError:
            yield False
            return
        yield True


def run_server():
    ap=argparse.ArgumentParser(description='工业产品质检 · 本地工作台')
    ap.add_argument('--port',type=int,default=int(os.getenv('QC_PORT','8765')))
    ap.add_argument('--open',action='store_true')
    a=ap.parse_args()
    port=a.port
    host='127.0.0.1'
    if a.open:
        for _ in range(12):
            url=f'http://{host}:{port}/'
            with socket.socket() as s:
                try:
                    s.bind((host,port))
                    break
                except OSError:port+=1
        else:raise SystemExit('没有可用端口，请指定其他本地端口。')
    url=f'http://{host}:{port}/'
    def browse():
        fetch=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        for _ in range(100):
            try:
                with fetch.open(url+'api/health',timeout=.5) as r:ok=json.load(r)['service']=='industrial-qc-mvp'
                if ok:
                    webbrowser.open(url+('station/' if os.getenv('QC_STATION') else ''))
                    return
            except Exception:time.sleep(.15)
    (RUNTIME/'server-url.txt').write_text(url,encoding='ascii')
    if a.open:threading.Thread(target=browse,daemon=True).start()
    print('\n  工业产品质检工作台   '+url+'\n  关闭本窗口即可停止服务。\n',flush=True)
    uvicorn.run('src.api.app:app',host=host,port=port,proxy_headers=False,access_log=False,log_level='info')

def main():
    with local_lock() as obtained:
        if obtained:return run_server()
        existing=RUNTIME/'server-url.txt'
        if existing.is_file():
            try:
                import re
                url=existing.read_text(encoding='ascii').strip()
                if not re.fullmatch(r'http://127[.]0[.]0[.]1:\d{1,5}/',url):raise ValueError('not an existing local server')
                fetch=urllib.request.build_opener(urllib.request.ProxyHandler({}))
                with fetch.open(url+'api/health',timeout=2) as r:
                    if json.load(r)['service']!='industrial-qc-mvp':raise ValueError('wrong service')
                if '--open' in sys.argv:webbrowser.open(url+('station/' if os.getenv('QC_STATION') else ''))
                print('该数据目录的服务已经启动。',url)
                return
            except Exception:pass
        raise SystemExit('本地服务正在使用此数据目录。请等待启动完成后重试。')

if __name__=='__main__':main()
