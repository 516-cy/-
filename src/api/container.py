
"""Entry point for the local-only Compose service. Publish a loopback port on the host."""
from pathlib import Path
import uvicorn
from src.common import HOME, RUNTIME, save_text
from src.api.launch import local_lock

def main():
    with local_lock() as obtained:
        if not obtained:raise SystemExit('已有实例在运行，请先关闭它再切换启动方式')
        if not (HOME/'golden_test_set/manifest.jsonl').is_file():raise SystemExit('缺少候选集，请先挂载完整工程资产')
        save_text(RUNTIME/'server-url.txt','docker compose ps\n')
        uvicorn.run('src.api.app:app',host='0.0.0.0',port=8765,workers=1,
                    proxy_headers=False,access_log=False,log_level='info')
if __name__=='__main__':main()
