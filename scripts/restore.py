"""Link a clean checkout to a supplied QC data pack. Copies Python only, no model or dataset duplication."""
from pathlib import Path
import sys,os,shutil,subprocess,argparse

def attach(pack,project):
    here=project.resolve()
    pack=pack.expanduser().resolve()
    if not (pack/'golden_test_set/manifest.jsonl').is_file() or not (pack/'models/D01/model.json').is_file():
        raise SystemExit('Please specify the expanded data pack directory with golden_test_set and models')
    env=dict(os.environ,QC_HOME=str(pack),QC_DATA=str(pack/'datasets'),PYTHONUTF8='1',
             PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='2')
    executable=Path(sys.executable)
    if os.name=='nt' and (pack/'.runtime/python.exe').is_file():
        runtime=here/'.runtime'
        if not runtime.exists():shutil.copytree(pack/'.runtime',runtime)
        executable=runtime/'python.exe'
    if os.name=='nt':
        # Store the chosen path as plain text. It is not interpreted as a shell command.
        (here/'runtime').mkdir(exist_ok=True)
        if pack!=here:
            (here/'runtime'/'asset-home.txt').write_text(str(pack),encoding='utf8')
    return executable,env

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('asset_pack',type=Path)
    args=ap.parse_args()
    here=Path(__file__).resolve().parents[1]
    binary,env=attach(args.asset_pack,here)
    sys.exit(subprocess.call([str(binary),'-B','-X','utf8','scripts/check_install.py'],env=env,cwd=here))
