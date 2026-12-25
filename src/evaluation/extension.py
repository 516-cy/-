"""Full, held-out pump cohort from inventory_full. Does not change the original v1 split."""
from src.common import ddir,read,lines,sha
from src.evaluation.golden import case_from_row

def pump_extension(ds):
    if ds!='D04':raise ValueError('扩展评测仅适用于 D04')
    base=ddir(ds)
    out=base/'inventory_full'
    quality=read(out/'quality.json')
    if quality['manifest_sha256']!=sha(out/'manifest.jsonl') or quality['baseline_manifest_sha256']!=sha(base/'splits/manifest.jsonl'):
        raise ValueError('音频全量盘点与基线清单不匹配')
    source=lines(out/'manifest.jsonl')
    rows=[]
    working={r['sample_id']:r for r in lines(base/'splits/test.jsonl')}
    for r in source:
        if r['split']!='test':continue
        if r['unit']!='id_06' or r['group_id']!='id_06':raise ValueError('扩展输入包含非测试机组')
        if (r['sample_id'] in working)!=r['baseline_member']:raise ValueError('样本来源不一致')
        if r['baseline_member'] and working[r['sample_id']]['sha256']!=r['sha256']:raise ValueError('重叠部分不一致')
        r['dataset_version']=quality['version']
        item=case_from_row(r)
        item.update(baseline_member=r['baseline_member'],archive=r['archive'])
        rows.append(item)
    if not rows or sum(r['baseline_member'] for r in rows)!=len(working):raise ValueError('扩展范围不完整')
    return rows,'all-id06@'+quality['version']
