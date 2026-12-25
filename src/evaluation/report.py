"""Human-readable, offline HTML report generated from a single run."""
from collections import Counter
from html import escape
from pathlib import Path
import json
from src.common import REGISTRY,save_text,write_csv

KEYS={'D01':['map50','precision','recall','f1'],'D02':['image_auroc','pixel_auroc','aupro'],
      'D03':['accuracy','precision','recall','f1'],'D04':['auroc','auprc','f1','recall'],
      'D05':['auroc','auprc','f1','recall']}
TITLES={'map50':'mAP@0.5','precision':'Precision','recall':'Recall','f1':'F1','accuracy':'Accuracy',
        'image_auroc':'Image AUROC','pixel_auroc':'Pixel AUROC','aupro':'AUPRO','auroc':'AUROC','auprc':'AUPRC',
        'tp':'TP','fp':'FP','fn':'FN','tn':'TN','ap50':'AP@0.5','n_gt':'标注框数','n':'样本量'}
NOTES={
'D01':'类别内按置信度降序一对一匹配，IoU ≥ 0.50。P/R/F1 汇总工作阈值下全部框。AP 用 NMS 后 ≥0.001 候选的全点精度包络，按有正例的类取平均。正常参考板计入误报。',
'D02':'按品类宏平均。224×224 网格按原始二值掩膜面积映射。Pixel AUROC 与 AUPRO 使用固定 65,536 档距离直方图，8 连通区域等权，FPR 截至 0.30 后归一。图像判对但区域 IoU 低于 0.10 列为定位复核。',
'D03':'以 NG 为正类，按图像计数。OK 误报为 NG 计 FP，NG 漏放计 FN。原始数据没有定位和严重度真值。',
'D04':'异常为正类，AUPRC 使用阶梯平均精度，AUROC 对同分取半。阈值与标准化来自开发机组，id_06 独立测试。多个信噪比可能对应同一底层录音。',
'D05':'冻结 D04 模型和阈值，直接测试 MIMII DUE 的已标注开发测试集，按域及 section 展示。AUPRC 使用平均精度。该对照不分离录音设备等其他变化。'}
SCOPE={'extended':'全部留出机组 id_06 · 含原测试样本','candidate':'候选黄金集 · 待人工核验','test':'独立测试集','formal':'正式黄金集','upload':'用户上传 · 无真值','selection':'指定样本'}

def fmt(v):
    if v is None:return '—'
    return f'{v:.4f}' if isinstance(v,float) else escape(str(v))

def table(headers,data):
    return '<table><thead><tr>'+''.join(f'<th>{escape(str(h))}</th>' for h in headers)+'</tr></thead><tbody>'+''.join(
        '<tr>'+''.join('<td>'+fmt(v)+'</td>' for v in row)+'</tr>' for row in data)+'</tbody></table>'

def make_report(dest,meta,rows,bad):
    ds=meta['dataset_id'];m=meta['metrics']
    keys=KEYS[ds] if m.get('n') else []
    parts=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
    <link rel="icon" href="data:,"><title>工业产品质检 · 实验报告</title><style>body{font:15px/1.65 "Microsoft YaHei",sans-serif;color:#193149;max-width:1050px;margin:30px auto;padding:0 4%}
    header{border-bottom:3px solid #1861df;padding-bottom:16px}small{color:#3360b5;font-weight:bold;letter-spacing:1px}
    h1{margin:8px 0;font-size:29px}h2{font-size:18px;margin-top:26px}p{color:#51667b}table{width:100%;border-collapse:collapse;font-size:14px;word-break:break-word}
    td,th{text-align:left;padding:9px 10px;border-bottom:1px solid #d9e2eb;font-variant-numeric:tabular-nums}th{background:#edf3fb}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f4f7fb;padding:15px}
    .cards{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}b{font-size:25px;display:block}.card{border-left:3px solid #2764d5;padding:8px 12px;background:#f4f8ff}
    @media print{tr,.cards{break-inside:avoid}body{font-size:12px;margin:0}td,th{font-size:10px}}@media(max-width:600px){.cards{grid-template-columns:1fr 1fr}}</style>''']
    parts+=[f"<header><small>QC LAB　/　{ds}　·　{escape(meta['run_id'])}</small><h1>{REGISTRY[ds]['name']} 评测报告</h1>",
        f"{SCOPE[meta['scope']]}　·　{escape(meta['model_name'])}　·　{escape(meta['model_version'])}</header>",
        f"<p>共 {meta['requested']} 项　成功 {meta['succeeded']}　失败 {meta['failed']}　错误样本 {len(bad)}　可评测 {m.get('n',0)}</p>"]
    if meta['failed']:parts.append('<p>本次有输入未成功推理。指标只覆盖成功且有真值的记录，失败详见 failures.jsonl。</p>')
    if keys:
        parts.append('<div class="cards">'+''.join(f'<div class="card">{TITLES[k]}<b>{fmt(m.get(k))}</b></div>' for k in keys)+'</div>')
        parts.append(f'<p>{NOTES[ds]}分母为空或没有两类样本时，相应指标显示为横线。</p>')
        parts.append(table(['统计项','TP','FP','FN','TN'],[['工作点',*[m.get(k) for k in ['tp','fp','fn','tn']]]]))
        for field,label,cols in [('per_class','分类别',['n_gt','ap50','precision','recall','f1']),
                ('by_category','分品类',['n','image_auroc','pixel_auroc','aupro']),
                ('by_condition','分环境',['n','auroc','auprc','recall','f1','fp','fn']),
                ('by_unit_condition','分设备及工况',['n','auroc','auprc','recall','f1','fp','fn'])]:
            if field in m:
                parts.append('<h2>'+label+'</h2>'+table(['组别']+[TITLES[k] for k in cols],
                     [[name]+[d.get(k) for k in cols] for name,d in m[field].items()]))
    else:parts.append('<p>本次没有可评测的真值，未计算模型指标。</p>')
    parts.append('<h2>实验追溯</h2>'+table(['字段','记录'],[
        ['数据版本',meta['dataset_version']],['测试集版本',meta['test_version']],['模型哈希',meta['model_hash']],
        ['开始',meta['started_at']],['结束',meta['ended_at']],['Git',meta['git']],
        ['输入清单 SHA-256',meta['input_hash']],['预测 SHA-256',meta['prediction_hash']]]))
    parts.append('<pre>'+escape(json.dumps(meta['parameters'],ensure_ascii=False,indent=2))+'</pre>')
    if bad:
        counts=Counter(k for r in bad for k in r['problem_type'])
        parts.append('<h2>错误分布</h2>'+table(['问题类型','涉及样本数'],counts.items())+'<p>同一图可能同时出现多种错误，类型计数不可直接相加。根因假设待复核。</p>')
        parts.append(table(['样本编号','问题','事实摘录'],[[r['case_id'],' / '.join(r['problem_type']),r['facts'][0]] for r in bad[:30]]))
        if len(bad)>30:parts.append('<p>仅列前 30 项。全部独立记录见本实验的 badcases.jsonl。</p>')
    parts.append('<p>原始输出见 predictions.jsonl，校验及精确指标见 metrics.json。可在工作台按实验编号反查。</p></html>')
    save_text(dest/'report.html',''.join(parts))
    write_csv(dest/'predictions.csv',[dict(case_id=r['case_id'],dataset_id=ds,input_path=r['input_path'],
        ground_truth=(r.get('ground_truth') or {}).get('label',''),prediction=r['prediction']['label'],
        score=r['prediction']['score'],threshold=r['prediction']['threshold'],elapsed_ms=r['prediction']['elapsed_ms'],
        problems=' / '.join(r['assessment']['problems'])) for r in rows],
        ['case_id','dataset_id','input_path','ground_truth','prediction','score','threshold','elapsed_ms','problems'])
