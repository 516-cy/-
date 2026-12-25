
"""Assemble a local, verifiable casebook from immutable experimental outputs.

No model is called. Original files are copied byte for byte. Plots show recorded coordinates
and waveform envelopes. Mask, heat and spectrum renderings use the same backend as the UI.
"""
from __future__ import annotations
from collections import Counter,defaultdict
from pathlib import Path
from html import escape as esc
import sys,json,shutil,os,math
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.common import HOME,ROOT,GOLD,REGISTRY,read,lines,save_text,write_csv,dump,real_path,sha,now,safe_child
from src.evaluation.runner import registered,run_path,read_record
from src.evaluation.review import check_integrity
from src.evaluation.report import TITLES,KEYS
from src.api.media import view_layer,signal
from src.audio.wav import preview

OUT=HOME/'badcases'
LABELS={'normal':'正常','abnormal':'异常','anomaly':'异常','defect':'有缺陷',
        'baseline':'主基线','control':'对照','pilot':'补充实验','test':'独立测试','candidate':'候选集','extended':'全机组'}
CASES=[
 ('01','D01','baseline','D01_TEST_12000001_test','同一张 PCB 上的误检和漏检',
  '逐框检查 9 个真值框。阈值以上有 7 个框未正确匹配，另有 1 个真值框漏掉。将漏检框与未匹配预测分开计数，避免只凭整板判为缺陷就算通过。'),
 ('02','D01','baseline','D01_TEST_12000001_temp','TC09 的正常参考板为何报警',
  '标签来自 DeepPCB 无缺陷参考模板。核对下方同输入的其他版本。两轮改动都减少了整体误报板数，这张参考板在三版中都未通过。是否存在易混淆设计纹理需要人工对照整板。'),
 ('03','D01','baseline','D01_TEST_12000017_test','类别冲突也可能伴随正确命中',
  '高重叠异类预测按类别混淆追踪。同一目标可能同时有另一条正确匹配。对照 IoU 表，避免将所有混淆行再次计为独立的漏检。'),
 ('04','D02','baseline','D02_TEST_bottle_test_contamination_018','瓶口污染检出，热区却过宽',
  '图像级判断正确，真值区域被覆盖。8,736 个阳性像素中只有 354 个落入真值，额外覆盖 8,382 个像素。区域 IoU 低并非完全没有找到缺陷。先检查像素阈值、平滑和采样尺度。'),
 ('05','D03','control','D03_TEST_test_NG_cast_def_0_1477','冻结特征时漏放 NG 铸件',
  '原文件夹标为 NG，分类头把图像判为 OK。该例来自独立登记的冻结骨干对照，微调基线在同一批测试上没有错误。目录标签未提供缺陷位置和严重程度。'),
 ('06','D03','control','D03_TEST_test_OK_cast_ok_0_7839','冻结特征时误拦 OK 铸件',
  '对照实验的 NG 分数超过工作阈值。对照同图的微调版本，检查原图边缘和成像条件。目录标签只允许验证是否分错类别。'),
 ('07','D04','baseline','D04_TEST_6dB_id_06_normal_00000000','TC14 的正常水泵误报',
  '该机组在主基线中所有录音均判为异常，召回率 1 不能证明模型可以区分正常与异常。复判时先核对阈值、训练端的频带统计和机组差异。'),
 ('08','D04','control','D04_TEST_6dB_id_06_abnormal_00000000','降低误报后出现新的漏报',
  'TC15 所用的异常样本在主基线中判为异常，在频带归一化对照中落到阈值下方。这条样本说明单看正常样本的改进会掩盖漏报。'),
 ('09','D04','control','D04_TEST_-6dB_id_06_abnormal_00000091','同编号混音的报警结果翻转',
  '在 +6 dB 正确、−6 dB 漏报的异常组中，本例两档分数下降幅度最大。它代表极端现象，不能当作平均性能。下方三档原音频、谱图和分数可逐项复核。'),
 ('10','D05','baseline','D05_TEST_section_02_target_normal_0021','迁移到目标域后正常音频仍被误报',
  '考察 section_02。该分组主基线的 AUROC 从源域约 0.557 降到目标域约 0.497，全体样本没有同向变化。不能把域标签直接解释为故障原因。'),
 ('11','D05','control','D05_TEST_section_02_target_abnormal_0044','目标域异常在对照中被漏掉',
  '同一目标域内也会发生异常漏检，需分别追踪两个方向的代价。对照沿用 D04 的训练权重与阈值，未用 D05 标签校准。'),
 ('12','D03','pilot','D03_TEST_test_NG_cast_def_0_150','排除近邻后，出现一件 NG 漏放',
  '重新训练前额外排除 1,791 张开发图，保留原 715 张测试图。此件的 NG 分数低于 0.5。它未被抽入 120 张铸件候选，解释了为何候选集仍全对。不能把一次变化完全归因于某一张相似图。')
]
COLORS={'tp':'#31e2b8','confusion':'#cf8bff','background':'#ffad3e','duplicate':'#ffad3e','misaligned':'#ffad3e'}
STATE={'tp':'正确匹配','confusion':'类别混淆','background':'背景误检','duplicate':'重复框','misaligned':'位置偏离'}
def h(v):
    return esc(str(v),quote=True)
def number(v,n=4):
    return '—' if v is None else f'{v:.{n}f}'
def table(headers,rows):
    return '<div class="table"><table><thead><tr>'+''.join(f'<th>{h(i)}</th>' for i in headers)+'</tr></thead><tbody>'+''.join(
        '<tr>'+''.join(f'<td>{h(i)}</td>' for i in row)+'</tr>' for row in rows)+'</tbody></table></div>'
def link(file,title):
    return f'<a href="{h(file)}">{h(title)}</a>'
def wrap(title,body,level=0):
    return ('<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
        f'<title>{h(title)} · 质检实验室</title><link href="{"../"*level}book.css" rel="stylesheet"></head><body>'
        f'<div class="bar"><a href="{"../"*level}index.html"><i></i>质检实验室<span> / 工单 02</span></a><b>错误样本档案</b></div>'
        f'<main>{body}</main><footer>工业产品智能质检系统　/　实验记录来自本机推理　/　人工结论请在工作台登记</footer></body></html>')
def graphic(src,caption):
    return f'<figure><a href="{h(src)}"><img src="{h(src)}" alt="{h(caption)}"></a><figcaption>{h(caption)}</figcaption></figure>'
def save_asset(path,dest,expected):
    src=real_path(path)
    if sha(src)!=expected:raise ValueError('input digest mismatch')
    shutil.copyfile(src,dest)
    if sha(dest)!=expected:raise ValueError('evidence copy changed')
def label(y):
    return LABELS.get(y,y)
def chart(src,parts,name):
    return (f'<figure><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 640" role="img" aria-label="{h(name)}">'
            f'<image href="{h(src)}" width="640" height="640"/>'+''.join(parts)+f'</svg><figcaption>{h(name)}</figcaption></figure>')
def rect(b,color,tag):
    x,y,u,v=b['bbox']
    xx=min(x,582);yy=max(y-16,0)
    return (f'<rect x="{x}" y="{y}" width="{u-x:.3f}" height="{v-y:.3f}" fill="none" stroke="{color}" stroke-width="2.8"/>'
            f'<rect x="{xx}" y="{yy}" width="{len(tag)*8.4+6}" height="16" rx="2" fill="#101e31"/>'
            f'<text x="{xx+3}" y="{yy+12.4}" font-size="13" font-family="monospace" font-weight="bold" fill="{color}">{h(tag)}</text>')
def boards(rec,src,out):
    d=rec['assessment'];gt=rec['ground_truth']['boxes'];pred=rec['prediction']['boxes']
    left=[];right=[];gtrows=[];prows=[]
    for i,g in enumerate(gt):
        missed=i in d['unmatched_gt']
        left.append(rect(g,'#ff546b' if missed else '#40c1ff','G'+str(i+1)))
        gtrows.append((i+1,g['class'],','.join(map(str,g['bbox'])),'漏检' if missed else '命中'))
    notes=[]
    for j,m in enumerate(d['matches'],1):
        b=pred[m['pred_index']]
        right.append(rect(b,COLORS[m['status']],f"P{j} {b['confidence']:.2f}"))
        idx=m['matched_gt'] if m['matched_gt'] is not None else m.get('nearest_gt')
        prows.append((j,b['class'],number(b['confidence']),','.join(str(round(t,1)) for t in b['bbox']),
                      '—' if idx is None else f'G{idx+1}',number(m['iou']),STATE[m['status']]))
    images='<div class="two">'+chart(src,left,'真值框　蓝色为命中，红色为漏检')+chart(src,right,'工作阈值以上的预测　绿为命中，橙为误检，紫为混淆')+'</div>'
    if gtrows:notes.append('<h3>真值框</h3>'+table(['G','类别','坐标 x₁, y₁, x₂, y₂','结果'],gtrows))
    else:notes.append('<p>本样本来自无缺陷模板，真值为空框。</p>')
    notes.append('<h3>同类 IoU ≥ 0.50 的一对一匹配</h3>'+table(['P','类别','置信度','坐标 x₁, y₁, x₂, y₂','对应或最近','IoU','状态'],prows))
    if prows:write_csv(out/'matches.csv',[dict(zip(['pred','label','score','box','gt','iou','status'],r)) for r in prows])
    return images+''.join(notes)
def surface(rec,src,run,out):
    root=run_path(run)
    gt=rec['ground_truth']
    save_asset(gt['mask_path'],out/'mask.png',gt['mask_sha256'])
    for layer in ['heat','errors','overlay']:
        (out/(layer+'.png')).write_bytes(view_layer(root,rec,layer))
    a=rec['artifacts']
    shutil.copyfile(root/a['maps'],out/'maps.npz')
    d=rec['assessment']
    return ('<div class="two">'+graphic(src,'原图')+graphic('mask.png','原始二值掩膜')+graphic('overlay.png','预测热图叠加')+
        graphic('errors.png','224² 匹配　绿为重合，橙为多报，红为漏报')+'</div>'+
        '<div class="links">'+link('heat.png','查看纯热图')+link('maps.npz','评测矩阵')+'</div>'+
        table(['真值像素','预测像素','交集','区域 IoU','覆盖率','单图 Pixel AUROC'],
          [[d['gt_pixels'],d['pred_pixels'],d['intersection'],number(d['mask_iou']),number(d['coverage']),number(d['pixel_auroc'])]]))
def waveform(points):
    a=max(1e-9,max(abs(float(x)) for pair in points for x in pair))
    w=len(points)
    path=''.join(f'M{i} {60-55*v[0]/a:.2f}V{60-55*v[1]/a:.2f}' for i,v in enumerate(points))
    return (f'<svg class="wave" viewBox="0 0 {w} 120" role="img" aria-label="波形包络">'
            f'<path d="{path}" stroke="#147aad" fill="none" stroke-width="1.1" /></svg>')
def pump(rec,src,run,out,prefix=''):
    root=run_path(run)
    mel,points=signal(root,rec)
    interp=prefix+'listen.wav';spec=prefix+'mel.png'
    (out/interp).write_bytes(preview(real_path(rec['input_path'])))
    (out/spec).write_bytes(view_layer(root,rec,'mel'))
    g=rec['ground_truth'];p=rec['prediction']
    return (f'<figure class="sound"><figcaption><b>{h(g["unit"])}　{h(g["condition"])}</b>　{h(label(g["label"]))} → {h(label(p["label"]))}　'
            f'分数 {number(p["score"],5)}　阈值 {number(p["threshold"],5)}</figcaption>'+waveform(points)+
            f'<img src="{spec}" alt="Log-Mel 频谱"><small>0 s　　　　　　　　　　首声道 · 峰值归一包络，64 带 Log-Mel 频谱（上高下低）　　　　　　　　　10 s</small>'
            f'<audio controls preload="none" src="{interp}"></audio>'+link(src,'原始 WAV')+'</figure>')

def analyze(item,index):
    num,ds,v,cid,title,why=item
    run=index[(v,'test',ds)]
    root=run_path(run);meta=read(root/'run.json')
    before=read_record(root,cid)
    b=read(root/'badcases'/(cid+'.json'))
    if not before['assessment']['problems'] or b['actual_output']!=before['prediction'] or b['case_id']!=cid:
        raise ValueError('not an isolated error')
    out=OUT/(num+'-'+ds)
    out.mkdir(exist_ok=True,parents=True)
    check_integrity(before)
    src='original'+Path(before['input_path']).suffix.lower()
    save_asset(before['input_path'],out/src,before['sha256'])
    if before.get('annotation_path'):save_asset(before['annotation_path'],out/'boxes.txt',before['annotation_sha256'])
    dump(out/'prediction.json',before)
    shutil.copyfile(root/'badcases'/(cid+'.json'),out/'analysis.json')
    shutil.copyfile(root/'model.json',out/'model.json')
    shutil.copyfile(root/'run.json',out/'run.json')
    excerpt=[s for s in (root/'run.log').read_text(encoding='utf8').splitlines() if
             any(t in s for t in ('  START ','  MODEL ','  END ',' '+cid+' '))]
    if not any(' '+cid+' ' in s for s in excerpt):raise ValueError('missing case in run log')
    save_text(out/'run.log','\n'.join(excerpt)+'\n')
    p=before['prediction'];gt=before['ground_truth']
    extra=[];variants=[];metrics=[]
    for (variant,scope,d),key in index.items():
        if (scope,d)!=('test',ds):continue
        alt=run_path(key)
        m=read(alt/'run.json')
        if m['input_hash']!=meta['input_hash']:raise ValueError('not matched')
        row=read_record(alt,cid)
        if row['sha256']!=before['sha256'] or row['ground_truth']!=gt:raise ValueError('input mismatch')
        pd=row['prediction'];a=row['assessment']
        info=' / '.join(a['problems']) or '未触发错误规则'
        if ds=='D01':
            info+=f" · TP {a['tp']}  FP {a['fp']}  FN {a['fn']}"
        if ds=='D02':
            info+=' · IoU '+number(a['mask_iou'])
        variants.append([label(variant),m['model_version'],number(pd['score'],5),number(pd['threshold'],5),label(pd['label']),info])
        metrics.append([label(variant)]+[number(m['metrics'][k]) for k in KEYS[ds]]+[m['bad_count']])
        dump(out/(variant+'.json'),row)
        extra.append(link(variant+'.json',label(variant)+' JSON'))
    if ds=='D01':plot=boards(before,src,out)
    elif ds=='D02':plot=surface(before,src,run,out)
    elif ds=='D03':
        pr=p['probabilities']
        bars=''.join(f'<div class="prob"><b>{k}</b><div><i style="width:{100*pr[k]:.5f}%"></i></div>{pr[k]:.5f}</div>' for k in ['OK','NG'])
        plot=f'<div class="two">{graphic(src,"铸件原图 · 目录标签 "+h(gt["label"]))}<div class="card"><h3>分类分数</h3>{bars}<p>以 NG 为正类。阈值 {p["threshold"]:.3f}。</p></div></div>'
    elif ds=='D04':
        blocks=[]
        for co in ['6','0','-6']:
            other=f'D04_TEST_{co}dB_'+gt['recording_key'].replace('/','_')
            row=read_record(root,other)
            if row['ground_truth']['recording_key']!=gt['recording_key']:raise ValueError('recording key mismatch')
            start=co+'db_'
            name=src if cid==other else start+'original.wav'
            if name!=src:save_asset(row['input_path'],out/name,row['sha256'])
            dump(out/(start+'prediction.json'),row)
            blocks.append(pump(row,name,run,out,start))
        plot='<p>按机组、类别和文件编号对齐。播放为首声道，原始 WAV 保留全部声道。同编号的不同噪声版本不作独立事件计数。</p>'+''.join(blocks)
    else:
        data=meta['metrics']['by_unit_condition']
        plot=pump(before,src,run,out)+table(['分组','N','AUROC','AUPRC','Recall','FP','FN'],
            [[name,z['n'],number(z['auroc']),number(z['auprc']),number(z['recall']),z['fp'],z['fn']] for name,z in sorted(data.items())])
    text=[f'<div class="breadcrumb">{link("../index.html","← 样本目录")} <span> / {num} · {ds} · {h(label(v))}</span></div>',
          f'<h1>{h(title)}</h1><p class="ident">{h(cid)}　/　{run}</p>',
          '<div class="tags">'+''.join(f'<b>{h(e)}</b>' for e in b['problem_type'])+'<span>人工结论待登记</span></div>',
          f'<p class="lead">{h(why)}</p>',
          '<h2>输入与输出</h2>',
          table(['来源真值','实际判定','模型分数','工作阈值','数据版本'],[[label(gt['label']),label(p['label']),number(p['score'],6),number(p['threshold'],6),b['dataset_version']]]),
          f'<p>预期判据　{h(before["expected_output"]["judge"])}</p>',plot,
          '<h2>同一样本的版本对比</h2>',table(['实验','权重版本','分数','阈值','判定','排查结果'],variants),
          '<div class="links">'+''.join(extra)+'</div>',
          '<h3>该数据集的完整独立测试</h3>',table(['实验']+[TITLES[k] for k in KEYS[ds]]+['问题样本数'],metrics),
          '<h2>归因与下一步</h2><div class="two"><section class="card"><h3>已经观察到</h3>'+''.join('<p>'+h(f)+'</p>' for f in b['facts'])+
          '</section><section class="card amber"><h3>有待验证</h3><p>'+h(b['root_cause'])+'</p><p>'+h(b['verification_needed'])+'</p></section></div>',
          f'<h3>下一轮实验</h3><p>{h(b["improvement_plan"])}</p>', '<p>'+('该编号已在独立候选集，应在核验后保留回归。' if cid in CANDIDATE_IDS else '建议人工复核标签后纳入下一版候选。')+'</p>',
          '<h2>原始证据</h2><div class="links">'+''.join(link(*z) for z in [(src,'原始输入'),('prediction.json','原始预测'),('analysis.json','独立错误记录'),('run.log','日志摘录'),('model.json','模型卡'),('run.json','运行元数据'),('sha256.txt','校验清单')])+('</div>'),
          '<div class="paths"><b>实验目录</b><code>experiments/runs/'+run+'/</code><b>原始路径</b><code>'+h(before['original_path'])+'</code><b>SHA-256</b><code>'+before['sha256']+'</code></div>']
    ix=int(num)-1
    nav=''
    if ix>0:
        a=CASES[ix-1];nav+=link('../'+a[0]+'-'+a[1]+'/index.html','← 上一例')
    if ix+1<len(CASES):
        a=CASES[ix+1];nav+=link('../'+a[0]+'-'+a[1]+'/index.html','下一例 →')
    text.append('<div class="links">'+nav+'</div>')
    save_text(out/'index.html',wrap(title,''.join(text),1))
    save_text(out/'sha256.txt',''.join(f'{sha(f)}  {f.name}\n' for f in sorted(out.iterdir()) if f.is_file() and f.name!='sha256.txt'))
    return dict(num=num,dataset_id=ds,variant=v,title=title,case_id=cid,run_id=run,problem_type=' / '.join(b['problem_type']),
          original=before['original_path'],actual=p['label'],expected=gt['label'],score=p['score'],threshold=p['threshold'],path=out.name+'/index.html')

def catalog(index):
    rows=[];summary=[];universe=set()
    for (v,scope,ds),key in index.items():
        root=run_path(key);m=read(root/'run.json')
        cases=lines(root/'badcases.jsonl')
        if sha(root/'badcases.jsonl')!=m['badcase_hash'] or len(cases)!=m['bad_count']:raise ValueError('badcase index incomplete')
        counts=Counter()
        for rec in cases:
            cid=rec['case_id'];file=root/'badcases'/(cid+'.json')
            if rec!=read(file):raise ValueError('individual record differs from index')
            counts.update(rec['problem_type'])
            if scope=='test' and v=='baseline':universe.add(cid)
            rows.append(dict(badcase_id=rec['badcase_id'],dataset=ds,scope=scope,variant=v,run_id=key,
                case_id=cid,problem_type=' / '.join(rec['problem_type']),ground_truth=rec['ground_truth']['label'],
                predicted=rec['actual_output']['label'],score=rec['actual_output']['score'],
                threshold=rec['actual_output']['threshold'],model_version=m['model_version'],
                dataset_version=m['dataset_version'],input_path=rec['input_sample'],input_hash=rec['input_sha256'],
                problem_file=file.relative_to(HOME).as_posix(),log=(root/'run.log').relative_to(HOME).as_posix()))
        if dict(counts)!=m['problem_counts']:raise ValueError('different problem tallies')
        summary.append(dict(variant=v,scope=scope,dataset=ds,run_id=key,n=m['succeeded'],errors=m['bad_count'],
                       types=' · '.join(f'{name} {value}' for name,value in counts.items()) or '未触发'))
    if len({r['badcase_id'] for r in rows})!=len(rows):raise ValueError('badcase ID collision')
    write_csv(OUT/'catalog.csv',rows);write_csv(OUT/'statistics.csv',summary)
    return len(rows),len(universe),summary

def main():
    if (HOME/'PORTABLE').exists():raise ValueError('案例档案的重新汇编需要完整版')
    OUT.mkdir(exist_ok=True,parents=True)
    index={(v,scope,ds):key for v,scope,ds,key in registered()}
    global CANDIDATE_IDS
    CANDIDATE_IDS={r['case_id'] for r in lines(GOLD/'manifest.jsonl')}
    shutil.copyfile(ROOT/'web/book.css',OUT/'book.css')
    total,unique,summary=catalog(index)
    examples=[analyze(c,index) for c in CASES if (c[2],'test',c[1]) in index]
    write_csv(OUT/'examples.csv',examples)
    dump(OUT/'examples.json',examples)
    links=''.join(f'<a class="sample" href="{x["path"]}"><b>{x["num"]}　{x["dataset_id"]}　/　{h(label(x["variant"]))}</b>'
                  f'<strong>{h(x["title"])}</strong><span>{h(x["problem_type"])}　→</span></a>' for x in examples)
    rows=[[x['dataset'],label(x['variant']),x['n'],x['errors'],x['types']] for x in sorted(summary,key=lambda t:t['dataset']) if x['scope']=='test']
    page=f"""<section class="hero"><div>QC　/　02　　　EVIDENCE</div><h1>从一条误判回到原始输入</h1>
    <p>收录 {len(examples)} 份代表案例。可核对原件、真值、实测输出，查看同一输入在不同版本中的变化。</p>
    <div class="stats"><div><b>{unique:,}</b>主基线问题样本</div><div><b>{len(index)}</b>已登记实验</div><div><b>{total:,}</b>跨实验错误记录</div></div></section>
    <p>主基线按五个独立测试集去重计数。同一张图可包含多类问题。候选集、扩展组和对照实验有重复输入，跨实验记录数不代表独立样本数。</p>
    <div class="links">{link('catalog.csv','全部错误清单 CSV')}{link('statistics.csv','分组统计 CSV')}{link('examples.csv','代表案例 CSV')}</div>
    <h2>按问题复盘</h2><div class="grid">{links}</div><h2>各版本的独立测试</h2>
    {table(['数据集','版本','样本量','问题数','逐类计数，可重叠'],rows)}
    <p>所有归因属于待验证的技术判断。人工复核意见可在工作台的“错误样本库”中填写。独立记录保存在 experiments/runs/实验编号/badcases/样本编号.json。</p>"""
    save_text(OUT/'index.html',wrap('错误样本档案',page))
    print(now(),len(index),'experiments',total,'records',unique,'primary cases',len(examples),'examples',flush=True)

if __name__=='__main__':main()
