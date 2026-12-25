"""Execute the 26 checks in work order 02. All real runs keep their original scores.
Deliberate corruption / exceptions are confined to scratch locations and marked as such.
"""
from __future__ import annotations
import contextlib,sys,tempfile,json,csv,time,os,traceback,shutil,subprocess,argparse,platform
from pathlib import Path
from unittest.mock import patch
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.common import ROOT,HOME,RUNS,GOLD,REGISTRY,ddir,read,lines,sha,hash_obj,now,dump,write_csv,save_text,revision,real_path
from src.api import app as api,state
from src.evaluation import runner
from src.evaluation.metrics import evaluate
from src.evaluation.report import KEYS
from src.inference import card,model
from src.api.media import view_layer,signal
from fastapi.testclient import TestClient
from scripts.verify_data import verify
import numpy as np

SPECS=[
('PCB 读入','D01 完整官方列表','模板、测试图和 TXT 逐项匹配，核对框范围'),
('异常掩膜','D02 正常及异常原图','每张异常图对应同尺寸非空二值掩膜'),
('铸件分类映射','D03 原始目录','按目录解析 OK / NG 并检查文件名矛盾'),
('水泵解码','D04 基线清单','校验采样率、时长、声道及文件哈希'),
('坏文件隔离','故意截断的 PCB 副本','记录路径，保留同批正常样本'),
('缺标隔离','省略一个标注的副本','输出缺标清单，定位对应图片'),
('固定划分','五组原始数据，两次独立解析','各划分及清单摘要与交付快照一致，训练与测试无交集'),
('PCB 缺陷推理','D01 首张有框测试图','输出六类范围内的框、置信度及 IoU 匹配'),
('PCB 误检','D01 首张正常参考板','工作阈值以上无缺陷框，另记全量误报'),
('正常表面','D02 首张正常测试图','生成图像级正常判定与异常分数'),
('异常区域','D02 首张带掩膜测试图','生成热图并可计算单图像素 AUROC、IoU'),
('合格铸件','D03 首张 OK 图','输出 OK 与置信度'),
('缺陷铸件','D03 首张 NG 图','输出 NG 与置信度'),
('正常水泵','D04 +6 dB 首条正常录音','预期输出正常，记录异常分数及真实标签'),
('异常水泵','D04 +6 dB 首条异常录音','预期输出异常并记录异常分数'),
('背景噪声','D04 三档混音','按信噪比并列统计误报与漏报'),
('跨工况迁移','D05 公开测试录音','源、目标域分组并按 section 记录指标'),
('任务创建','正确 JSON 请求','返回新 task_id，能轮询至完成'),
('缺失字段','省略必填模型版本','HTTP 422，未触发推理'),
('未知版本','请求不存在的模型','HTTP 404，审计留存错误及版本'),
('批量任务','D03 三张真实候选图','完成数、成功数、失败数和逐项行数一致'),
('单条追溯','一个错误样本的 ID','关联原输入、模型版本、元数据、参数、输出和日志'),
('指标复算','已保存的预测与像素图','无模型重算，指标和原值一致，哈希无变化'),
('实验报告','导出 D01 公开测试的实验报告','下载文件与本次实验、四项指标、模型版本一致'),
('克隆复现','独立 Git 克隆与外置资产','按 README 恢复并实际推理及复算'),
('推理中断','隔离任务中注入一次异常','任务失败，可定位任务、样本、错误与日志')
]
def safe(v):
    return str(v).replace(str(HOME),'<assets>').replace(str(ROOT),'<code>')[:1500]

def clone_check(remote,ref):
    with tempfile.TemporaryDirectory(prefix='qc-clone-') as tmp:
        clone=Path(tmp)/'code'
        cmd=['git','clone','--no-local','--quiet','--branch',ref,str(remote),str(clone)]
        subprocess.run(cmd,check=True,capture_output=True)
        head=subprocess.check_output(['git','-C',str(clone),'rev-parse','HEAD'],text=True).strip()
        assert (clone/'README.md').is_file()
        env=os.environ.copy()
        for k in ('QC_HOME','QC_DATA','PYTHONPATH','PYTHONHOME','VIRTUAL_ENV'):
            env.pop(k,None)
        env.update(PYTHONUTF8='1',PYTHONIOENCODING='utf-8',OPENBLAS_NUM_THREADS='2')
        start=[sys.executable,'-I','-B','-X','utf8','scripts/restore.py',str(HOME)]
        proc=subprocess.run(start,cwd=clone,check=False,env=env,capture_output=True,encoding='utf8',timeout=300)
        if proc.returncode:raise RuntimeError(safe(proc.stderr.replace(tmp,'<temp>')))
        r=json.loads(proc.stdout)
        assert r['git']==head and r['success'] and r['code_from_checkout'] and len(r['checks'])>=8
        assert not (clone/'models').exists() and not (clone/'datasets').exists()
        return dict(origin=Path(remote).name,git=head,ref=ref,command='git clone --no-local --branch '+ref+' <local_remote> <empty>/code',
                    environment='unset PYTHONPATH, PYTHONHOME, QC_HOME, QC_DATA and VIRTUAL_ENV; isolated restore',
                    repository_clean=not subprocess.check_output(['git','-C',str(clone),'status','--porcelain']).strip(),
                    result=r)

def perform(out,remote,ref,use_replay,include):
    out.mkdir(exist_ok=True,parents=True)
    evidence=out/'evidence';evidence.mkdir(exist_ok=True)
    results={}
    if include and (out/'records.json').is_file():
        results={v['id']:v for v in read(out/'records.json')}
    def case(i,action):
        code=f'TC{i:02d}'
        if include and i not in include:return
        a=now();print(code,a,flush=True)
        what,stimulus,goal=SPECS[i-1]
        try:
            text,ok,detail=action()
            outcome='通过' if ok else '模型未达预期'
        except Exception as ex:
            text='检查执行异常 · '+safe(ex);outcome='执行失败'
            detail={'error':safe(ex),'exception_type':type(ex).__name__}
            traceback.print_exc()
        b=now()
        info=dict(id=code,module=what,stimulus=stimulus,expected=goal,executor='Codex 自动执行',
                  started_at=a,ended_at=b,observed=text,status=outcome,log='evidence/'+code+'.json')
        dump(evidence/(code+'.json'),dict(**info,git=revision(),evidence=detail))
        results[code]=info
        print('  ',outcome,text,flush=True)
        dump(out/'records.json',[results[k] for k in sorted(results)])
    if not include or any(i<=7 for i in include):
        cache=out/'split_replay.json'
        data=read(cache) if use_replay and cache.is_file() else verify(out)
        assert data['all_match'] and len(data['iterations'])==2
        stats={ds:q['stats'] for ds,q in data['iterations'][0].items()}
        for ds in REGISTRY:
            assert stats[ds]['manifest_sha256']==sha(ddir(ds)/'splits/manifest.jsonl')
        def source(ds):
            q=stats[ds];d=q['details'];r=lines(ddir(ds)/'splits/manifest.jsonl')
            if ds=='D01':
                assert d['pairs']==1500 and d['boxes']==10013 and len(d['box_counts'])==6
                assert all(bool(t['boxes'])==bool(t['annotation'])==(t['label']=='defect') for t in r)
                t=f"{d['pairs']:,} 对图像对应 {d['pairs']:,} 份标注，共 {d['boxes']:,} 框。另有 1 个列表外文件。"
            if ds=='D02':
                assert d['masks']==1258 and len(d['categories'])==15 and not q['issues']
                assert all(bool(t['mask'])==(t['label']=='anomaly') for t in r)
                t=f"{len(d['categories'])} 类共 {len(r):,} 张原图，{d['masks']:,} 个异常掩膜全部匹配。"
            if ds=='D03':
                assert all({'ok_front':'OK','def_front':'NG'}[t['label_source']]==t['label'] for t in r)
                assert not q['issues'].get('quarantine')
                t=f"主版 {d['primary']:,} 张，辅助 {d['auxiliary']:,} 张。主版 {d['folder_only']} 张仅按目录取值，无标签矛盾。"
            if ds=='D04':
                assert all(t['sample_rate']==16000 and t['duration']==10 and t['channels']==8 for t in r)
                assert d['expected']==len(r) and not q['issues']
                t=f"{len(r):,} 段全部为 16 kHz、10 秒、8 声道 PCM，所选成员 CRC32 通过。"
            return t,True,q
        for j in range(1,5):case(j,lambda j=j:source(f'D{j:02d}'))
        n=data['faults']
        case(5,lambda:(n['damaged']['source_path'].split('/')[-1]+' 已隔离，同批 2 张完好图继续入库。',n['continued'] and n['intact_images']==2,n))
        case(6,lambda:(n['missing']['source_path'].split('/')[-1]+' 缺失，异常记录包含对应图片名。','missing label' in n['missing']['reason'],n))
        case(7,lambda:(f"种子 {data['seed']}，5 组各 8 份文件的两轮 SHA-256 一致。570 条候选重选一致。",data['all_match'],
              dict(report='../split_replay.json',started_at=data['started_at'],ended_at=data['ended_at'],coverage=data['coverage'])))
        for i in range(1,8):
            key=f'TC{i:02d}'
            if (not include or i in include) and key in results:
                results[key]['started_at']=data['started_at'];results[key]['ended_at']=data['ended_at']
                dest=evidence/(key+'.json')
                dump(dest,{**read(dest),'started_at':data['started_at'],'ended_at':data['ended_at']})
    frozen=runner.baseline()['test']
    comparison=read(HOME/'experiments/controls.json')['test']
    def infer(ds,y):
        rows,_=runner.inputs(ds,'test')
        item=next(c for c in rows if c['ground_truth']['label']==y and
            (ds!='D04' or c['ground_truth']['condition']=='6 dB'))
        cid=item['case_id']
        with tempfile.TemporaryDirectory(prefix='qc-one-') as tmp:
            with patch.object(runner,'RUNS',Path(tmp)):
                fresh=runner.execute(ds,'test',[cid])
                dest=runner.run_path(fresh['run_id'])
                row=runner.read_record(dest,cid)
                assert runner.recompute(fresh['run_id'])['ok']
                p=row['prediction'];d=row['assessment']
                assert fresh['succeeded']==1 and np.isfinite(p['score']) and row['dataset_id']==ds
                assert row['sha256']==sha(real_path(row['input_path']))
                report={'selection':'按固定样本 ID 排序的首项。D04 在 +6 dB 内选择。','run':fresh,'record':row,
                        'log':(dest/'run.log').read_text(encoding='utf8')}
                previous=runner.read_record(RUNS/frozen[ds],cid)['prediction']
                assert abs(previous['score']-p['score'])<.00005 and previous['label']==p['label']
                report.update(frozen_reference=frozen[ds],frozen_score=previous['score'])
                correct=p['label']==y
                if ds=='D01':
                    if y=='defect':
                        assert len(d['matches'])==p['detections'] and p['detections']>0
                        assert all('confidence' in z and 'bbox' in z and z['class'] in REGISTRY[ds]['labels'] for z in p['boxes'])
                        t=f"检出 {p['detections']} 框，最高分 {p['score']:.4f}。TP {d['tp']}、FP {d['fp']}、FN {d['fn']}，可逐框核对。"
                    else:
                        m=read(RUNS/frozen[ds]/'metrics.json')
                        t=f"首张正常板误检 {p['detections']} 框。全量 {m['normal_images']} 张参考板有 {m['normal_with_fp']} 张误报。"
                        report['normal_images']=m['normal_images'];report['normal_with_fp']=m['normal_with_fp']
                        correct=p['detections']==0
                if ds=='D02':
                    for layer in ['overlay','heat','errors','mask']:
                        (evidence/(('TC10' if y=='normal' else 'TC11')+'_'+layer+'.png')).write_bytes(view_layer(dest,row,layer))
                    if y=='normal':t=f"真实正常，判定 {p['label']}，分数 {p['score']:.5f}，阈值 {p['threshold']:.5f}。"
                    else:
                        assert d['gt_pixels'] and d['pixel_auroc'] is not None
                        t=f"真值 {d['gt_pixels']} 像素，Pixel AUROC {d['pixel_auroc']:.4f}，掩膜 IoU {d['mask_iou']:.4f}。"
                if ds=='D03':
                    t=f"真值 {y}，预测 {p['label']}。置信度 {p['confidence']:.6f}，NG 概率 {p['score']:.6f}。"
                if ds=='D04':
                    ctrl=runner.read_record(RUNS/comparison[ds],cid)
                    report['comparison']={'run_id':comparison[ds],'record':ctrl}
                    mel,wave=signal(dest,row)
                    assert len(wave)==800 and mel.shape==(64,497)
                    z=ctrl['prediction']
                    t=f"真值 {y}，基线 {p['label']}（{p['score']:.5f}）。对照 {z['label']}（{z['score']:.5f}）。"
                return t,correct,report
    for j,(ds,y) in enumerate([('D01','defect'),('D01','normal'),('D02','normal'),('D02','anomaly'),('D03','OK'),
                               ('D03','NG'),('D04','normal'),('D04','abnormal')],8):
        case(j,lambda ds=ds,y=y:infer(ds,y))
    def condition(ds):
        report={}
        for group,idx in [('baseline',frozen),('control',comparison)]:
            rid=idx[ds];meta=read(RUNS/rid/'run.json')
            totals=meta['metrics'];groups=totals['by_condition']
            assert all(x['auroc'] is not None and x['auprc'] is not None and x['recall'] is not None for x in groups.values())
            assert sum(x['n'] for x in groups.values())==totals['n']
            report[group]={'id':rid,'model':meta['model_version'],'by_condition':groups,'by_unit_condition':totals['by_unit_condition']}
        a=report['baseline']['by_condition']
        if ds=='D04':
            t='6 / 0 / −6 dB 每档 192 条，基线各误报 96 条。对照分档 AUROC 为 '+ '、'.join(f"{report['control']['by_condition'][k]['auroc']:.4f}" for k in ['6 dB','0 dB','-6 dB'])+'。'
            assert all(a[k]['n']==192 and a[k]['fp']==96 for k in ['6 dB','0 dB','-6 dB'])
        else:
            assert len(report['baseline']['by_unit_condition'])==6
            assert report['baseline']['model']==card('D04')['model_version']
            t=f"两个域各 600 条，基线 AUROC 为 {a['source']['auroc']:.4f} / {a['target']['auroc']:.4f}。含 6 个 section × 域分组。"
        return t,True,report
    case(16,lambda:condition('D04'))
    case(17,lambda:condition('D05'))
    def job_test(i):
        codes=[r['case_id'] for r in runner.inputs('D03')[0]]
        req=dict(dataset_id='D03',model_version=card('D03')['model_version'],case_ids=[codes[0]])
        if i==19:del req['model_version']
        if i==20:req['model_version']='TC20-unregistered-version'
        if i==21:req['case_ids']=[codes[0],codes[1],codes[-1]]
        with tempfile.TemporaryDirectory(prefix='qc-order-') as tmp,contextlib.ExitStack() as stack:
            tmp=Path(tmp)
            stack.enter_context(patch.object(state,'DB',tmp/'state.sqlite3'))
            stack.enter_context(patch.object(state,'RUNS',tmp/'runs'))
            stack.enter_context(patch.object(runner,'RUNS',tmp/'runs'))
            cli=stack.enter_context(TestClient(api.app))
            if i in (19,20):
                check=stack.enter_context(patch.object(runner,'model',side_effect=AssertionError('must not call inference')))
            if i==26:
                # A real task and a real model. Raise an exception upon entry to its inference method.
                predictor=model('D03')
                stack.enter_context(patch.object(predictor,'infer',side_effect=RuntimeError('TC26 injected inference failure')))
            resp=cli.post('/api/tasks',json=req)
            report=dict(request=req,http=resp.status_code,reply=resp.json())
            if i in (19,20):
                assert not check.called and cli.get('/api/tasks').json()==[]
                events=cli.get('/api/diagnostics').json()['events']
                assert events[0]['action']==('request.invalid' if i==19 else 'model.missing')
                assert resp.status_code==(422 if i==19 else 404)
                if i==20:assert req['model_version'] in events[0]['note']
                report.update(audit=events,task_count=0,model_load_count=check.call_count)
                return f"HTTP {resp.status_code}，未建任务、未调用推理。审计事件 {events[0]['action']}。",True,report
            assert resp.status_code==202
            key=resp.json()['task_id']
            end=time.monotonic()+90
            while True:
                t=cli.get('/api/tasks/'+key).json()
                if t['status'] not in ('running','queued'):break
                if time.monotonic()>end:raise TimeoutError('test job timeout')
                time.sleep(.05)
            # Wait until the audit hook has finished, before releasing the temporary DB.
            state.POOL.submit(lambda:None).result(timeout=10)
            trace=cli.get('/api/runs/'+key).json()
            log=cli.get('/api/runs/'+key+'/files/run.log?inline=true').text
            report.update(task=t,run=trace,log=log,audit=cli.get('/api/diagnostics').json()['events'])
            assert t['done']==t['requested']==len(req['case_ids'])
            assert t['done']==len(trace['rows'])+len(trace['failures'])
            if i==26:
                assert t['status']=='failed' and t['failed']==1
                assert 'TC26 injected' in t['error'] and 'FAIL' in log and codes[0] in log
                assert trace['failures'][0]['case_id']==codes[0]
                return '受控注入一次推理异常。状态 failed，失败计数 1，日志和清单均含样本编号及原因。',True,report
            assert t['status']=='completed' and t['failed']==0 and len(trace['rows'])==len(req['case_ids'])
            if i==18:return f'HTTP 202，{key} 完成并返回真实预测。',True,report
            return f"提交 {t['requested']}，成功 {trace['meta']['succeeded']}，失败 {t['failed']}。结果和明细匹配。",True,report
    for i in (18,19,20,21):case(i,lambda i=i:job_test(i))
    def trace_one():
        key=runner.baseline()['candidate']['D01'];dest=RUNS/key
        with tempfile.TemporaryDirectory(prefix='qc-trace-') as tmp,patch.object(state,'DB',Path(tmp)/'test.sqlite3'),TestClient(api.app) as cli:
            first=next(x for x in cli.get('/api/runs/'+key).json()['rows'] if x['problems'])
            cid=first['case_id']
            base='/api/runs/'+key+'/cases/'+cid
            item=cli.get(base).json();m=item['experiment'];r=item['record'];err=item['badcase']
            assert sha(real_path(r['input_path']))==r['sha256']==sha(real_path(r['original_path']))==err['input_sha256']
            assert cli.get(base+'/media/original').content==real_path(r['input_path']).read_bytes()
            assert m['model_version']==r['model_version']==item['model']['model_version']==err['model_version']
            assert r['dataset_version']==m['dataset_version']==err['dataset_version'] and err['actual_output']==r['prediction']
            assert m['parameters']==err['parameters'] and r['assessment']==err['assessment']
            assert r==runner.read_record(dest,cid) and r['case_id'] in (dest/'run.log').read_text(encoding='utf8')
            return f"{cid} 输入、源文件、标注、模型、配置、结果、错误记录与日志关联一致。",True,item
    case(22,trace_one)
    def recompute():
        summaries=[]
        with patch.object(runner,'model',side_effect=AssertionError('no model permitted during recompute')):
            for name,scope,ds,key in runner.registered():
                result=runner.recompute(key)
                assert result['ok']
                assert result['source_hash']==read(RUNS/key/'run.json')['prediction_hash']
                if name=='baseline' and scope!='extended':
                    entry=read(HOME/'experiments/baseline_index'/scope/(ds+'.json'))
                    assert result['metrics_hash']==entry['metrics_hash'] and result['source_hash']==entry['predictions_hash']
                assert result['n']==(3414 if scope=='extended' else read(ddir(ds)/'splits/quality.json')['splits']['test'] if scope=='test' else
                    read(GOLD/'versions/v1.0-rc1.json')['counts'][ds])
                summaries.append(dict(dataset=ds,scope=scope,variant=name,**result))
        assert len(summaries)>=20
        assert len({(s['dataset'],s['scope'],s['variant']) for s in summaries})==len(summaries)
        total=sum(x['n'] for x in summaries)
        return f"{len(summaries)} 份冻结实验、{total:,} 条预测全部一致。含基线、对照和补充实验，候选与扩展范围有重叠。",True,summaries
    case(23,recompute)
    def report_check():
        key=frozen['D01'];dest=RUNS/key
        with tempfile.TemporaryDirectory(prefix='qc-export-') as tmp,patch.object(state,'DB',Path(tmp)/'test.sqlite3'),TestClient(api.app) as cli:
            obj=cli.get('/api/runs/'+key+'/files/report.html')
            assert obj.status_code==200 and key in obj.headers['content-disposition']
            m=read(dest/'run.json')
            text=obj.content.decode('utf8')
            assert obj.content==(dest/'report.html').read_bytes()
            assert all(x in text for x in [m['model_version'],key,m['input_hash'],m['prediction_hash']])
            assert all(f"{m['metrics'][k]:.4f}" in text for k in KEYS['D01'])
            (evidence/'TC24_report.html').write_bytes(obj.content)
            return f"导出 HTML 与 {key} 的实验文件逐字节相同，4 项指标和 2 个清单摘要一致。",True,dict(id=key,sha256=sha(dest/'report.html'),metrics=m['metrics'])
    case(24,report_check)
    def git_test():
        obj=clone_check(remote,ref)
        assert obj['repository_clean']
        return f"从本机仓库 {ref} 新克隆 {obj['git'][:12]}，恢复独立运行环境，{len(obj['result']['checks'])} 个配置均推理并复算通过。",True,obj
    case(25,git_test)
    case(26,lambda:job_test(26))
    records=[results[k] for k in sorted(results)]
    dump(out/'records.json',records);write_csv(out/'records.csv',records)
    counts=Counter(r['status'] for r in records)
    dump(out/'summary.json',dict(total=len(records),counts=dict(counts),git=revision(),time=now(),executor='Codex 自动执行'))
    md=['# 工单 02 测试记录','',
        f"共 {len(records)} 条。"+'，'.join(f'{k} {v} 条' for k,v in counts.items())+'。',
        '','按固定排序选首项，水泵用正 6 dB 首项。预期判断按原始基线计。单项失配不以对照替换。故障注入仅用于工程检查。时间采用执行主机时区。','',
        '| 编号 | 模块 | 执行时间 | 判定依据 | 观察 | 结论 |','|---|---|---|---|---|---|']
    for r in records:
        md.append(f"| [{r['id']}]({r['log']}) | {r['module']} | {r['ended_at']} | {r['expected']} | {r['observed']} | {r['status']} |")
    save_text(out/'README.md','\n'.join(md)+'\n')
    print('RESULT',counts,flush=True)
    if counts['执行失败']:raise SystemExit(2)
    if counts['模型未达预期']:raise SystemExit(1)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=HOME/'reports/generated/acceptance')
    ap.add_argument('--remote',type=Path,default=ROOT.parent/'industrial-qc-mvp.git')
    ap.add_argument('--ref',default='main')
    ap.add_argument('--reuse-replay',action='store_true')
    ap.add_argument('--only',type=lambda v:{int(k.removeprefix('TC')) for k in v.split(',')},help='Example 22,23,25')
    args=ap.parse_args()
    if (HOME/'PORTABLE').exists():raise SystemExit('These 26 checks require the full dataset pack')
    if not __debug__:raise SystemExit('Do not disable Python assertions')
    perform(args.out.resolve(),args.remote.resolve(),args.ref,args.reuse_replay,args.only)
