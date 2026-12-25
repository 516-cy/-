"""Evidence-bounded explanations. Observations, hypotheses and next tests remain distinct."""
from collections import Counter
from src.common import now

def explain(row,metrics):
    g,p,d=row['ground_truth'],row['prediction'],row['assessment']
    ds=row['dataset_id']
    facts=[]
    if ds=='D01':
        facts.append(f"标注 {len(g['boxes'])} 框，在置信度 {p['threshold']:.3f} 下检出 {p['detections']} 框。同类 IoU ≥ 0.50 一对一匹配得到 TP {d['tp']}、FP {d['fp']}、FN {d['fn']}。")
        hypothesis='纹理或形态相似可能使分类和目标性分数不稳定。'
        next_test='逐框查看邻域与对应模板，在独立验证组上比较置信度、输入分辨率与类别混淆矩阵。'
        for item in d['miss_detail'][:2]:
            b=g['boxes'][item['gt_index']]
            x,y,u,v=b['bbox']
            note=f"{b['class']} 真值框为 {u-x}×{v-y} 像素，最近同类候选 IoU {item['iou']:.3f}"
            if item['confidence'] is not None:note+=f"，置信度 {item['confidence']:.4f}"
            facts.append(note+'。')
            if item['iou']>=.5 and item['confidence'] is not None and item['confidence']<p['threshold']:
                facts.append('该同类框达到匹配重叠要求，但分数低于工作阈值。')
                hypothesis='当前工作阈值造成该候选未入选。低分原因仍需检查训练覆盖和局部纹理。'
            elif (u-x)*(v-y)<1024:hypothesis='漏检目标面积小于 32² 像素，特征下采样可能削弱细节。'
        wrong=[v for v in d['matches'] if v['status']!='tp']
        if wrong:
            w=wrong[0]
            facts.append(f"首个未匹配框类别 {w['class']}，置信度 {w['confidence']:.3f}，最近真值 IoU {w['nearest_iou']:.3f}，状态 {w['status']}。")
        improve='在验证组上按尺寸检查召回，比较切片推理、置信度或标注复核带来的精度与召回变化。'
    elif ds=='D02':
        facts.append(f"{g['category']} / {g['defect_type']}，图像分数 {p['score']:.4f}，图像阈值 {p['threshold']:.4f}，像素阈值 {p['pixel_threshold']:.4f}。")
        facts.append(f"224×224 网格有 {d['gt_pixels']} 个真值像素、{d['pred_pixels']} 个预测像素，交集 {d['intersection']}，IoU {(d['mask_iou'] or 0):.4f}。")
        if d['pixel_auroc'] is not None:facts.append(f"单图 Pixel AUROC 为 {d['pixel_auroc']:.4f}。")
        if '定位不准' in d['problems']:
            facts.append('图像级异常判断正确，区域 IoU 低于本实验 0.10 排查线。')
        hypothesis='局部特征步长、平滑和正常纹理变化均可能改变热区边界。图像阈值与像素阈值需分别检查。'
        next_test='回看原尺寸 Mask 与峰值热区，固定图像阈值，在另划的验证样本上比较像素分位点与不同特征层。'
        improve='保留正常样本记忆库，对照更细的特征网格和分品类阈值，分别汇报区域与图像表现。'
    elif ds=='D03':
        facts.append(f"原目录 {g['source']} 对应 {g['label']}，NG 分数 {p['score']:.5f}，以 {p['threshold']:.3f} 为阈值，判为 {p['label']}。")
        facts.append(f"分数距阈值 {abs(p['score']-p['threshold']):.4f}。数据仅有图像标签，不能据此指定具体缺陷位置。")
        hypothesis='可能受铸件反光、孔缘纹理或缩放影响。类别真值不能证明具体程度。'
        next_test='核对原图、同类近邻和文件夹标签，比较独立验证集内不同缩放尺寸的误判率。'
        improve='按漏放和误拦成本在验证集上选择工作点，并复核低间隔样本。'
    else:
        facts.append(f"{g['unit']} / {g['condition']}，真实 {g['label']}，异常分数 {p['score']:.5f}，阈值 {p['threshold']:.5f}，预测 {p['label']}。")
        sig=p['signal']
        facts.append(f"原文件 {g['sample_rate']} Hz、{g['channels']} 声道、{g['duration']:.1f} 秒，首声道 RMS {sig['rms_dbfs']:.2f} dBFS。")
        perf=metrics.get('by_condition',{}).get(g['condition'],{})
        if perf.get('auroc') is not None:facts.append(f"同层 {perf['n']} 条记录，AUROC {perf['auroc']:.4f}，FP {perf['fp']}、FN {perf['fn']}。")
        hypothesis=('背景噪声或新设备的频带分布差异可能影响得分。仅凭单个错误不能确认噪声是根因。' if ds=='D04'
            else '跨语料的通道和设备差异可能影响迁移，域标签不能单独指认物理原因。')
        next_test=('在同一设备及同编号的不同噪声条件下比较分数和频谱，检查按机器分层的校准曲线。' if ds=='D04'
                   else '分别查看 source、target 和各 section 的正常性分布，新增独立校准集再作对照。')
        improve='在开发集对比噪声增强、按频带归一化和独立工况校准，保留现有冻结结果作对照。'
    return dict(facts=facts,root_cause=hypothesis,verification_needed=next_test,improvement_plan=improve,
        golden_recommendation='已在候选集，建议人工确认并保留回归' if row.get('golden_version') else '建议复核真值后纳入下一版候选集')

def record(meta,row,metrics):
    evidence=explain(row,metrics)
    return dict(badcase_id='BC_'+meta['run_id']+'_'+row['case_id'],case_id=row['case_id'],
        dataset_id=row['dataset_id'],dataset_version=row['dataset_version'],problem_type=row['assessment']['problems'],
        input_sample=row['input_path'],original_path=row['original_path'],input_sha256=row['sha256'],
        ground_truth=row['ground_truth'],actual_output=row['prediction'],expected_output=row['expected_output'],
        assessment=row['assessment'],artifacts=row['artifacts'],model_name=meta['model_name'],model_version=meta['model_version'],
        parameters=meta['parameters'],run_id=meta['run_id'],run_log='run.log',prediction_file='predictions.jsonl',
        created_at=now(),review_status='pending_human',human_conclusion=None,**evidence)
