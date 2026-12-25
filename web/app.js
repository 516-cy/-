const pages=[
 {id:1,name:'数据集管理',icon:'db',subtitle:'查看数据来源、类别分布和划分结果，核对候选黄金集。'},
 {id:2,name:'算法基线配置',icon:'settings',subtitle:'选择已登记的模型与输入，提交单样本或批量任务。'},
 {id:3,name:'检测结果分析',icon:'scan',subtitle:'逐样本对照原始输入、真实标注和模型输出。'},
 {id:4,name:'评测与追溯',icon:'chart',subtitle:'检查真实指标，定位错误样本，复算并导出实验报告。'}
];
const palettes={D01:['#3376ec','#0fa49a','#eb9d39','#7c72df','#56a9d6','#dd6a69'],D02:['#e09a36','#2375dc'],D03:['#ee9748','#218f8d'],D04:['#de8c40','#22879e'],D05:['#de8c40','#22879e']};
const app=createApp({
 setup(){
 const overview=shallowRef(null),route=ref(1),ds=ref('D01'),busy=ref(false),error=ref(''),toasts=ref([]),modal=ref(''),modalTitle=ref(''),modalContent=ref(''),tab=ref('summary');
 const loading=ref(false),entries=ref([]),caseId=ref(''),sample=shallowRef(null),mode=ref('single'),source=ref('candidate'),variant=ref('baseline'),params=reactive({}),file=shallowRef(null),category=ref('screw'),search=ref(''),status=ref('all'),scenario=ref(''),picked=ref([]),scopeFilter=ref('all');
 const task=ref(null),history=ref([]),active=ref(''),run=shallowRef(null),current=shallowRef(null),checkResult=ref(null),caseSearch=ref(''),problemFilter=ref(''),traceTab=ref('facts');
 const deskRef=ref(null);
 const review=ref(null),auditOnly=ref(true),pendingOnly=ref(true),reviewer=ref(''),notes=ref(''),confirmed=ref(false),reviewKey=ref(''),badNotes=ref(''),reviewCase=shallowRef(null),onlyFailed=ref(false),verifyBusy=ref(false),errorFilter=ref(''),reviewDS=ref('all');
 let caseToken=0,runToken=0,sampleToken=0,detailToken=0,pollTimer=0,reviewToken=0;
 const cfg=computed(()=>overview.value?.datasets.find(d=>d.dataset_id===ds.value));
 const model=computed(()=>cfg.value?.models?.[variant.value]);
 const isAudio=computed(()=>['D04','D05'].includes(ds.value));
 const info=computed(()=>pages[route.value-1]);
 const meta=computed(()=>run.value?.meta);
 const record=computed(()=>current.value?.record);
 const metrics=computed(()=>meta.value?.metrics||{});
 const scoreKeys=computed(()=>overview.value?.keys[ds.value]||[]);
 const runFiles=computed(()=>'/api/runs/'+active.value+'/files/');
 const mediaURL=computed(()=>'/api/runs/'+active.value+'/cases/'+record.value?.case_id+'/media/');
 const qualityLabels=computed(()=>cfg.value?.details.box_counts||cfg.value?.labels?.test||{});
 const matchingHistory=computed(()=>history.value.filter(t=>t.dataset_id===ds.value&&(t.status==='completed'||t.status==='partial'||t.status==='failed')&&
      (scopeFilter.value==='all'||scopeFilter.value===t.scope)));
 const splitTotal=computed(()=>overview.value?.datasets.reduce((s,d)=>s+(d.splits.test||0),0));
 const modelCount=computed(()=>new Set(overview.value?.datasets.map(d=>d.models.baseline?.model_version).filter(Boolean)).size);
 const kpis=computed(()=>[
  ['db','已接入数据集',overview.value.datasets.length,'含 1 项跨工况对照','blue'],
  ['layers',overview.value.portable?'原项目测试样本':'独立测试样本',num(splitTotal.value),overview.value.portable?'便携包仅收录候选集':'图像与音频分任务统计','teal'],
  ['clip','候选黄金集',num(overview.value.review.total),'已核验 '+overview.value.review.approved+' / '+overview.value.review.total,'amber'],
  ['box','已登记基线',modelCount.value,'D05 复用音频模型','violet']
 ]);
 const filtered=computed(()=>entries.value.filter(r=>(!search.value||[r.case_id,r.name,r.label,r.category,r.condition,r.unit,r.scenario_name].join(' ').toLowerCase().includes(search.value.toLowerCase()))&&(!scenario.value||r.scenario===scenario.value)));
 const rows=computed(()=>run.value?.rows||[]);
 const listed=computed(()=>rows.value.filter(r=>(status.value==='all'||(status.value==='bad'?r.problems.length:!r.problems.length))&&(!caseSearch.value||[r.case_id,r.category,r.condition,r.label,r.predicted].join(' ').toLowerCase().includes(caseSearch.value.toLowerCase()))&&(!problemFilter.value||r.problems.includes(problemFilter.value))));
 const errors=computed(()=>rows.value.filter(r=>r.problems.length&&(!errorFilter.value||r.problems.includes(errorFilter.value))));
 const selectedRecord=computed(()=>listed.value.findIndex(r=>r.case_id===record.value?.case_id));
 const evalBad=computed(()=>current.value?.badcase);
 const tags=computed(()=>[...new Set(entries.value.map(x=>x.scenario))].sort());
 const visibleBoxes=computed(()=>record.value?.prediction.boxes?.filter(b=>b.confidence>=record.value.prediction.threshold)||[]);
 const selCases=computed(()=>mode.value==='single'?[caseId.value]:mode.value==='batch'?(picked.value.length?picked.value:null):null);
 const previewURL=computed(()=>'/api/cases/'+ds.value+'/'+caseId.value+'/media/');
 const reviewItems=ref([]),signing=ref(false);
 const reviewList=computed(()=>reviewItems.value.filter(c=>(reviewDS.value==='all'||c.dataset_id===reviewDS.value)&&(!auditOnly.value||c.audit_sample)&&(!pendingOnly.value||!review.value?.last[c.case_id])));
 const narrowedErrors=computed(()=>errors.value.filter(r=>!caseSearch.value||r.case_id.toLowerCase().includes(caseSearch.value.toLowerCase())));
 const runsCounts=computed(()=>history.value.filter(t=>t.status==='completed').length);
 const splitName=k=>({train:'训练集',val:'验证集',test:'测试集',reserve:'隔离样本',aux:'辅助版本'})[k]||k;
 const baseRun=(d=ds.value)=>overview.value.baseline[overview.value.portable?'candidate':'test']?.[d]||overview.value.baseline.candidate?.[d];
 const seqRun=()=>overview.value.baseline.candidate?.[ds.value];
 const getRunLabel=t=>[label(t.kind),label(t.scope),t.task_id].join(' · ');
 const example=(d=ds.value,id=caseId.value,layer='thumb',scope=source.value)=>'/api/cases/'+d+'/'+id+'/media/'+layer+'?scope='+scope;
 function toast(message,type='ok'){
  const id=Date.now()+Math.random();toasts.value.push({message,id,type});setTimeout(()=>{toasts.value=toasts.value.filter(v=>v.id!==id)},4200);
 }
 function fail(e){toast(e.message||String(e),'error')}
 function resetParams(){
  for(const k in params)delete params[k];
  if(model.value) for(const k of Object.keys(model.value.limits)){params[k]=model.value.defaults[k]}
 }
 function clearFilters(){caseSearch.value='';problemFilter.value='';status.value='all';errorFilter.value='';scopeFilter.value='all'}
 const help=['1　数据集管理　切换 D01–D05，选择候选样本，查看标签、分组和检查清单。','2　算法基线配置　选择基线或对照，可调整阈值。批量模式未勾选时运行整个样本范围。','3　检测结果分析　用方向键前后切换，放大证据或查看完整 JSON。','4　评测与追溯　从错误样本回到原图、标注和日志。复算直接使用保存的预测和像素图。','第一次载入大模型和整批推理需要时间，结束前请保留服务窗口。','人工核验须由实际审核人署名。工作台仅适用于本地教学验证，不可直接用于产线放行。'].join('\n\n');
 const previewStart=ref(0),splitColors={train:'#2f71e7',val:'#17a396',test:'#8a7be2',reserve:'#e9a348',aux:'#bcc9d9'};
 const splits=computed(()=>['train','val','test','reserve','aux'].filter(k=>cfg.value?.splits[k]));
 const qualityInfo=computed(()=>{const {models,...other}=cfg.value;return other});
 const pred=computed(()=>record.value?.prediction||{}),gt=computed(()=>record.value?.ground_truth),judge=computed(()=>record.value?.assessment||{});
 const matchText=x=>({tp:'命中',confusion:'混淆',duplicate:'重复',misaligned:'偏移',background:'误检'})[x]||'—';
 const metricNote=computed(()=>({D01:'同类 IoU ≥ 0.50 一对一匹配。AP 使用完整候选排序，精确率和召回率使用当前工作阈值。',D02:'分品类宏平均，像素在 224 × 224 网格评估。AUPRO 积分至 30% 假阳性率。',D03:'以 NG 为正类。相同采集来源可能抬高结果，仍需独立批次验证。',D04:'按信噪比分组，异常为正类。相同录音的不同混音具有相关性。',D05:'冻结 D04 模型与阈值，分别统计源域和目标域。'})[ds.value]+' 缺失或无法定义的指标显示为 —。');
 const insight=computed(()=>{const m=metrics.value;
  if(ds.value==='D01'&&m.normal_images)return '正常参考板有 '+num(m.normal_with_fp)+' / '+num(m.normal_images)+' 张检出缺陷框。模板作为正常参照，仍需真实无缺陷板补测。';
  if(isAudio.value&&m.fp>0&&m.tn===0)return '此范围内的正常录音全部误报。请同时检查假阳性和漏报，并查看独立对照实验。';
  if(ds.value==='D03'&&m.n&&m.accuracy===1)return '当前样本全部判对。数据缺少实体铸件编号，无法排除同源相似性，不可据此推断现场表现。';
  return ''
 });
 const traceFacts=computed(()=>{const m=meta.value;return m?{'数据版本':m.dataset_version,'评测集':m.test_version,'算法':m.model_name,'模型版本':m.model_version,'运行框架':m.engine,'推理提交':m.git?.slice(0,12),'训练提交':m.model_train_git?.slice(0,12),'运行时间':timeText(m.started_at)}:{}});
 const exportNames={'report.html':'离线评测报告','inputs.jsonl':'实验输入','predictions.jsonl':'原始预测','metrics.json':'评测指标','badcases.jsonl':'错误样本','model.json':'模型配置','run.json':'运行元数据','run.log':'推理日志','failures.jsonl':'失败记录'};
 async function focusProblem(k){await chooseTab('bad');errorFilter.value=k}
 watch([search,scenario,ds],()=>{previewStart.value=0});
 watch([filtered,previewStart],()=>{
   const f=filtered.value.slice(previewStart.value,previewStart.value+6);
   if(route.value===1&&f.length&&caseId.value&&!f.some(x=>x.case_id===caseId.value))loadSample(f[0].case_id)
 });
 watch(narrowedErrors,list=>{if(!loading.value&&route.value===4&&tab.value==='bad'&&list.length&&!list.some(x=>x.case_id===record.value?.case_id))selectResult(list[0].case_id)});
 async function loadSample(id){
  if(!id)return;caseId.value=id;const tok=++sampleToken;
  try{const item=await request('/cases/'+ds.value+'/'+id+'?scope='+source.value);if(tok===sampleToken)sample.value=item}catch(e){fail(e)}
 }
 async function loadCases(id){
  const tok=++caseToken;sampleToken++;sample.value=null;caseId.value='';entries.value=[];search.value='';scenario.value='';picked.value=[];
  try{
    const data=await request('/cases?dataset_id='+ds.value+'&scope='+source.value);
    if(tok!==caseToken)return;
    entries.value=data.items;
    const next=data.items.find(r=>r.case_id===id)||data.items[0];
    if(next)await loadSample(next.case_id);
  }catch(e){fail(e)}
 }
 async function chooseDS(id){
  if(ds.value===id)return;loading.value=false;caseToken++;runToken++;sampleToken++;detailToken++;
  ds.value=id;variant.value='baseline';source.value='candidate';mode.value='single';file.value=null;clearFilters();resetParams();
  active.value='';run.value=null;current.value=null;tab.value='summary';checkResult.value=null;
  if(route.value<=2)await loadCases();
  else await loadRun(baseRun(),null,route.value===4);setHash();
 }
 async function changeSource(){
  file.value=null;await loadCases();
 }
 async function page(id,keep=false){
  if(!overview.value)return;
  route.value=id;window.scrollTo(0,0);
  if(id===1||id===2){
    if(loading.value){runToken++;detailToken++;loading.value=false}
    if(id===1&&source.value!=='candidate'){source.value='candidate';await loadCases()}
    if(!entries.value.length||entries.value[0].dataset_id!==ds.value)await loadCases();
    if(id===1&&caseId.value){
      const j=filtered.value.findIndex(x=>x.case_id===caseId.value);previewStart.value=Math.max(0,6*Math.floor(j/6))
    }
    if(id===2&&!keep)resetParams();
  }else{
    if(!keep){clearFilters();tab.value='summary'}
    if(!run.value||meta.value.dataset_id!==ds.value){
      await loadRun(baseRun(),null,id===4);
    }else if(id===4&&!keep&&errors.value.length&&!current.value?.badcase){await selectResult(errors.value[0].case_id)}
  }
  setHash();
 }
 function setHash(){
  const q=new URLSearchParams({p:String(route.value),d:ds.value});
  if(route.value>2&&active.value)q.set('r',active.value);
  if(route.value>2&&record.value?.case_id)q.set('c',record.value.case_id);
  if(route.value===4)q.set('tab',tab.value);
  window.history.replaceState(null,'','#'+q.toString())
 }
 async function refresh(){
  const data=await request('/overview');overview.value=data;history.value=data.runs;
 }
 async function init(){
  try{
   await refresh();
   const hash=new URLSearchParams(location.hash.slice(1)),d=hash.get('d'),id=Number(hash.get('p'))||1;
   if(overview.value.datasets.some(x=>x.dataset_id===d))ds.value=d;
   resetParams();await loadCases();
   if(id===3||id===4){
      route.value=id;tab.value=['summary','bad','trail','compare'].includes(hash.get('tab'))?hash.get('tab'):'summary';
      await loadRun(hash.get('r')||baseRun(),hash.get('c'),id===4);
   }else if(id===2)await page(2);
  }catch(e){error.value=e.message}
 }
 async function submit(){
  if(busy.value)return;
  busy.value=true;task.value=null;
  try{
    const m=model.value;
    let data;
    if(Object.keys(params).some(k=>typeof params[k]!=='number'||!Number.isFinite(params[k])))throw Error('请完整填写有效参数');
    if(mode.value==='upload'){
      if(!file.value)throw Error('请先选择本地文件');
      const body=new FormData();
      for(const [k,v] of Object.entries({dataset_id:ds.value,variant:variant.value,model_version:m.model_version,parameters:JSON.stringify(params),category:ds.value==='D02'?category.value:''}))body.append(k,v);
      body.append('file',file.value);data=await request('/upload',{method:'POST',body});
    }else{
      if(!entries.value.length)throw Error('所选范围暂无可运行样本');
      if(mode.value==='single'&&!filtered.value.length)throw Error('请先清除筛选条件或选择有效样本');
      data=await post('/tasks',{dataset_id:ds.value,variant:variant.value,model_version:m.model_version,scope:source.value,case_ids:selCases.value,parameters:{...params}});
    }
    task.value={...data,done:0};await poll(data.task_id);
  }catch(e){fail(e);busy.value=false}
 }
 async function poll(id){
  try{
   const r=await request('/tasks/'+id);task.value=r;
   if(['running','queued'].includes(r.status)){pollTimer=setTimeout(()=>poll(id),600);return}
   await refresh();busy.value=false;
   if(r.status==='failed'){toast(r.error||'任务失败，请查看运行日志','error');return}
   toast('运行完成 · 成功 '+(r.done-r.failed)+' 项，失败 '+r.failed+' 项');
   if(route.value===2&&ds.value===r.dataset_id){
     clearFilters();route.value=3;await loadRun(id);window.scrollTo(0,0);
   }
  }catch(e){busy.value=false;fail(e)}
 }
 async function openTask(id,d){
  if(ds.value!==d){ds.value=d;source.value='candidate';variant.value='baseline';entries.value=[];resetParams()}
  route.value=3;clearFilters();await loadRun(id);window.scrollTo(0,0)
 }
 async function loadRun(id,key=null,preferBad=false){
  if(!id)return;
  const tok=++runToken;detailToken++;loading.value=true;checkResult.value=null;current.value=null;run.value=null;
  try{
   const obj=await request('/runs/'+id);
   if(tok!==runToken)return;
   if(obj.meta.dataset_id!==ds.value){ds.value=obj.meta.dataset_id;source.value='candidate';variant.value='baseline';entries.value=[];resetParams()}
   active.value=id;run.value=obj;caseSearch.value='';
   if(tab.value==='compare'&&!refRun.value)tab.value='summary';problemFilter.value='';errorFilter.value='';status.value='all';
   const first=obj.rows.find(r=>r.case_id===key&&(tab.value!=='bad'||r.problems.length))||(preferBad?obj.rows.find(r=>r.problems.length):null)||obj.rows[0];
   if(first)await selectResult(first.case_id);else setHash();
  }catch(e){fail(e)}finally{if(tok===runToken)loading.value=false}
 }
 async function selectResult(id){
  if(!id)return;const tok=++detailToken;
  try{
   const obj=await request('/runs/'+active.value+'/cases/'+id);
   if(tok!==detailToken)return;
   current.value=obj;badNotes.value='';traceTab.value='facts';setHash();
   await nextTick();
   const selected=document.querySelector('.resultsList .sampleBtn.on');
   if(selected){const box=selected.parentElement;
     const top=selected.getBoundingClientRect().top-box.getBoundingClientRect().top;
     if(top<0||top+selected.offsetHeight>box.clientHeight)box.scrollTop+=top-Math.max(0,(box.clientHeight-selected.offsetHeight)/2)
   }
  }catch(e){fail(e)}
 }
 function pageCase(offset){const pos=selectedRecord.value+offset;if(listed.value[pos])selectResult(listed.value[pos].case_id)}
 async function toBad(){
   tab.value='bad';caseSearch.value='';errorFilter.value='';
   if(!evalBad.value&&errors.value.length)await selectResult(errors.value[0].case_id);
   await page(4,true);setHash()
 }
 async function chooseTab(t){
  tab.value=t;caseSearch.value='';errorFilter.value='';
  if(t==='bad'&&!evalBad.value&&errors.value.length)await selectResult(errors.value[0].case_id);
  setHash()
 }
 async function verify(){
  verifyBusy.value=true;const id=active.value;
  try{const data=await post('/runs/'+id+'/recompute',{});if(active.value===id)checkResult.value=data;
    toast(data.ok?'复算一致 · 已核对 '+data.n+' 条预测与文件哈希':'复算结果不一致',data.ok?'ok':'error')
  }catch(e){fail(e)}finally{verifyBusy.value=false}
 }
 function showText(title,content){modalTitle.value=title;modalContent.value=typeof content==='string'?content:pretty(content);modal.value='text'}
 async function showLog(id){
   try{const r=await fetch('/api/runs/'+id+'/files/run.log?inline=true');if(!r.ok)throw Error('运行日志暂不可用');showText('运行日志 · '+id,await r.text())}catch(e){fail(e)}
 }
 async function reviewStart(){
   try{const [stat,...packs]=await Promise.all([request('/review'),...overview.value.datasets.map(d=>request('/cases?dataset_id='+d.dataset_id))]);
     review.value=stat;reviewItems.value=packs.flatMap(p=>p.items);reviewDS.value='all';pendingOnly.value=true;auditOnly.value=stat.audit_checked<stat.audit_target;
     if(!stat.pending){auditOnly.value=false;pendingOnly.value=false}
     modal.value='review';await resetReview();
   }catch(e){fail(e)}
 }
 // Keep drafts associated with their original case until the reviewer explicitly discards or saves.
 function hasReviewDraft(){
   return (modal.value==='review'&&!!(notes.value||confirmed.value))||
          (modal.value==='badReview'&&!!badNotes.value)
 }
 function beforeLeave(event){
   if(!hasReviewDraft()&&!signing.value)return;
   event.preventDefault();event.returnValue=''
 }
 function mayLeave(){
   if(signing.value)return false;
   if(hasReviewDraft()&&!window.confirm('本条意见尚未保存。放弃本次填写并继续？'))return false;
   notes.value='';confirmed.value=false;badNotes.value='';
   return true
 }
 function openDesk(){
   if(!mayLeave())return;
   reviewToken++;modal.value='deskView'
 }
 function filterReview(field,e){
   const target=e.target, key=field==='ds'?'value':'checked';
   const selected={audit:auditOnly,pending:pendingOnly,ds:reviewDS}[field];
   if(!mayLeave()){target[key]=selected.value;return}
   selected.value=target[key];resetReview()
 }
 function nextQueue(){
   if(!mayLeave())return;
   reviewDS.value='all';auditOnly.value=false;pendingOnly.value=!!review.value.pending;resetReview()
 }
 function pickReview(c){
   if(c.case_id!==reviewKey.value&&mayLeave())showReview(c)
 }
 async function resetReview(){
  const c=reviewList.value[0];
  if(c)await showReview(c);
  else {reviewToken++;reviewCase.value=null;reviewKey.value=''}
 }
 async function showReview(c){
   if(!c)return;
   const tok=++reviewToken;confirmed.value=false;notes.value='';reviewKey.value='';reviewCase.value=null;
   try{const r=await request('/cases/'+c.dataset_id+'/'+c.case_id);if(tok!==reviewToken)return;
    reviewCase.value=r;reviewKey.value=c.case_id;notes.value='';confirmed.value=false
   }catch(e){fail(e)}
 }
 async function saveReview(decision){
   if(!reviewCase.value||signing.value)return;signing.value=true;
   try{
    const key=reviewKey.value;
    await post('/review/case/'+key,{reviewer:reviewer.value,notes:notes.value,decision,acknowledged:confirmed.value});
    notes.value='';confirmed.value=false;
    review.value=await request('/review');await refresh();await resetReview();toast('已记录本人核验意见');
   }catch(e){fail(e)}finally{signing.value=false}
 }
 async function publish(){
   if(!mayLeave())return;
   try{if(!window.confirm('将依据已署名的逐条审核记录发布 v1.0。发布后此版本锁定，确认继续？'))return;
    await post('/review/publish',{});review.value=await request('/review');await refresh();toast('正式 v1.0 已发布')
   }catch(e){fail(e)}
 }
 async function saveConclusion(){
   if(signing.value)return;
   signing.value=true;
   try{
    await post('/runs/'+active.value+'/cases/'+record.value.case_id+'/review',{reviewer:reviewer.value,conclusion:badNotes.value});
    badNotes.value='';await selectResult(record.value.case_id);modal.value='';toast('个人复核意见已保存')
   }catch(e){fail(e)}finally{signing.value=false}
 }
 function pickFile(event){file.value=event.target.files?.[0]||null}
 function flipPick(key){if(picked.value.includes(key))picked.value=picked.value.filter(k=>k!==key);else picked.value.push(key)}
 function close(){
   if(modal.value==='deskView'&&deskRef.value&&!deskRef.value.discard())return;
   if(!mayLeave())return;
   reviewToken++;modal.value=''
 }
 function keyPress(e){
  if(e.key==='Escape')close();
  if(modal.value||['INPUT','TEXTAREA','SELECT'].includes(e.target.tagName))return;
  if(route.value===3&&e.key==='ArrowRight')pageCase(1);
  if(route.value===3&&e.key==='ArrowLeft')pageCase(-1)
 }
 async function useSample(){
  const r=record.value;
  if(!r||r.split==='upload')return;
  variant.value=meta.value.variant||'baseline';resetParams();source.value=meta.value.scope;mode.value='single';
  for(const k in params)if(k in meta.value.parameters)params[k]=meta.value.parameters[k];
  await page(2,true);await loadCases(r.case_id);
  await nextTick();const chosen=document.querySelector('.sampleScroll .sampleBtn.on');if(chosen)chosen.scrollIntoView({block:'nearest'})
 }
 const inspectUrl=computed(()=>'/api/cases/'+reviewCase.value?.dataset_id+'/'+reviewKey.value+'/media/');
 const displayDuration=computed(()=>{if(!meta.value?.ended_at)return '—';const t=(Date.parse(meta.value.ended_at)-Date.parse(meta.value.started_at))/1000;return t===0?'<1 s':t+' s'});
 const evalOpts=computed(()=>{const m=metrics.value;
   if(m.per_class)return ['类别',m.per_class,['n_gt','ap50','precision','recall','f1']];
   if(m.by_category)return ['品类',m.by_category,['n','image_auroc','pixel_auroc','aupro']];
   if(m.by_condition)return [ds.value==='D05'?'域':'信噪比',m.by_condition,['n','auroc','auprc','f1','recall','fp','fn']];
   return null;
 });
 const refRun=computed(()=>{const m=meta.value;if(!m||m.subset||!['baseline','control','pilot'].includes(m.kind))return null;return ((m.variant||'baseline')!=='baseline'?overview.value.baseline:overview.value.controls)[m.scope]?.[ds.value]});
 const pilotRun=computed(()=>{
   const m=meta.value;
   if(!m||m.subset||!['baseline','control'].includes(m.kind))return null;
   return overview.value.pilots?.[m.scope]?.[ds.value]
 });
 const manualQuery=ref('');
 async function lookupRun(){
  const key=manualQuery.value.trim();
  if(!/^D0[1-5]-\d{6}-\d{6}-[a-f0-9]{6}$/.test(key)){toast('请粘贴完整的实验编号','error');return}
  try{const item=await request('/tasks/'+key);
   if(!['completed','partial','failed'].includes(item.status))throw Error('实验运行中，请稍后再查询');
   await openTask(key,item.dataset_id);manualQuery.value=''
  }catch(e){fail(e)}
 }
 const comparison=shallowRef(null),compareError=ref(''),changeFilter=ref('fixed'),changeSearch=ref('');
 const changeNames={fixed:'已修正',new:'新增问题',both:'均有问题',clean:'均无问题'};
 const changeRows=computed(()=>(comparison.value?.samples?.[changeFilter.value]||[]).filter(x=>x.toLowerCase().includes(changeSearch.value.toLowerCase())));
 const comparisonFmt=(k,v)=>['tp','fp','fn','tn'].includes(k)?num(v):fmt(v,4);
 function direction(f){if(!f.difference)return '';return (['fp','fn'].includes(f.key)?-f.difference:f.difference)>0?'good':'warn'}
 let compareToken=0;
 watch([active,refRun,tab,route],async()=>{
   const f=++compareToken;
   comparison.value=null;compareError.value='';
   if(route.value!==4||tab.value!=='compare'||!active.value||!refRun.value||!meta.value)return;
   const origin=(meta.value.variant||'baseline')!=='baseline'?refRun.value:active.value;
   const alt=origin===active.value?refRun.value:active.value;
   try{
    const data=await request('/runs/'+origin+'/compare/'+alt);
    if(f!==compareToken)return;
    comparison.value=data;changeSearch.value='';
    changeFilter.value=Object.keys(changeNames).find(k=>data.counts[k]>0)||'clean';
   }catch(e){if(f===compareToken)compareError.value=e.message}
 });
 async function openPair(key,k){
   const id=comparison.value[k].run_id;
   route.value=3;tab.value='summary';clearFilters();await loadRun(id,key);window.scrollTo(0,0)
 }
 function downloadComparison(){
   if(!comparison.value)return;
   const a=document.createElement('a');a.download=ds.value+'-'+meta.value.scope+'-comparison.json';
   const url=URL.createObjectURL(new Blob([pretty(comparison.value)],{type:'application/json;charset=utf-8'}));
   a.href=url;a.click();setTimeout(()=>URL.revokeObjectURL(url),3000)
 }

 const taskLabel=computed(()=>mode.value==='batch'?'批量运行 '+(picked.value.length||entries.value.length)+' 项':mode.value==='upload'?'上传并检测':'运行单样本');
 watch([mode],()=>{file.value=null});
 watch([search,scenario],()=>{if(route.value===2&&filtered.value.length&&!filtered.value.some(x=>x.case_id===caseId.value))loadSample(filtered.value[0].case_id)});
 watch([status,problemFilter,caseSearch],()=>{if(!loading.value&&route.value===3&&listed.value.length&&selectedRecord.value===-1)selectResult(listed.value[0].case_id)});
 onMounted(()=>{init();window.addEventListener('beforeunload',beforeLeave);document.addEventListener('keydown',keyPress)});
 onBeforeUnmount(()=>{window.removeEventListener('beforeunload',beforeLeave);clearTimeout(pollTimer);document.removeEventListener('keydown',keyPress)});
 return {deskRef,comparison,compareError,changeNames,changeRows,changeFilter,changeSearch,comparisonFmt,direction,openPair,downloadComparison,shortId,manualQuery,lookupRun,signing,help,previewStart,splitColors,splits,qualityInfo,pred,gt,judge,matchText,metricNote,insight,traceFacts,exportNames,focusProblem,overview,route,ds,pages,info,error,busy,modal,modalTitle,modalContent,tab,loading,toasts,params,entries,caseId,sample,mode,source,variant,file,category,search,status,scenario,picked,scopeFilter,task,history,active,run,current,checkResult,caseSearch,problemFilter,traceTab,review,auditOnly,pendingOnly,reviewer,notes,confirmed,reviewKey,badNotes,reviewCase,verifyBusy,errorFilter,reviewDS,
  cfg,model,isAudio,meta,record,metrics,scoreKeys,runFiles,mediaURL,qualityLabels,matchingHistory,splitTotal,modelCount,kpis,filtered,rows,listed,errors,selectedRecord,evalBad,tags,visibleBoxes,selCases,reviewItems,reviewList,narrowedErrors,runsCounts,splitName,baseRun,seqRun,getRunLabel,example,fail,resetParams,loadSample,loadCases,chooseDS,changeSource,page,refresh,init,submit,openTask,loadRun,selectResult,pageCase,toBad,chooseTab,verify,showText,showLog,reviewStart,filterReview,pickReview,nextQueue,openDesk,saveReview,publish,saveConclusion,pickFile,flipPick,close,useSample,inspectUrl,displayDuration,evalOpts,refRun,pilotRun,taskLabel,label,fmt,num,timeText,simple,pretty,bad,NAMES,palettes};
 }
});
app.component('review-desk',ReviewDesk);app.component('icon',Icon);app.component('vchart',Chart);app.component('wave',Wave);app.component('evidence',Evidence);
app.config.errorHandler=(err,inst,info)=>{console.error('QC UI',err,info)};
app.mount('#app');
