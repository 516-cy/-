/* Recorded locally, against the real backend. No response interception or fabricated sign-offs.
   Node and Playwright only. The only added DOM element is a visible pointer. Captions run on a separate canvas. */
const {chromium}=require('playwright');
const path=require('node:path'),fs=require('node:fs'),assert=require('node:assert/strict');
const {performance}=require('node:perf_hooks');
const out=path.resolve(process.argv[2]),fast=process.argv.includes('--test'),web='http://127.0.0.1:'+(Number(process.env.QC_TEST_PORT)||8765)+'/';
if(fs.existsSync(out)) throw Error('Use a new folder');
fs.mkdirSync(path.join(out,'frames'),{recursive:true});
fs.mkdirSync(path.join(out,'captions'));
const evidence=path.join(out,'evidence');fs.mkdirSync(evidence);
const data={started_at:new Date().toISOString(),viewport:[1920,972],actions:[],captions:[],failed:[],runs:[],downloads:[],notes:'真实浏览器操作录制。只添加可见鼠标和独立的中文字幕栏。无外部服务。'};
const wait=ms=>new Promise(resolve=>setTimeout(resolve,ms));
let t0,stop=false,capture,frames=[],current=0;
const stamp=()=>(performance.now()-t0)/1000;
const vtime=t=>(new Date(Math.round(t*1000))).toISOString().slice(11,23);
async function go(){
 const browser=await chromium.launch({headless:true,executablePath:process.env.QC_BROWSER||undefined,args:['--no-first-run','--disable-background-networking','--disable-component-update','--disable-sync','--mute-audio','--disable-default-apps','--hide-scrollbars']});
 const p=await browser.newPage({viewport:{width:1920,height:972},acceptDownloads:true,locale:'zh-CN'});
 p.setDefaultTimeout(26000);
 p.on('pageerror',e=>data.failed.push('script '+e.message));
 p.on('request',r=>{if(!r.url().startsWith(web)&&!r.url().startsWith('data:'))data.failed.push('nonlocal request '+r.url().slice(0,150))});
 p.on('response',r=>{if(!r.ok()&&r.status()!==304)data.failed.push('HTTP '+r.status()+' '+r.url().slice(-80))});
 p.on('console',msg=>{if(msg.type()==='error')data.failed.push('console '+msg.location().url+' '+msg.text().slice(0,160))});
 await p.addInitScript(()=>{
  document.addEventListener('DOMContentLoaded',()=>{
   const el=document.createElement('div');
   el.id='rec-pointer';
   el.style.cssText='position:fixed;left:0;top:0;z-index:999999;pointer-events:none;width:30px;height:30px;border:2px solid #fff;background:#0a62d4b5;border-radius:80%;box-shadow:0 1px 7px #123a6a9c,0 0 0 7px #26b1f03b;transform:translate(-200px,-200px);display:flex;align-items:center;justify-content:center;';
   el.innerHTML='<i style="width:6px;height:6px;background:white;border-radius:50%"></i>';
   document.body.appendChild(el);
   window.addEventListener('pointermove',e=>{el.style.transform='translate('+(e.clientX-15)+'px,'+(e.clientY-15)+'px)'},{capture:true});
   window.addEventListener('pointerdown',()=>el.animate([{background:'#fd9912',boxShadow:'0 0 0 8px #ffac32b0'},{background:'#0a62d4b5',boxShadow:'0 0 0 29px #ffac3200'}],{duration:510}),{capture:true});
  });
 });
 const capt=await browser.newPage({viewport:{width:1920,height:108},locale:'zh-CN'});
 await capt.setContent('<!doctype html><meta charset=utf-8><style>*{box-sizing:border-box}body{margin:0;display:flex;align-items:center;padding:0 58px;gap:30px;font:500 33px "Microsoft YaHei";color:white;background:#0b203e;width:1920px;height:108px;white-space:nowrap}b{color:#65e0ca;font-size:29px;font-weight:700;width:246px}span{font-weight:600;letter-spacing:.25px}i{width:2px;background:#436080;height:40px}small{margin-left:auto;color:#a1b9d6;font:600 24px "Microsoft YaHei";letter-spacing:1px}</style><b></b><i></i><span></span><small></small>');
 const moveTo=async(loc,tag)=>{
   const node=loc.first(); await node.waitFor({state:'visible'});
   const rect0=await node.boundingBox();if(!rect0)throw Error('missing '+tag);
   if(rect0.y<0||rect0.y+rect0.height>970){await node.scrollIntoViewIfNeeded();await wait(150)}
   const rect=await node.boundingBox();
   await p.mouse.move(rect.x+Math.min(rect.width*.5,200),rect.y+rect.height*.5,{steps:fast?3:14});
   await wait(fast?35:240);
   return node;
 };
 const click=async(name,byRole=false)=>{
   const loc=byRole?p.getByRole('button',{name,exact:true}):p.locator(name);
   const node=await moveTo(loc,name);
   await node.click({delay:fast?10:120});
   data.actions.push({time:stamp(),action:'click',value:name});
   await wait(fast?90:340);
 };
 const btn=n=>click(n,true);
 const nav=n=>click('nav [data-page="'+n+'"]');
 const ds=async d=>{await click('[data-id="'+d+'"]');await wait(fast?140:360)};
 const tab=key=>click('[data-tab="'+key+'"]');
 const point=async css=>{await moveTo(p.locator(css).first(),css);await wait(fast?45:380)};
 const search=async(name,txt)=>{
   const n=await moveTo(p.getByLabel(name,{exact:true}),name);
   await n.click();await n.fill('');await n.pressSequentially(txt,{delay:fast?1:56});
   data.actions.push({time:stamp(),action:'search',name,txt});await wait(fast?250:625);
 };
 const get=async suffix=>{const res=await p.request.get(web+'api/'+suffix);assert.equal(res.status(),200);return await res.json()};
 const ensureRun=async key=>p.waitForFunction(k=>document.querySelector('#runChoice')?.value===k,key);
 const hold=async ms=>{
  if(fast){await wait(Math.min(500,ms/8));if(current)await p.screenshot({path:path.join(out,'check-'+String(current).padStart(2,'0')+'.png')});return}
  await wait(ms);
 };
 const cue=async (section,label,duration=0)=>{
   const chapter=['','数据集管理','算法基线配置','检测结果分析','评测与追溯'][section];
   if(!fast&&current){
      const previous=data.captions.at(-1);
      const needed=Math.max(3.5,Math.min(6.4,previous.label.length/7.1));
      const missing=previous.start_s+needed-stamp();
      if(missing>0)await wait(1000*missing);
   }
   const line={seq:++current,start_s:current>1?stamp():0,section,chapter,label};
   data.captions.push(line);
   console.log(vtime(line.start_s),line.seq,label);
   const filename=String(current).padStart(3,'0')+'.png';
   const w=await capt.evaluate(({section,chapter,label})=>{
     document.querySelector('b').textContent='0'+section+'　'+chapter;
     const el=document.querySelector('span');el.textContent=label;
     document.querySelector('small').textContent='工单 02　/　MVP 验证';
     return document.body.scrollWidth;
   },{section,chapter,label});
   if(w>1920)throw Error('caption overflow '+label);
   await capt.screenshot({path:path.join(out,'captions',filename)});
   if(duration)await hold(duration);
 };
 const infer=async (d,n=1)=>{
   const resp=p.waitForResponse(r=>r.request().method()==='POST'&&r.url()===web+'api/tasks');
   await click('#submit');
   const r=await resp;assert.equal(r.status(),202);
   const task=await r.json();assert.equal(task.requested,n);
   await p.waitForFunction(k=>document.querySelector('#runChoice')?.value===k,task.task_id,{timeout:100000});
   await p.locator('.resultsGrid .outcome').waitFor();
   const record=await get('runs/'+task.task_id);
   const m=record.meta;assert.equal(m.succeeded,n);assert.equal(m.status,'completed');assert.equal(m.dataset_id,d);
   const sample=await get('runs/'+task.task_id+'/cases/'+record.rows[0].case_id);
   data.runs.push({run_id:task.task_id,dataset:d,scope:m.scope,n,model_version:m.model_version,sample:sample.record.case_id,
     prediction:sample.record.prediction.label,score:sample.record.prediction.score,input_hash:m.input_hash,prediction_hash:m.prediction_hash,metrics_hash:m.metrics_hash});
   return sample.record;
 };
 const selectFrozen=async (id,scope='test')=>{
   await ds(id);
   await ensureRun(overview.baseline[scope][id]);await p.locator('.scorecard').first().waitFor();
 };
 const summary=async()=>{await btn('查看评测');await p.locator('.scorecard').first().waitFor()};
 const config=async d=>{await nav(2);await ds(d);await p.locator('.sampleBtn[data-case^="'+d+'"]').first().waitFor()};
 const replay=async()=>{
   await btn('复算指标');
   await p.getByRole('button',{name:'复算一致',exact:true}).waitFor({timeout:90000});
   await hold(2300);
 };
 const cdp=await p.context().newCDPSession(p);
 let moving=false,snapping=false;
 const navigate=async(fn)=>{
   moving=true;
   while(snapping)await wait(15);
   try{await fn();await p.evaluate(()=>new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(()=>done()))));await wait(115)}
   finally{moving=false}
 };
 const grab=async()=>{
   while(!stop){
     if(moving){await wait(10);continue}
     const i=frames.length,time=stamp();
     const file='frames/f'+String(i).padStart(6,'0')+'.jpg';
     snapping=true;
     try{
       const shot=await cdp.send('Page.captureScreenshot',{format:'jpeg',quality:92,fromSurface:true,captureBeyondViewport:false,optimizeForSpeed:true});
       await fs.promises.writeFile(path.join(out,file),Buffer.from(shot.data,'base64'));
       frames.push({file,time});
     }catch(e){
       if(!/Unable to capture screenshot|Target navigated/.test(String(e)))throw e;
       data.actions.push({time,action:'next paint'});
       if(frames.length>0&&time-frames.at(-1).time>1.6)throw e;
       await wait(85);
     }finally{snapping=false}
     await wait(Math.max(4,77-(stamp()-time)*1000));
   }
 };
 let overview;
 try{
  await p.goto(web,{waitUntil:'networkidle'});
  overview=await get('overview');assert.equal(overview.portable,false);assert.equal(overview.golden.total,570);
  data.frozen=overview.baseline;data.controls=overview.controls;data.pilots=overview.pilots;
  data.browser=browser.version();data.git=(await get('health')).git;
  await p.locator('.preview button').first().waitFor();await p.bringToFront();await wait(340);
  t0=performance.now();
  await cue(1,'工业产品智能质检工作台　从原始样本到评测报告');
  if(!fast||process.argv.includes("--capture"))capture=grab().catch(e=>{data.failed.push("capture "+e.message)});
  await hold(3900);
  await cue(1,'五个数据集共留出 4,880 条测试记录，570 条候选来自同一留出范围。');
  await ds('D02');await hold(1900);await ds('D03');await hold(1900);
  await cue(1,'铸件按标签和相似度检查数据，水泵按机组划分训练与测试。');
  await ds('D04');await hold(2850);await ds('D05');await hold(2300);
  await cue(1,'D05 复用 D04 冻结权重，分别比较来源域与目标域。',2600);
  await cue(1,'按主场景预选 116 条待抽检。正式发布前需要逐条人工核验真值。');
  await btn('核验候选集');await p.locator('.reviewGrid .human').waitFor();await hold(4500);
  await cue(1,'复核人可分项记录 AI 产物的检查依据、修改内容和结论。');
  await btn('AI 产物与案例复核');await p.locator('.deskGrid article').waitFor();await hold(2350);
  await btn('错误案例');await p.locator('.deskCase a').first().waitFor();await hold(2150);
  await p.keyboard.press('Escape');await ds('D01');await hold(750);
  await cue(2,'选择 PCB 检测模型，核对 640 像素输入、置信度和抑制阈值。');
  await nav(2);await p.locator('#submit').waitFor();await hold(2450);await btn('模型详情');await hold(2600);
  await p.keyboard.press('Escape');await hold(450);
  await cue(2,'从候选集选取一张缺陷板，提交单样本推理。',1100);
  const pcb=await infer('D01');assert.equal(pcb.case_id,'D01_TEST_12000001_test');
  assert.equal(pcb.prediction.detections,15);
  await cue(3,'虚线是真值，实线是预测。该板命中 8 框，误检 7 框，漏检 1 框。');
  await hold(2500);await click('.evTools label:nth-of-type(2)');await hold(1500);await click('.evTools label:nth-of-type(2)');await hold(1500);
  await cue(3,'结构化记录保留原始路径、标签、预测结果和版本号。');
  await btn('结构化输出');await hold(3100);await p.keyboard.press('Escape');await hold(500);
  await cue(2,'换到 MVTec AD，按编号找一张瓶口污染图。');
  await config('D02');await search('查找样本','contamination_018');await hold(1300);
  const bottle=await infer('D02');assert.equal(bottle.case_id,'D02_TEST_bottle_test_contamination_018');
  await cue(3,'先看模型的热图，再对照标注人员提供的真值掩膜。',2100);
  await btn('真值掩膜');await hold(2400);
  await cue(3,'模型检出了污染，但热区过宽。8,736 个预测像素中仅 354 个落在真值内。');
  await btn('误定位');await hold(3400);await btn('查看归因');await p.locator('.explain').waitFor();await hold(3200);
  await cue(2,'用同一铸件分类模型，分别运行真实 NG 和 OK 样本。');
  await config('D03');await hold(1500);
  const ng=await infer('D03');assert.equal(ng.prediction.label,'NG');
  await cue(3,'这件铸件判为 NG。分类结果只能说明类别，不能给出缺陷位置。',3400);
  await config('D03');await search('查找样本','cast_ok_0_1002');await hold(950);
  const ok=await infer('D03');assert.equal(ok.prediction.label,'OK');
  await cue(3,'另一件判为 OK。右侧给出两类分数与实际标签。',3600);
  await cue(2,'选择 MIMII Pump。模型从 10 秒水泵录音计算 Log-Mel 特征。');
  await config('D04');await hold(1550);
  const audio=await infer('D04');
  await p.waitForFunction(()=>document.querySelector('audio')?.duration===10);
  await cue(3,'波形、频谱和异常分数对应同一段原始录音。演示视频已静音。');
  await p.evaluate(()=>{const a=document.querySelector('audio');a.muted=true;return a.play()});
  await hold(3800);await p.evaluate(()=>document.querySelector('audio').pause());
  await cue(2,'回到 D01 选择批量测试。未勾选单项时运行全部 120 条候选。');
  await config('D01');await click('[data-mode="batch"]');await hold(2200);
  await cue(2,'提交任务后，服务逐条验证输入，保存预测、失败清单和运行日志。');
  const batch=await infer('D01',120);const rid=data.runs.at(-1).run_id;await hold(1200);
  await cue(4,'查看本次 120 条结果。候选集成绩与 664 张独立测试图分开记录。');
  await summary();await hold(2700);
  await cue(4,'从原始预测文件复算，校验清单摘要和四项检测指标。');
  await replay();
  await cue(4,'点击导出并核对报告中的真实实验编号。');
  const download=p.waitForEvent('download');await click('.actions a[download]');
  const dl=await download;const report=path.join(evidence,'batch-report.html');await dl.saveAs(report);
  assert.ok(fs.readFileSync(report,'utf8').includes(rid));
  data.downloads.push({filename:dl.suggestedFilename(),run_id:rid,verified:true});
  await hold(650);
  await navigate(()=>p.goto(web+'api/runs/'+rid+'/files/report.html?inline=true',{waitUntil:'domcontentloaded'}));
  await p.waitForFunction(id=>document.body.innerText.includes(id),rid);await hold(3800);
  await navigate(()=>p.goBack({waitUntil:'domcontentloaded'}));await ensureRun(rid);
  await cue(4,'白盒追溯把模型、数据、提交、运行参数和原始证据关联到实验编号。');
  await tab('trail');await p.locator('.traceBody').first().waitFor();await hold(3900);
  await cue(4,'切到独立测试。D03 排除更多相似开发图后重训，同一测试集漏放 1 件。');
  await selectFrozen('D03');await hold(1550);await btn('补充实验');await ensureRun(overview.pilots.test.D03);
  await hold(1700);await tab('bad');await p.locator('.explain').waitFor();await hold(3500);
  await cue(4,'D04 主模型把 288 条正常录音全报成异常，召回率 1 掩盖了误报。');
  await selectFrozen('D04');await hold(4150);
  await cue(4,'频带归一化对照降低误报，也漏掉部分异常。按噪声档检查代价。');
  await btn('看对照实验');await ensureRun(overview.controls.test.D04);await hold(3400);
  await tab('compare');await p.locator('.changeRow').first().waitFor();await hold(3700);
  if(overview.baseline.extended?.D04){
    await cue(4,'扩展实验覆盖同一留出机组的 3,414 条三档混音，包含原测试录音。');
    await btn('扩展实测');await ensureRun(overview.baseline.extended.D04);await tab('summary');await hold(3150);
  }
  await cue(4,'D05 用相同权重跨域测试。总体结果和单个工况的变化方向可能不同。');
  await selectFrozen('D05');await hold(3950);
  await cue(4,'回到首轮误报。TC09 正常参考板被标出 7 个缺陷框。');
  await selectFrozen('D01');await tab('bad');await p.locator('.explain').waitFor();
  await search('筛选错误编号','12000001_temp');
  await p.waitForFunction(()=>document.querySelector('.badScroll .on')?.dataset.case==='D01_TEST_12000001_temp');await hold(3900);
  await cue(4,'原始证据、技术假设和人工复核分别保存。保留失败样本供后续回归。');
  await btn('记录人工复核意见');await hold(2400);await p.keyboard.press('Escape');await hold(1800);
  await cue(4,'26 条用例均已执行。24 条通过，主基线在 TC09 和 TC14 上误报。');
  await tab('summary');await hold(4700);
  await cue(4,'工程可本地运行。正式黄金集仍需人工签核，现阶段不能用于产线放行。',5600);
  assert.deepEqual(data.failed,[]);
  data.success=true;
 }catch(e){data.success=false;data.failure=String(e);await p.screenshot({path:path.join(out,'debug.png')});throw e}
 finally{
  stop=true;
  if(capture){await capture;if(!frames.length||data.failed.length){data.success=false;process.exitCode=1}}
  data.duration_s=stamp();data.frames=frames.length;data.finished_at=new Date().toISOString();
  frames.forEach((f,i)=>{if(!i)f.time=0});
  function concat(rows){
   return 'ffconcat version 1.0\n'+rows.map((r,i)=>"file '"+r.file+"'\nduration "+Math.max(.04,(rows[i+1]?.time??data.duration_s)-r.time).toFixed(5)+'\n').join('')+"file '"+rows.at(-1).file+"'\n";
  }
  if(frames.length) {
    const gaps=frames.map((r,i)=>(frames[i+1]?.time??data.duration_s)-r.time).sort((a,b)=>a-b);
    data.frame_step_s={median:gaps[Math.floor(.5*gaps.length)],p95:gaps[Math.floor(.95*gaps.length)],longest:gaps[gaps.length-1]};
    if(gaps.at(-1)>2.0){data.failed.push('capture gap '+gaps.at(-1));data.success=false;process.exitCode=1}
  }
  if(frames.length)fs.writeFileSync(path.join(out,'screen.ffconcat'),concat(frames));
  fs.writeFileSync(path.join(out,'rail.ffconcat'),concat(data.captions.map(c=>({file:'captions/'+String(c.seq).padStart(3,'0')+'.png',time:c.start_s}))));
  fs.writeFileSync(path.join(evidence,'recording.json'),JSON.stringify(data,null,2));
  fs.writeFileSync(path.join(evidence,'chapters.vtt'),'WEBVTT\n\n'+data.captions.map((c,i)=>vtime(c.start_s)+' --> '+vtime(data.captions[i+1]?.start_s??data.duration_s)+'\n'+c.label+'\n').join('\n'));
  console.log('elapsed',data.duration_s,'s',frames.length,'frames');await browser.close();
 }
}
go().catch(e=>{console.error(e);process.exitCode=1});
