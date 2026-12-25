/* Run with Node + Playwright against a local copy. Creates real interactive experiments. */
const {chromium} = require('playwright');
const path = require('node:path');
const fs = require('node:fs');
const assert = require('node:assert/strict');
const url = 'http://127.0.0.1:'+(Number(process.env.QC_TEST_PORT)||8765)+'/';
const out=path.resolve(process.env.QC_EVIDENCE||'reports/generated/browser');
fs.mkdirSync(out,{recursive:true});
const results={started_at:new Date().toISOString(),checks:[],tasks:[],errors:[],screens:[]};
function note(text){results.checks.push(text);console.log('PASS',text)}
(async()=>{
  const browser = await chromium.launch({headless:true,executablePath:process.env.QC_BROWSER||undefined,
    args:['--no-first-run','--disable-background-networking','--disable-sync','--disable-component-update','--mute-audio']});
  results.browser=browser.version();
  const page=await browser.newPage({viewport:{width:1440,height:1050},locale:'zh-CN',acceptDownloads:true});
  page.setDefaultTimeout(20000);
  const get=async u=>{const r=await page.request.get(url+'api/'+u);assert.equal(r.status(),200);return r.json()};
  page.on('pageerror',e=>results.errors.push('script '+e.message));
  page.on('console',m=>{if(m.type()==='error')results.errors.push(m.text().slice(0,300))});
  page.on('response',r=>{if(!r.ok()&&r.status()!==304)results.errors.push(r.status()+' '+r.url().slice(-125))});
  page.on('request',r=>{if(!r.url().startsWith(url)&&!r.url().startsWith('data:'))results.errors.push('unexpected request '+r.url().slice(0,100))});
  const click=async css=>page.locator(css).first().click();
  const nav=async n=>click('nav [data-page="'+n+'"]');
  const choose=async id=>click('[data-id="'+id+'"]');
  const button=async name=>page.getByRole('button',{name,exact:true}).first().click();
  const hasText=async (selector,needle)=>page.waitForFunction(({selector,needle})=>document.querySelector(selector)?.textContent.includes(needle),{selector,needle});
  const stable=async()=>{
    await page.waitForTimeout(220);
    await page.evaluate(()=>Promise.all([...document.images].map(img=>img.decode().catch(()=>{}))));
    await page.waitForTimeout(80);
    assert.deepEqual(await page.evaluate(()=>[...document.images].filter(img=>img.complete&&!img.naturalWidth).map(img=>img.alt)),[]);
    assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),true);
  };
  const shot=async name=>{
    await stable();await page.locator('.toasts > div').first().waitFor({state:'hidden'});await page.evaluate(()=>window.scrollTo(0,0));
    await page.screenshot({path:path.join(out,name+'.png'),animations:'disabled'});
    results.screens.push(name+'.png');
  };
  const go=async (ds,mode='single',input=null)=>{
    await nav(2);await choose(ds);
    await page.locator('.sampleScroll .sampleBtn[data-case^="'+ds+'"]').first().waitFor();
    await click('[data-mode="'+mode+'"]');
    if(mode==='batch'){
      await page.locator('.sampleScroll .sampleBtn').nth(0).click();
      await page.locator('.sampleScroll .sampleBtn').nth(1).click();
      assert.equal(await page.locator('.sampleScroll input:checked').count(),2);
    }
    if(mode==='upload'){
      await page.locator('input[type=file]').setInputFiles(input);
      if(ds==='D02')await page.locator('.settings select').last().selectOption('bottle');
    }
    const posting=page.waitForResponse(r=>r.request().method()==='POST'&&r.url()===url+'api/'+(mode==='upload'?'upload':'tasks'));
    await click('#submit');const req=await posting;assert.equal(req.status(),202);
    const job=await req.json();assert.ok(job.task_id.startsWith(ds+'-'));
    await page.waitForFunction(id=>document.querySelector('#runChoice')?.value===id,job.task_id,{timeout:90000});
    await page.locator('.resultsGrid .outcome').waitFor();
    const run=await get('runs/'+job.task_id);
    assert.equal(run.meta.status,'completed');
    assert.equal(run.meta.succeeded,mode==='batch'?2:1);
    const item=await get('runs/'+job.task_id+'/cases/'+run.rows[0].case_id);
    const r=item.record;
    assert.equal(r.model_version,run.meta.model_version);
    assert.equal(r.prediction.label,run.rows[0].predicted);
    assert.ok(Number.isFinite(r.prediction.score));
    if(mode==='upload'){assert.equal(r.ground_truth,null);assert.equal(run.meta.metrics.n,0)}
    await button('结构化输出');
    const visible=JSON.parse(await page.locator('.dialog.text pre').textContent());
    assert.equal(visible.case_id,r.case_id);assert.equal(visible.prediction.score,r.prediction.score);
    await page.keyboard.press('Escape');await stable();
    results.tasks.push({id:job.task_id,dataset:ds,mode,n:run.meta.succeeded,first:r.case_id,model:r.model_version,prediction:r.prediction.label,score:r.prediction.score});
    note(ds+' '+mode+' 预测 JSON、任务编号、模型版本与接口一致');
    return r;
  };
  try{
    await page.goto(url,{waitUntil:'networkidle'});const meta=await get('overview');
    assert.equal(meta.datasets.length,5);assert.equal(meta.golden.total,570);
    results.portable=meta.portable;
    await page.locator('.preview button').first().waitFor();
    await shot('01-data');note('五数据集与 570 条候选记录可读');
    for(const d of meta.datasets){
      await choose(d.dataset_id);await hasText('.dataPanel .phead',d.version);
      await page.locator('.preview button').first().waitFor();
      await button('查看检查报告');const q=JSON.parse(await page.locator('.dialog.text pre').textContent());
      assert.equal(q.dataset_id,d.dataset_id);assert.equal(q.cross_split_groups,0);assert.equal(q.cross_split_exact,0);await page.keyboard.press('Escape');
    }
    note('所有数据版本、质量清单与跨集检查可见');
    await button('核验候选集');await page.locator('.reviewGrid .human').waitFor();
    assert.equal(await page.getByRole('button',{name:'核验通过',exact:true}).isDisabled(),true);
    await shot('02-review');
    const pack=page.waitForEvent('download');
    await page.getByRole('link',{name:'核验留档'}).click();
    const evidence=await pack;
    assert.equal(evidence.suggestedFilename(),'review-evidence.zip');
    assert.equal(await evidence.failure(),null);
    await evidence.delete();note('核验留档支持本地下载，测试副本未保留人员信息');
    if(!meta.review.published)assert.equal(await page.getByRole('button',{name:'发布 v1.0',exact:true}).isDisabled(),meta.review.approved!==meta.review.total);
    await page.locator('.reviewSelect select').selectOption('D02');await hasText('.reviewEvidence strong','D02');
    await page.locator('.reviewSelect select').selectOption('D04');await hasText('.reviewEvidence strong','D04');
    await page.keyboard.press('Escape');note('核验列表可筛选，未签名时不能提交');
    await choose('D01');await nav(2);await page.locator('.sampleView').waitFor();
    await shot('03-config');const pcb=await go('D01');
    const board=page.locator('.pcb svg');const n=await board.locator('g').count();
    assert.ok(n>1);await page.locator('.evTools input').last().uncheck();
    assert.ok(await board.locator('g').count()<n);await page.locator('.evTools input').last().check();
    await shot('04-pcb');await click('.evTools button.icononly');await page.locator('.zoom .pcb').waitFor();await page.keyboard.press('Escape');
    note('PCB 预测框可切换与放大');
    const bottle=await go('D02');await shot('05-heat');
    for(const name of ['真值掩膜','误定位','原图','热力图','热图叠加']){await button(name);await stable()}
    note('MVTec 原图、真值掩膜、热图和误定位层加载成功');
    const cast=await go('D03');await shot('06-cast');
    assert.equal(await page.locator('.probBars svg').count(),1);
    const pump=await go('D04');await shot('07-pump');
    await page.waitForFunction(()=>document.querySelector('audio')?.duration===10);
    assert.ok(await page.evaluate(()=>{const c=document.querySelector('canvas');return c.getContext('2d').getImageData(0,0,c.width,c.height).data.some(x=>x>0)}));
    note('录音可解码为 10 秒，波形和频谱已绘制');
    await go('D05');await go('D01','batch');await button('查看评测');
    await button('复算指标');await page.getByRole('button',{name:'复算一致',exact:true}).waitFor();
    const dl=page.waitForEvent('download');await page.locator('.actions a[download]').click();
    const downloaded=await dl;await downloaded.saveAs(path.join(out,'exported.html'));
    assert.ok(fs.readFileSync(path.join(out,'exported.html'),'utf8').includes(results.tasks.at(-1).id));
    note('实际两项批处理后复算通过，下载的报告含本次编号');
    for(const r of [pcb,bottle,cast,pump]){
      const bytes=await (await page.request.get(url+'api/cases/'+r.dataset_id+'/'+r.case_id+'/media/original')).body();
      const name=path.basename(r.input_path);
      await go(r.dataset_id,'upload',{name,mimeType:name.endsWith('.wav')?'audio/wav':name.endsWith('.png')?'image/png':'image/jpeg',buffer:bytes});
    }
    await nav(4);await choose('D01');await page.locator('.scorecard').first().waitFor();await shot('08-metrics');
    await click('[data-tab="bad"]');await page.locator('.explain').waitFor();
    await click('[data-tab="trail"]');await page.locator('.traceBody code').first().waitFor();await shot('09-trace');
    await choose('D02');await page.locator('.scorecard').first().waitFor();
    await click('[data-tab="bad"]');await page.locator('.analysis').waitFor();
    await page.locator('.resultsList select').selectOption('定位不准');await hasText('.explain','定位不准');
    await button('误定位');await shot('10-localization');
    const nonFirst=page.locator('.badScroll [data-case]').nth(1);
    const caseKey=await nonFirst.getAttribute('data-case');
    await nonFirst.click();
    await page.waitForFunction(k=>location.hash.includes('c='+k)&&document.querySelector('.badScroll .on')?.dataset.case===k,caseKey);
    assert.notEqual(caseKey,await page.locator('.badScroll [data-case]').first().getAttribute('data-case'));
    await page.reload({waitUntil:'networkidle'});await page.locator('.explain').waitFor();
    assert.equal(await page.locator('.resultsList .on').getAttribute('data-case'),caseKey);
    note('错误筛选与定位图层可恢复，非首项的带样本编号深链接可重载');
    await choose('D03');await page.locator('.scorecard').first().waitFor();await button('看对照实验');
    await click('[data-tab="bad"]');await page.locator('.explain').waitFor();await shot('11-cast-control');
    await button('记录人工复核意见');
    assert.equal(await page.getByRole('button',{name:'保存复核意见',exact:true}).isDisabled(),true);await page.keyboard.press('Escape');
    await choose('D04');await page.locator('.scorecard').first().waitFor();await button('看对照实验');await page.waitForFunction(()=>document.querySelector('#runChoice').selectedOptions[0].innerText.includes('对照'));
    await shot('12-control');await choose('D05');await page.locator('.scorecard').first().waitFor();await shot('13-due');
    note('对照版本、人工复核门槛和分工况指标可查');
    const scope=meta.portable?'candidate':'test';
    if(meta.portable){assert.equal(meta.baseline.test,undefined);assert.equal(meta.controls.test,undefined)}
    for(const id of ['D01','D02','D03','D04','D05']){
      await choose(id);
      const a=meta.baseline[scope][id],b=meta.controls[scope][id];
      const report=await get('runs/'+a+'/compare/'+b);
      await page.waitForFunction(k=>document.querySelector('#runChoice')?.value===k,a);
      await click('[data-tab="compare"]');
      await page.locator('.changeRow').first().waitFor();
      const ns=(await page.locator('.compareChips strong').allTextContents()).map(x=>Number(x.replaceAll(',','')));
      assert.deepEqual(ns,['fixed','new','both','clean'].map(k=>report.counts[k]));
      assert.equal(ns.reduce((x,y)=>x+y,0),report.n);
      if(id==='D02'||id==='D04')await shot(id==='D02'?'14-paired-vision':'15-paired-audio');
      const index=ns[1]?1:ns.findIndex(n=>n>0);
      await page.locator('.compareChips button').nth(index).click();
      const key=await page.locator('.changeRow span').first().getAttribute('title');
      assert.ok(report.samples[['fixed','new','both','clean'][index]].includes(key));
      for(const [action,run] of [['看对照',b],['看原基线',a]]){
        await button(action);
        await page.waitForFunction(({key,run})=>document.querySelector('#runChoice')?.value===run&&document.querySelector('.resultScroll .on')?.dataset.case===key,{key,run});
      }
      await button('查看评测');await page.locator('.scorecard').first().waitFor();
      note(id+' 样本配对数与 API 一致，两次查看均保持样本编号 '+key);
    }
    for(const [id,key] of Object.entries(meta.pilots?.[scope]||{})){
      await choose(id);
      await page.waitForFunction(k=>document.querySelector('#runChoice')?.value===k,meta.baseline[scope][id]);
      await button('补充实验');
      await page.waitForFunction(k=>document.querySelector('#runChoice')?.value===k,key);
      await click('[data-tab="compare"]');await page.locator('.changeRow').first().waitFor();
      const comp=await get('runs/'+meta.baseline[scope][id]+'/compare/'+key);
      const ns=(await page.locator('.compareChips strong').allTextContents()).map(x=>Number(x.replaceAll(',','')));
      assert.deepEqual(ns,['fixed','new','both','clean'].map(k=>comp.counts[k]));
      if(id==='D01')await shot('17-pcb-pilot');
      await button('看原基线');
      await page.waitForFunction(k=>document.querySelector('#runChoice')?.value===k,meta.baseline[scope][id]);
      note(id+' 补充实验与主基线同组比较，支持返回原实验');
    }
    if(meta.baseline.extended?.D04){
      await choose('D04');await button('扩展实测');
      await page.waitForFunction(k=>document.querySelector('#runChoice')?.value===k,meta.baseline.extended.D04);
      await shot('16-extended');await click('[data-tab="compare"]');
      await page.locator('.changeRow').first().waitFor();
      const sum=(await page.locator('.compareChips strong').allTextContents()).reduce((x,y)=>x+Number(y.replaceAll(',','')),0);
      assert.equal(sum,3414);note('全机组扩展可切换，配对覆盖全部 3414 条');
    }
    for(const width of [1280,390]){
      await page.setViewportSize({width,height:width===390?844:800});
      for(const n of [1,2,3,4]){await nav(n);await stable()}
      note('宽度 '+width+' px 下四页无全页横向溢出');
    }
    assert.equal((await get('overview')).review.approved,meta.review.approved);
    assert.deepEqual(results.errors,[]);
    note('没有脚本异常、HTTP 失败或第三方请求，未写入人员核验记录');
    results.success=true;
  }catch(e){results.success=false;results.failure=String(e);await page.screenshot({path:path.join(out,'debug.png')});throw e}
  finally{results.ended_at=new Date().toISOString();fs.writeFileSync(path.join(out,'browser.json'),JSON.stringify(results,null,2));await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
