
/* This acceptance check intentionally issues only GETs. Human records are never written here. */
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {chromium}=require('playwright');
(async()=>{
 const url='http://127.0.0.1:'+(Number(process.env.QC_TEST_PORT)||8765)+'/';
 const out=path.resolve(process.env.QC_DESK_EVIDENCE||'reports/generated/review-desk');
 fs.mkdirSync(out,{recursive:true});
 const info=await (await fetch(url+'api/review/checklist')).json();
 const browser=await chromium.launch({headless:true,executablePath:process.env.QC_BROWSER||undefined,
    args:['--no-first-run','--disable-background-networking','--disable-sync','--mute-audio']});
 const ctx=await browser.newContext({locale:'zh-CN'});
 const log={started:new Date().toISOString(),topics:info.items.length,desktop_and_mobile:[],cases:[],writes:0,errors:[]};
 ctx.setDefaultTimeout(15000);
 ctx.on('page',p=>{p.on('pageerror',e=>log.errors.push(e.message));p.on('console',m=>{if(m.type()==='error')log.errors.push(m.text().slice(0,180))})});
 await ctx.route('**/*',r=>{
   if(!r.request().url().startsWith(url))return r.abort();
   if(r.request().method()!=='GET'){log.writes++;return r.abort()}
   return r.continue()
 });
 const page=await ctx.newPage();
 const click=name=>page.getByRole('button',{name,exact:true}).click();
 try{
  assert.equal(info.total,7);
  for(const width of [1440,1024,390]){
   await page.setViewportSize({width,height:width===1440?1010:844});
   await page.goto(url);await click('核验候选集');
   await page.locator('.reviewEvidence').waitFor();
   const stats={width,switched:0,guardedDrafts:0};
   const note=page.locator('.human textarea');
   if(await note.count()&&await page.locator('.reviewScroll button').count()>1){
     // Never submit a signature or a personal opinion to a live project.
     const name=page.locator('.reviewEvidence strong');
     const original=await name.textContent();
     const draft='未提交草稿 / browser test';
     const filter=page.locator('.reviewSelect select'),only=page.locator('.reviewSelect input').first();
     const before=await only.isChecked();
     await note.fill(draft);
     for(const act of [()=>page.locator('.reviewScroll button').nth(1).click(),
        ()=>filter.selectOption('D03'),()=>only.click(),()=>click('AI 产物与案例复核'),
        ()=>page.keyboard.press('Escape')]){
       let prompt='';
       page.once('dialog',async d=>{prompt=d.message();await d.dismiss()});
       await act();assert.match(prompt,/尚未保存/);
       assert.equal(await name.textContent(),original);assert.equal(await note.inputValue(),draft);
       assert.equal(await only.isChecked(),before);assert.equal(await filter.inputValue(),'all');
       stats.guardedDrafts++;
     }
     page.once('dialog',async d=>{await d.accept()});
     await page.locator('.reviewScroll button').nth(1).click();
     await page.waitForFunction(id=>{const t=document.querySelector('.reviewEvidence strong');return t&&t.textContent!==id},original);
     assert.equal(await note.inputValue(),'');
     assert.ok(await page.getByRole('button',{name:'核验通过',exact:true}).isDisabled());
     assert.equal(await page.locator('.human input[type=checkbox]').isChecked(),false);
     stats.discarded=true;
   }
   await click('AI 产物与案例复核');
   await page.locator('.deskGrid article').waitFor();
   for(let i=0;i<info.total;i++){
     const record=info.items[i];
     await page.locator('.deskGrid .deskNav button').nth(i).click();
     assert.ok((await page.locator('.deskGrid article h3').textContent()).includes(record.topic));
     assert.ok(await page.getByRole('button',{name:'复核通过',exact:true}).isDisabled());
     assert.ok(await page.getByRole('button',{name:'记录退回',exact:true}).isDisabled());
     if(record.block)assert.ok((await page.locator('.deskBlock').first().textContent()).includes(record.block));
     const title=page.locator('.deskNav button').nth(i).locator('span');
     assert.ok(await title.isVisible());
     const color=await title.evaluate(el=>getComputedStyle(el).color);
     assert.notEqual(color,'rgb(199, 215, 237)');
     stats.switched++;
   }
   await page.locator('.deskGrid .deskNav button').first().click();
   const overflow=async()=>await page.evaluate(()=>[document.documentElement,...document.querySelectorAll('.dialog,.desk,.deskGrid,.deskTools,.deskExamples')].filter(n=>n.clientWidth&&n.scrollWidth>n.clientWidth+3).map(n=>n.className+' '+n.clientWidth+' / '+n.scrollWidth));
   stats.layout=await overflow();
   await page.mouse.move(2,2);await page.waitForTimeout(240);
   if(!info.events)await page.screenshot({path:path.join(out,'controls-'+width+'.png')});
   assert.deepEqual(stats.layout,[]);
   await click('错误案例');
   await page.locator('.deskExamples').waitFor();
   const links=await page.locator('.deskCase a').evaluateAll(els=>els.map(x=>x.href));
   assert.equal(links.length,info.examples.length);
   assert.deepEqual(await overflow(),[]);
   stats.caseLinks=links.length;
   await page.mouse.move(2,2);await page.waitForTimeout(240);
   if(!info.examples.some(r=>r.count))await page.screenshot({path:path.join(out,'case-links-'+width+'.png')});
   log.desktop_and_mobile.push(stats);
   console.log(width,stats);
   await click('返回候选核验');
   await page.locator('.reviewEvidence').waitFor();
   await page.keyboard.press('Escape');
   if(width===1440){
    const other=await ctx.newPage();
    for(const [i,dest] of links.entries()){
      const row=info.examples[i];
      await other.goto(dest);
      await other.reload({waitUntil:'domcontentloaded'});
      await other.locator('.explain').waitFor();
      await other.waitForFunction(key=>document.querySelector('.badScroll .on')?.dataset.case===key,row.case);
      assert.equal(await other.locator('#runChoice').inputValue(),row.run);
      log.cases.push({case:row.case,run:row.run,number:row.number,exact:true});
      console.log(row.number,row.case);
      await other.goto('about:blank');
    }
    await other.close();
   }
  }
  assert.deepEqual(log.errors,[]);assert.equal(log.writes,0);log.passed=true;
 }finally{
  log.end=new Date().toISOString();
  fs.writeFileSync(path.join(out,'result.json'),JSON.stringify(log,null,2)+'\n');
  await browser.close();
 }
})().catch(e=>{console.error(e);process.exitCode=1});
