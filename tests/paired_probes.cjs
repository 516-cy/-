/* Local static viewer audit. Validate each selection against the published group table. */
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {pathToFileURL,fileURLToPath}=require('node:url');
const {chromium}=require('playwright');
(async()=>{
 const folder=path.resolve(process.argv[2]||'reports/generated/paired_probes');
 const out=path.resolve(process.argv[3]||path.join(folder,'browser'));
 fs.mkdirSync(out,{recursive:true});
 const log={started:new Date().toISOString(),errors:[],images:[],records:0,views:[],links:0,boxes:0};
 const browser=await chromium.launch({headless:true,executablePath:process.env.QC_BROWSER||undefined,
    args:['--no-first-run','--disable-background-networking','--disable-sync','--mute-audio']});
 try{
   const p=await browser.newPage({locale:'zh-CN',viewport:{width:1440,height:1000}});
   p.setDefaultTimeout(10000);
   p.on('pageerror',e=>log.errors.push(e.message));
   p.on('console',m=>{if(m.type()==='error')log.errors.push(m.text().slice(0,100))});
   p.on('requestfailed',r=>log.errors.push('asset '+path.basename(r.url())));
   await p.route(/^https?:/,r=>r.abort());
   await p.goto(pathToFileURL(path.join(folder,'index.html')).href);
   await p.waitForSelector('#detections tr');
   const shots=async name=>p.screenshot({path:path.join(out,name+'.png')});
   await shots('pair');
   const dims=await p.evaluate(()=>Promise.all(['ref','test'].map(key=>new Promise((resolve,reject)=>{
      const im=new Image();im.onload=()=>resolve([im.naturalWidth,im.naturalHeight]);im.onerror=reject;
      im.src=document.querySelector('#'+key+' image').getAttribute('href')
   }))));
   assert.deepEqual(dims,[[640,640],[640,640]]);log.images=dims;
   const group=JSON.parse(fs.readFileSync(path.join(folder,'summary.json'),'utf8'));
   const versions=['baseline','control','pilot'];
   for (const [i,v] of versions.entries()){
     await p.locator('#boardModel button').nth(i).click();
     const rows=p.locator('#detections tr');
     assert.equal(await rows.count(),[7,2,2][i]);
     for(let j=0;j<await rows.count();j++){
       await rows.nth(j).getByRole('button').click();
       assert.equal(await rows.nth(j).getAttribute('class'),'active');
       assert.ok((await p.locator('#boxResult').innerText()).startsWith('框 '+(j+1)+'　'));
       log.boxes++;
     }
     assert.equal(await p.locator('#groups tr').count(),5);
     await p.locator('#zoom').check();await p.locator('#truth').uncheck();await p.locator('#other').uncheck();
     assert.equal(await p.locator('#test rect').count(),1);
     await p.locator('#truth').check();await p.locator('#other').check();
     if(i===0){await p.locator('#board').evaluate(a=>a.scrollIntoView());await shots('detail')}
     await p.locator('#zoom').uncheck();
     await p.locator('#soundModel button').nth(i).click();
     for(const [k,m] of ['original','0.50'].entries()){
       await p.locator('#mode button').nth(k).click();
       for(const s of ['extended','test']){
         await p.locator('#scope').selectOption(s);
         for(const c of ['all','6 dB','0 dB','-6 dB']){
           await p.locator('#condition').selectOption(c);
           const rows=await p.locator('#channels tr').evaluateAll(a=>a.map(r=>[...r.cells].map(x=>x.textContent)));
           const expected=group.channels.filter(r=>r.variant===v&&r.mode===m&&r.scope===s&&r.condition===c);
           assert.equal(rows.length,9);
           assert.equal(expected.length,9);
           rows.forEach((row,j)=>{
             assert.equal(row[1],expected[j].auroc.toFixed(4));assert.equal(row[2],expected[j].auprc.toFixed(4));
             assert.equal(Number(row[3]),expected[j].fp);assert.equal(Number(row[4]),expected[j].fn);
             assert.equal(Number(row[6]),expected[j].different_from_first);log.records++;
           });
           if(v==='control'&&m==='original'&&s==='extended'&&c==='all'){
             await p.locator('#sound').evaluate(a=>a.scrollIntoView());await shots('channels');
           }
         }
       }
     }
     for(const url of await p.locator('a').evaluateAll(a=>a.map(e=>e.href))){
       assert.ok(fs.existsSync(fileURLToPath(url)),'absent link: '+path.basename(url));log.links++;
     }
   }
   for(const w of [1440,1024,390]){
     await p.setViewportSize({width:w,height:880});
     const content=await p.evaluate(()=>document.documentElement.scrollWidth);
     assert.equal(content,w);log.views.push({width:w,content});
     if(w===390){await p.locator('#sound').evaluate(a=>a.scrollIntoView());await shots('mobile')}
   }
   assert.deepEqual(log.errors,[]);log.success=true;
 }finally{
   await browser.close();log.ended=new Date().toISOString();
   fs.writeFileSync(path.join(out,'result.json'),JSON.stringify(log,null,2));
   console.log(log);
 }
})().catch(e=>{console.error(e);process.exitCode=1});
