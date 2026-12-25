
/* Check all static case pages, supporting files, audio and SVG plots with Chromium. */
const {chromium}=require('playwright');
const {pathToFileURL,fileURLToPath}=require('node:url');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');

(async()=>{
 const root=path.resolve(process.argv[2]||'badcases');
 const out=path.resolve(process.env.QC_BOOK_EVIDENCE||'reports/generated/casebook');
 fs.mkdirSync(out,{recursive:true});
 const cases=JSON.parse(fs.readFileSync(path.join(root,'examples.json'),'utf8'));
 const pages=['index.html',...cases.map(r=>r.path)];
 const browser=await chromium.launch({executablePath:process.env.QC_BROWSER||undefined,headless:true,
   args:['--no-first-run','--disable-background-networking','--disable-sync','--mute-audio']});
 const page=await browser.newPage({locale:'zh-CN'});
 let summary={started_at:new Date().toISOString(),errors:[],checks:[],browser:browser.version()};
 page.on('pageerror',e=>summary.errors.push(e.message));
 page.on('console',m=>{if(m.type()==='error')summary.errors.push(m.text().slice(0,200))});
 try{
  for (const width of [1280,390]){
   await page.setViewportSize({width,height:width===1280?1000:844});
   for(const rel of pages){
    await page.goto(pathToFileURL(path.join(root,rel)).href);
    const record=await page.evaluate(async()=>{
     for (const img of document.images)await img.decode();
     const clips=[...document.querySelectorAll('audio')];
     await Promise.all(clips.map(v=>new Promise((ok,no)=>{
       v.onloadedmetadata=()=>ok();v.onerror=()=>no(new Error('invalid audio'));v.load()
     })));
     return {heading:document.querySelector('h1').textContent,
        links:[...document.querySelectorAll('a')].map(x=>x.href),
        duration:clips.map(a=>a.duration),images:document.images.length,overflow:document.documentElement.scrollWidth-innerWidth};
    });
    assert.ok(record.duration.every(d=>Math.abs(d-10)<1e-3));
    for(const u of record.links){
      assert.ok(u.startsWith('file:'));
      const f=fileURLToPath(u);
      assert.ok(f.startsWith(root+path.sep)&&fs.statSync(f).isFile());
    }
    if(width===1280 && (rel==='index.html'||['01','04','06','09','10'].includes(rel.slice(0,2)))){
      await page.screenshot({path:path.join(out,rel==='index.html'?'00-index.png':rel.slice(0,6)+'.png'),fullPage:true});
    }
    assert.ok(record.overflow<=1,rel+' at '+width+' has overflow '+record.overflow);
    summary.checks.push({...record,width,rel,links:record.links.length});
   }
  }
  assert.deepEqual(summary.errors,[]);
  summary.ok=true;console.log('PASS',summary.checks.length,'pages / sizes',summary.checks.reduce((s,k)=>s+k.links,0),'links');
 } finally{
  summary.ended_at=new Date().toISOString();
  fs.writeFileSync(path.join(out,'checks.json'),JSON.stringify(summary,null,2));
  await browser.close();
 }
})().catch(e=>{console.error(e);process.exitCode=1})
