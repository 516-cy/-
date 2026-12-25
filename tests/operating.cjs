
/* Inspect the offline sensitivity chart and assert every group can be replayed. */
const {chromium}=require('playwright');
const path=require('node:path');
const {pathToFileURL,fileURLToPath}=require('node:url');
const fs=require('node:fs');
const assert=require('node:assert/strict');
(async()=>{
 const root=path.resolve(process.argv[2]||'reports/generated/operating');
 const data=JSON.parse(fs.readFileSync(path.join(root,'series.json'),'utf8'));
 const browser=await chromium.launch({headless:true,executablePath:process.env.QC_BROWSER||undefined,
       args:['--no-first-run','--disable-background-networking','--disable-sync']});
 const page=await browser.newPage({locale:'zh-CN'});
 const rec={started:new Date().toISOString(),browser:browser.version(),issues:[],breakpoints:[],series:data.length};
 page.on('pageerror',err=>rec.issues.push(err.message));
 try{
  for(const [width,height] of [[1440,960],[390,844]]){
   await page.setViewportSize({width,height});
   await page.goto(pathToFileURL(path.join(root,'index.html')).href);
   await page.waitForSelector('#chart circle',{timeout:5000});
   await page.locator('#half').click();
   await page.screenshot({path:path.join(root,'view-'+width+'.png'),fullPage:true});
   const pos=await page.locator('#chart').boundingBox();
   await page.mouse.click(pos.x+pos.width*.335,pos.y+pos.height*.6);
   assert.ok(Math.abs(Number(await page.locator('#value').textContent())-.28)<=.02);
   await page.locator('#level').press('Home');
   assert.equal(await page.locator('#value').textContent(),'0.00');
   await page.locator('#level').press('End');
   assert.equal(await page.locator('#value').textContent(),'1.00');
   const visits=await page.evaluate(()=>{
     const select=(name,value)=>{const el=document.getElementById(name);el.value=value;el.dispatchEvent(new Event('change'))};
     const text=name=>document.getElementById(name).textContent;
     const num=name=>Number(text(name).replaceAll(',',''));
     return records.map(r=>{
      select('task',r.dataset+'/'+r.scope);select('variant',r.variant);select('group',r.condition);
      const before=Number(text('value'));
      document.getElementById('half').click();
      const result={source:text('run'),fp:num('fp'),fn:num('fn'),f1:text('f1'),value:Number(text('value')),
           link:document.getElementById('raw').href,horizontal:document.documentElement.scrollWidth-innerWidth,before};
      document.getElementById('reset').click();
      return {...result,after:Number(text('value')),original:num('fp')};
     });
   });
   assert.equal(visits.length,data.length);
   for(const [i,obj] of visits.entries()){
    const v=data[i],a=v.values[v.half_index],b=v.values[v.default_index];
    assert.equal(obj.horizontal,0);assert.equal(obj.fp,a.alarm);assert.equal(obj.fn,a.fn);
    assert.equal(obj.source,v.run_id);assert.equal(obj.original,b.alarm);assert.equal(obj.value,.5);
    assert.equal(obj.before,obj.after);assert.ok(Math.abs(obj.before-v.default_threshold)<.000006);
    assert.ok(fs.existsSync(fileURLToPath(obj.link)));
   }
   rec.breakpoints.push({width,height,views:visits.length,controls:true,links:true,matching_counts:true});
  }
  assert.deepEqual(rec.issues,[]);rec.passed=true;
 }finally{
  rec.finished=new Date().toISOString();
  fs.writeFileSync(path.join(root,'browser.json'),JSON.stringify(rec,null,2)+'\n');
  await browser.close();
 }
 console.log(JSON.stringify(rec));
})().catch(err=>{console.error(err);process.exitCode=1});
