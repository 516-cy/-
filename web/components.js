const {createApp,ref,computed,reactive,watch,nextTick,onMounted,onBeforeUnmount,shallowRef}=Vue;
const paths={
 db:'M4 6v12c0 5 16 5 16 0V6M4 6c0-5 16-5 16 0S4 11 4 6m0 6c0 5 16 5 16 0',
 settings:'M4 7h6m4 0h6M4 17h10m4 0h2M10 4v6h4V4zM14 14v6h4v-6z',
 scan:'M8 3H3v5m13-5h5v5M3 16v5h5m8 0h5v-5M3 12h18M8 8h8v8H8z',
 chart:'M4 4v16h16M8 15v-4m5 4V6m5 9V9', arrow:'M4 12h16m-6-6 6 6-6 6',
 next:'m9 5 7 7-7 7',prev:'m15 5-7 7 7 7',down:'m5 9 7 7 7-7',up:'m5 15 7-7 7 7',
 check:'m5 12 4 4 10-10',close:'M6 6l12 12M6 18 18 6',folder:'M3 6h7l2 2h9v11H3zM3 9h18',
 audio:'M3 10v4m4-8v12m5-15v18m5-14v10m4-7v4',
 image:'M3 4h18v16H3zM3 17l5-5 4 4 3-3 6 6M15 8a1.4 1.4 0 1 0 2.8 0A1.4 1.4 0 0 0 15 8',
 clip:'M9 5H6a2 2 0 0 0-2 2v12c0 1.1.9 2 2 2h12c1.1 0 2-.9 2-2V7a2 2 0 0 0-2-2h-3M9 3h6v4H9zM8 14l3 3 5-6',
 play:'M7 4v16l13-8z',download:'M12 3v12m-5-5 5 5 5-5M4 16v4h16v-4',
 upload:'M12 16V4m-5 5 5-5 5 5M4 16v4h16v-4',
 file:'M5 3h9l5 5v13H5zM14 3v6h5M9 13h6m-6 4h6',
 time:'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M12 7v5l3 2',
 box:'M12 3 3 8v9l9 5 9-5V8zM3 8l9 5 9-5m-9 5v9M8 5l9 5',
 search:'M17 10.5a6.5 6.5 0 1 1-13 0 6.5 6.5 0 1 1 13 0M15 15l5 5',
 code:'M8 6l-6 6 6 6m8-12 6 6-6 6M14 3l-4 18',zoom:'M4 9V4h5m6 0h5v5m0 6v5h-5M4 15v5h5',
 dots:'M5 12h.1m6.9 0h.1m6.9 0h.1',alert:'m12 3 10 18H2zM12 9v5m0 3v.2',
 info:'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M12 11v5m0-9v.2',
 reload:'M20 4v6h-6M4 20v-6h6M20 10a8.4 8.4 0 0 0-15-3M4 14a8.4 8.4 0 0 0 15 3',
 layers:'M12 2 2 7l10 5 10-5zM2 12l10 5 10-5M2 17l10 5 10-5',
 history:'M3 5v5h5M3 10a9 9 0 1 1 1 7m8-10v6l4 2',copy:'M8 8h12v13H8zM4 16H3V3h12v1',
 flag:'M5 21V4m0 0c5-5 10 5 15 0v10c-5 5-10-5-15 0',
 bolt:'M13 2 4 14h7l-1 8 10-13h-8z',
};
const Icon={props:{name:String,size:{default:18}},template:'<svg class="ico" :width="size" :height="size" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path :d="d"/></svg>',computed:{d(){return paths[this.name]||paths.info}}};
const CN={pilot:'补充实验',extended:'全部 id_06',normal:'正常',abnormal:'异常',anomaly:'异常',defect:'缺陷',train:'训练',val:'验证',test:'独立测试',reserve:'隔离',aux:'仅盘点',candidate:'候选黄金集',formal:'正式黄金集',upload:'现场上传',completed:'已完成',failed:'失败',partial:'部分失败',queued:'排队中',running:'运行中',baseline:'基线',control:'对照',interactive:'交互任务',easy:'简单',medium:'中等',hard:'困难',confidence:'置信度阈值',nms_iou:'NMS 重叠阈值',threshold:'判定阈值',image_scale:'图像阈值倍率',pixel_scale:'像素阈值倍率',open:'开路',short:'短路',mousebite:'鼠咬',spur:'毛刺',copper:'多铜','pin-hole':'针孔'};
const NAMES={D01:'PCB 六类缺陷检测',D02:'表面异常定位',D03:'铸件外观分类',D04:'水泵声音异常检测',D05:'跨工况迁移对照'};
const label=x=>CN[x]||x||'—';
const fmt=(x,n=4)=>x===undefined||x===null?'—':Number(x).toFixed(n);
const num=x=>x==null?'—':Number(x).toLocaleString('en-US');
const timeText=x=>x?x.slice(0,19).replace('T',' '):'—';
const shortId=x=>simple(x).replace(/^(-?\d+dB)_id_(\d+)_(abnormal|normal)_0*(\d{4})$/,(_,snr,unit,l,i)=>snr+' · '+unit+' · '+(l==='abnormal'?'异常':'正常')+' '+i).replace(/^(S\d+)_(source|target)_(abnormal|normal)_(\d+)$/,(_,unit,d,l,i)=>unit+' '+(d==='source'?'源':'目标')+' '+(l==='abnormal'?'异常':'正常')+' '+i);
const simple=x=>x?.replace(/^D0\d_TEST_/,'').replace(/^test_(NG|OK)_/,'').replace(/_test_/,' / ').replace(/^section_0/,'S0')||'—';
const pretty=x=>JSON.stringify(x,null,2);
const bad=x=>['defect','anomaly','abnormal','NG'].includes(x);
async function request(path,options={}){
  const response=await fetch('/api'+path,options);
  if(!response.ok){const err=await response.json().catch(()=>({}));throw new Error(err.detail||('服务异常 '+response.status));}
  return response.json();
}
const post=(path,body)=>request(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
const seriesColors=['#2667df','#18a59c','#efa444','#7b74d9','#4ca8d9','#e57265'];
const Chart={
 props:['mode','values','colors','heading'],
 template:'<div class="vchart" ref="chartEl"></div>',
 setup(props){
  const chartEl=ref(null);let chart,observer;
  function draw(){
   if(!chart)return;
   const entries=Object.entries(props.values||{}),keys=entries.map(t=>t[0]),vals=entries.map(t=>t[1]);
   const base={animation:false,color:props.colors||seriesColors, textStyle:{fontFamily:'Microsoft YaHei, sans-serif',color:'#60748c',fontSize:12},
      tooltip:{trigger:'item',confine:true,backgroundColor:'#14263d',borderWidth:0,textStyle:{color:'#fff',fontSize:12}}};
   if(props.mode==='donut'){
    const sum=vals.reduce((s,x)=>s+x,0);
    chart.setOption({...base,series:[{type:'pie',radius:['62%','86%'],center:['50%','50%'],startAngle:100,
    label:{show:false},itemStyle:{borderColor:'white',borderWidth:2,borderRadius:3},
    data:entries.map(([name,value])=>({name:label(name),value}))}],
    title:{text:num(sum),subtext:props.heading||'标签',left:'center',top:'33%',itemGap:3,textStyle:{color:'#172b47',fontFamily:'Arial',fontSize:21,fontWeight:700},subtextStyle:{color:'#74869e',fontSize:11}}},true);
   }else{
    chart.setOption({...base,grid:{left:5,right:49,top:8,bottom:8,containLabel:true},
       xAxis:{type:'value',min:0,max:1,show:false},yAxis:{type:'category',inverse:true,data:keys.map(label),axisTick:{show:false},axisLine:{show:false},axisLabel:{color:'#476179',fontSize:12}},
       series:[{type:'bar',data:vals,showBackground:true,backgroundStyle:{color:'#edf2f8',borderRadius:4},itemStyle:{color:'#3378e6',borderRadius:4},barMaxWidth:12,label:{show:true,position:'right',formatter:v=>fmt(v.value,3),color:'#213552'}}]},true);
   }
  }
  onMounted(()=>{chart=echarts.init(chartEl.value,null,{renderer:'svg'});observer=new ResizeObserver(()=>chart?.resize());observer.observe(chartEl.value);draw()});
  watch(()=>[props.mode,props.values,props.heading],draw,{deep:true});
  onBeforeUnmount(()=>{observer?.disconnect();chart?.dispose();chart=null});
  return {chartEl};
 }
};
const Wave={
 props:['src','compact'],template:'<div class="wave" :class="{compact}"><canvas ref="canvas"></canvas><div v-if="!compact" class="times"><span v-for="n in 6">{{(n-1)*2}} s</span></div></div>',
 setup(props){
  let points=[],observer,seq=0;
  const canvas=ref(null);
  function draw(){
   const c=canvas.value;if(!c)return;
   const w=c.width=Math.max(50,c.clientWidth*2),h=c.height=Math.max(40,c.clientHeight*2);
   const ctx=c.getContext('2d');ctx.clearRect(0,0,w,h);if(!points.length)return;
   const max=Math.max(.00001,...points.flat().map(Math.abs));
   ctx.strokeStyle='#d8e4f2';ctx.lineWidth=1;
   ctx.beginPath();for(let i=0;i<=10;i++){const x=w*i/10;ctx.moveTo(x,0);ctx.lineTo(x,h)}ctx.moveTo(0,h/2);ctx.lineTo(w,h/2);ctx.stroke();
   ctx.strokeStyle='#2568d7';ctx.lineWidth=Math.max(w/points.length,1.4);
   ctx.beginPath();points.forEach(([a,b],i)=>{const x=(i+.5)*w/points.length;ctx.moveTo(x,h*(.5-.45*a/max));ctx.lineTo(x,h*(.5-.45*b/max))});ctx.stroke();
  }
  async function load(){const k=++seq;points=[];draw();try{const r=await fetch(props.src);if(!r.ok)return;const obj=await r.json();if(seq===k){points=obj.points;draw()}}catch{}}
  onMounted(()=>{observer=new ResizeObserver(draw);observer.observe(canvas.value);load()});
  watch(()=>props.src,load);onBeforeUnmount(()=>observer?.disconnect());return {canvas}
 }
};
const Evidence={
 props:['row','base','large','review'],components:{Icon,Wave},emits:['zoom'],
 setup(props){
  const layer=ref('overlay'),showGT=ref(true),showPred=ref(true);
  const y=computed(()=>props.row?.ground_truth),p=computed(()=>props.row?.prediction);
  const boxes=computed(()=>p.value?.boxes?.filter(b=>b.confidence>=p.value.threshold)||[]);
  const panes=computed(()=>{const t=[['original','原图']];if(p.value)t.push(['overlay','热图叠加'],['heat','热力图']);if(y.value)t.push(['mask','真值掩膜']);if(p.value&&y.value)t.push(['errors','误定位']);return t});
  const reset=()=>{layer.value=p.value?'overlay':y.value?.mask_path?'mask':'original';showGT.value=true;showPred.value=true};
  watch(()=>props.row?.case_id,reset,{immediate:true});
  const aspect=computed(()=>{const a=(p.value?.width||640)/(p.value?.height||640);return {aspectRatio:String(a),width:'min(100%, '+(props.large?(props.review?'45vh':'72vh'):'41vh')+' * '+a+')',height:'auto'}});
  return {p,y,boxes,layer,panes,showGT,showPred,label,fmt,aspect};
 },
 template:'<div class="evidence" :class="{large}">'+
 '<template v-if="row.dataset_id===\'D01\'"><div class="evTools"><label v-if="y"><input type="checkbox" v-model="showGT"> <i class="line green"></i> 真值 {{y.boxes.length}}</label><label v-if="p"><input type="checkbox" v-model="showPred"> <i class="line gold"></i> 预测 {{boxes.length}}</label><button class="link icononly" v-if="!large" @click="$emit(\'zoom\')" title="放大证据"><icon name="zoom" /></button></div>'+
 '<div class="boardstage"><div class="picwrap pcb" :style="aspect"><img :src="base+\'original\'" alt="原始电路板"><svg :viewBox="\'0 0 \'+(p?.width||640)+\' \'+(p?.height||640)" preserveAspectRatio="none"><g v-if="y&&showGT"><rect v-for="b in y.boxes" :x="b.bbox[0]" :y="b.bbox[1]" :width="b.bbox[2]-b.bbox[0]" :height="b.bbox[3]-b.bbox[1]" fill="none" stroke="#00f0a6" stroke-width="3.8" stroke-dasharray="8 4"><title>{{label(b.class)}} · GT</title></rect></g><g v-if="p&&showPred" v-for="(b,i) in boxes"><rect :x="b.bbox[0]" :y="b.bbox[1]" :width="b.bbox[2]-b.bbox[0]" :height="b.bbox[3]-b.bbox[1]" fill="#ffb83216" stroke="#ffba35" stroke-width="2.6"><title>{{label(b.class)}} · {{fmt(b.confidence,3)}}</title></rect><rect :x="b.bbox[0]" :y="Math.max(0,b.bbox[1]-19)" width="22" height="19" rx="2" fill="#ffba35"/><text :x="b.bbox[0]+11" :y="Math.max(15,b.bbox[1]-4)" font-size="15" fill="#102038" text-anchor="middle" font-weight="bold">{{i+1}}</text></g></svg></div></div></template>'+
 '<template v-else-if="row.dataset_id===\'D02\'"><div class="evTools"><div class="segments small"><button v-for="a in panes" :class="{on:layer===a[0]}" @click="layer=a[0]">{{a[1]}}</button></div><button v-if="!large" class="link icononly" title="放大证据" @click="$emit(\'zoom\')"><icon name="zoom"/></button></div><div class="boardstage pair"><figure><img :src="base+\'original\'" alt="MVTec 原图"><figcaption>原始图像</figcaption></figure><figure><img :src="base+layer" alt="分析图层"><figcaption>{{panes.find(a=>a[0]===layer)?.[1]}}</figcaption></figure></div><div class="legendbox" v-if="layer===\'errors\'"><span><i style="background:#19c99d"></i>命中</span><span><i style="background:#f9a139"></i>误检</span><span><i style="background:#f24a60"></i>漏检</span></div><div v-else-if="p&&[\'overlay\',\'heat\'].includes(layer)" class="legendbox">低 <i class="ramp"></i> 高　像素阈值 {{fmt(p.pixel_threshold)}}</div></template>'+
 '<template v-else-if="row.dataset_id===\'D03\'"><div class="evTools"><span>原始铸件图像</span><button v-if="!large" class="link icononly" title="放大证据" @click="$emit(\'zoom\')"><icon name="zoom"/></button></div><div class="boardstage"><img class="onlypic" :src="base+\'original\'" alt="铸件原图"></div></template>'+
 '<template v-else><div class="evTools"><span>首声道波形 · 峰值归一显示</span><button v-if="!large" class="link icononly" title="放大证据" @click="$emit(\'zoom\')"><icon name="zoom"/></button></div><wave :src="base+\'waveform\'"/><div class="evTools"><span>Log-Mel 频谱 · 64 带</span><span class="quiet">−85 <i class="ramp"></i> −25 dB</span></div><div class="spec"><div><span>8 kHz</span><span>0 Hz</span></div><img :src="base+\'mel\'" alt="实测梅尔频谱"></div><audio controls preload="metadata" :src="base+\'audio\'" :key="base"></audio></template></div>'
};
