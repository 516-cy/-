
/* Local review desk. Names and evidence paths are not stored until an explicit submit. */
const ReviewDesk={
 emits:['candidate'],
 setup(_,ctx){
   const checklist=ref(null),selected=ref('AI01'),page=ref('ai'),saving=ref(false),notice=ref(''),error=ref('');
   const labels={approved:'已通过',returned:'已退回',pending:'未复核',recheck:'需重核'};
   const blank=()=>({reviewer:'',notes:'',evidence:'',prior:'',updated:'',modified:'',acknowledged:false});
   const vote=reactive(blank());
   const item=computed(()=>checklist.value?.items.find(o=>o.topic===selected.value));
   const ready=computed(()=>!!vote.reviewer&&!!vote.evidence&&!!vote.notes&&!!vote.modified&&vote.acknowledged
     &&(vote.modified==='no'||(!!vote.prior&&!!vote.updated))&&!saving.value);
   const touched=computed(()=>!!(vote.notes||vote.evidence||vote.modified||vote.prior||vote.updated||vote.acknowledged));
   const caseLink=r=>'/#'+new URLSearchParams({p:'4',d:r.dataset,r:r.run,c:r.case,tab:'bad'}).toString();
   async function load(){
     error.value='';
     try{checklist.value=await request('/review/checklist')}catch(e){error.value=e.message||String(e)}
   }
   function discard(){
     return !saving.value&&(!touched.value||window.confirm('本项还有未提交的复核内容，确定放弃？'))
   }
   function choose(id){
     if(id===selected.value||!discard())return;
     Object.assign(vote,blank());selected.value=id;notice.value='';error.value='';
   }
   function back(){if(discard())ctx.emit('candidate')}
   async function save(decision){
     if(!ready.value||(item.value.block&&decision==='approved'))return;
     saving.value=true;notice.value='';error.value='';
     const mod=vote.modified==='yes';
     try{
       const body={...vote,decision,modified:mod,prior:mod?vote.prior:'',updated:mod?vote.updated:''};
       const result=await post('/review/checklist/'+selected.value,body);
       Object.assign(vote,blank());notice.value='已追加 '+result.topic+' 的复核记录，序号 '+result.seq+'。';
       await load();
     }catch(e){error.value=e.message||String(e)}finally{saving.value=false}
   }
   function leaving(e){if(touched.value){e.preventDefault();e.returnValue=''}}
   onMounted(()=>{load();window.addEventListener('beforeunload',leaving)});
   onBeforeUnmount(()=>window.removeEventListener('beforeunload',leaving));
   ctx.expose({discard});
   return {item,checklist,vote,labels,ready,saving,selected,notice,error,page,caseLink,timeText,choose,back,save,load}
 },
 template:`
 <section class="desk">
   <div class="deskTools">
    <div class="row"><button :class="{primary:page==='ai'}" :disabled="saving" @click="page='ai'">AI 产物</button>
     <button :class="{primary:page==='bc'}" :disabled="saving" @click="page='bc';load()">错误案例</button>
     <button @click="back" :disabled="saving">返回候选核验</button>
    </div><div class="row"><button @click="load" :disabled="saving">刷新进度</button><a href="/api/review/archive.zip" title="含个人记录，请仅在内部保存">下载复核留档</a></div>
   </div>
   <div v-if="error" role="alert" class="deskMsg err">{{error}}</div>
   <div v-if="notice" role="status" class="deskMsg">{{notice}}</div>
   <div v-if="!checklist&&!error" class="empty">正在读取本机复核记录…</div>
   <template v-if="checklist&&item">
    <div v-show="page==='ai'" class="deskGrid">
     <div role="navigation" class="deskNav" aria-label="人工复核主题">
      <h3>已通过 {{checklist.approved}} / {{checklist.total}} 项</h3>
      <button v-for="r in checklist.items" :key="r.topic" :disabled="saving" :aria-pressed="selected===r.topic" :class="{on:r.topic===selected}" @click="choose(r.topic)">
        <span><small>{{r.topic}}</small>{{r.title}}</span><em :class="r.status">{{labels[r.status]}}</em>
      </button>
      <p>抽检已核验 {{checklist.candidate.audit_checked}} / {{checklist.candidate.audit_target}}<br>真值已通过 {{checklist.candidate.approved}} / {{checklist.candidate.total}}</p>
     </div>
     <article :key="item.topic">
      <h3>{{item.topic}}　{{item.title}}</h3>
      <p>{{item.instructions}}</p>
      <div class="deskSource">{{item.source}}</div>
      <div v-if="item.block" class="deskBlock">{{item.block}}。本项仍可记录退回意见。</div>
      <div v-if="item.status==='recheck'" class="deskBlock">代码版本、候选或相关核验记录发生变化，请核对后重新提交。</div>
      <details v-if="item.history.length" class="deskPrior">
       <summary>查看 {{item.history.length}} 条历史记录</summary>
       <div v-for="r in item.history.slice().reverse()" :key="r.seq" class="prior">
        <b>{{labels[r.decision]}} · {{r.reviewer}}</b>　{{timeText(r.at)}} <small>{{r.git_revision.slice(0,12)}}</small>
        <p>{{r.notes}}</p><small>证据　{{r.evidence}}</small>
        <p v-if="r.modified">修改前　{{r.prior}}<br>修改后　{{r.updated}}</p>
       </div>
      </details>
      <div class="deskInputs">
       <label class="field">复核人<input v-model.trim="vote.reviewer" maxlength="80" placeholder="本人姓名或工号"></label>
       <label class="field">人工修改情况<select v-model="vote.modified"><option disabled value="">请选择</option><option value="no">未修改</option><option value="yes">已修改</option></select></label>
       <label v-if="vote.modified==='yes'" class="field">修改前<textarea v-model.trim="vote.prior" rows="2" maxlength="1500"></textarea></label>
       <label v-if="vote.modified==='yes'" class="field">修改后<textarea v-model.trim="vote.updated" rows="2" maxlength="1500"></textarea></label>
      </div>
      <label class="field">证据位置<input v-model.trim="vote.evidence" maxlength="700" placeholder="相对路径、实验号或提交号"></label>
      <label class="field">复核依据与修改说明<textarea v-model.trim="vote.notes" rows="3" maxlength="1500" placeholder="填写实际检查内容、结论、修改原因或未修改的依据"></textarea></label>
      <label class="confirm"><input type="checkbox" v-model="vote.acknowledged">本人已核对所列证据，并确认上述记录真实</label>
      <div class="deskTools"><small>只追加记录。此处的决定不更改真值或模型结果。</small>
       <div class="row"><button :disabled="!ready" @click="save('returned')">记录退回</button><button class="primary" :disabled="!ready||!!item.block" @click="save('approved')">复核通过</button></div>
      </div>
     </article>
    </div>
    <div v-show="page==='bc'" class="deskExamples">
      <p v-if="!checklist.examples.length">此副本未包含完整版的代表案例目录。可在「评测与追溯」中打开当前实验的错误样本并记录意见。</p>
      <template v-else>
       <h3>已留意见 {{checklist.examples.filter(r=>r.count).length}} / {{checklist.examples.length}} 组</h3>
       <p>在新标签页核对原件、真值、实际预测与自动分析，点击「记录人工复核意见」。返回本页后刷新进度。</p>
       <div v-for="r in checklist.examples" class="deskCase" :key="r.number">
        <b>{{r.number}}　{{r.dataset}}</b><div>{{r.name}}<small>{{r.case}}</small></div>
        <span>{{r.count?r.count+' 条意见':'暂无意见'}}</span>
        <a v-if="r.available" :href="caseLink(r)" target="_blank" rel="noopener">查看证据 ↗</a><span v-else>缺少原实验</span>
       </div>
      </template>
    </div>
   </template>
 </section>`
};
