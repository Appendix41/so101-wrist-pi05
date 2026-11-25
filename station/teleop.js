"use strict";
const $=id=>document.getElementById(id), names=["底座旋转","肩部抬升","肘部屈伸","腕部俯仰","腕部旋转","夹爪"];
const labels={idle:"待机",connecting:"连接中",ready:"就绪",arming:"使能中",following:"跟随中",preparing:"准备中",saving:"保存中",stopping:"停止中",stopped:"已停止",error:"故障"};
const version="so101-teleop-v3", recLabels={idle:"未录制",preparing:"准备录制",recording:"录制中",saving:"保存中",discarding:"丢弃中"};
let last=null, seq=0, shown=0, refreshAt=0, busy=false, pendingImage=false, connected=false, fault="", taskDirty=false;
let drawnCatalog=null, catalogFault="";
let cameraTiming=null, previewTimes=[];
function measureCamera(s,at){
 if(s.camera_timing){previewTimes=[];return s.camera_timing}
 // v3 before the timing patch publishes one JPEG per two captured frames.
 if(s.version!==version||!s.frame||s.age==null||s.age>=.5||!["ready","arming","following"].includes(s.phase)){previewTimes=[];return null}
 const t=at-1000*s.age, prev=previewTimes[previewTimes.length-1];
 if(prev&&(s.frame<prev[1]||t-prev[0]>1000))previewTimes=[];
 if(!previewTimes.length||previewTimes[previewTimes.length-1][1]!==s.frame)previewTimes.push([t,s.frame]);
 while(previewTimes.length>2&&previewTimes[1][0]<=t-2000)previewTimes.shift();
 const start=previewTimes[0],span=t-start[0],fps=span>=1950?2000*(s.frame-start[1])/span:null;
 return {fps,ready:fps!==null&&fps>=27&&fps<=33,estimate:true};
}
const short=p=>{if(!p)return"—";const s=String(p).split("/");return s.length>3?"…/"+s.slice(-2).join("/"):p};
for(const n of names){const row=$("joints").insertRow();for(const v of [n,"—","—","—"]){row.insertCell().textContent=v}}
function cameraLabel(live){
 $("badge").textContent=live?"实时 · 腕部 RGB":"未连接";$("badge").className="imagebadge"+(live?" live":"");
 $("camstatus").textContent=live?"采集中":"无实时帧";$("frame").textContent=live?"FRAME  "+shown:"FRAME  —";
}
function reference(){
 $("camera").hidden=true;
 shown=0;refreshAt=0;cameraLabel(false);
}
function controls(){
 const phase=last?last.phase:"idle", following=last&&last.following, rec=last&&last.record_state, editing=last&&last.editing;
 const off=busy||!connected||!last||last.version!==version, locked=off||rec!=="idle"||editing, preview=last&&last.catalog_only;
 $("init").disabled=locked||preview||!["idle","stopped","error"].includes(phase);
 $("follow").disabled=off||editing||phase!=="ready";
 $("pause").disabled=off||!following||rec==="preparing"||rec==="recording";
 $("rec").disabled=locked||!following||phase!=="following"||!last.task||taskDirty||!!last.catalog_error||!!(cameraTiming&&!cameraTiming.ready);
 $("save").disabled=off||rec!=="recording";
 $("discard").disabled=off||rec!=="recording";
 $("stop").disabled=!connected||!last||["idle","stopped"].includes(phase);
 $("task").disabled=locked||preview;$("taskSet").disabled=locked||preview;
 $("reload").disabled=locked;
 for(const b of $("episodes").querySelectorAll("button"))b.disabled=locked||!!last.catalog_error;
 $("recstate").textContent=recLabels[rec]||"—";
 let hint="先连接设备，把主臂摆到和从臂接近，再开始跟随；对齐后点录制。";
 if(last&&last.version!==version)hint="前后端版本不一致，待服务更新。";
 else if(editing)hint="正在删除并重建数据集，完成后才能继续录制。";
 else if(rec==="saving"||rec==="discarding")hint="正在处理本条；跟随和停止仍可用。";
 else if(last&&last.leader&&last.state){
   const d=Math.max(...names.map((_,i)=>Math.abs(last.leader[i]-last.state[i])));
   if(rec==="recording"&&cameraTiming&&!cameraTiming.ready)hint="腕相机帧率不稳，本条保存时会复核平均帧率。";
   else if(rec==="recording")hint="录制中：完成这一条后点「结束保存」；失败就点「丢弃」。";
   else if(rec==="preparing")hint="准备录制中，等状态变为「录制中」再开始演示。";
   else if(following&&cameraTiming&&!cameraTiming.ready)hint=cameraTiming.fps===null?
     "等待腕相机连续到帧测速（约 2 秒）。":"腕相机未达到 27–33 fps，先给操作区补光，再核对帧率。";
   else if(following&&(!last.task||taskDirty))hint="跟随中；先更新本次演示的任务，再录制。";
   else if(following)hint="跟随中，主臂怎么动从臂就怎么动。摆回起点后点「录制」开始下一条。";
   else if(phase==="ready")hint=d>20?"主从最大差 "+d.toFixed(0)+"，先把主臂摆到和从臂接近（≤20）。":"两边已对齐，可以点「开始跟随」。";
 }
 $("hint").textContent=preview?"":hint;
 const msg=!connected?"离线：无法核对磁盘上的数据。":off&&last&&last.version!==version?"前后端版本不一致，请更新服务后再管理数据。":
   catalogFault||(last&&(last.catalog_error||(editing&&last.catalog_note)))||
   (rec==="saving"?"正在保存，写入完成后列入下表。":rec==="recording"?"正在录制，本条尚未保存。":
    last&&last.catalog_note)||"";
 const status=$("catalogStatus");if(status.textContent!==msg)status.textContent=msg;
 status.dataset.error=String(!!(catalogFault||(last&&last.catalog_error)||msg.includes("失败")));
}
function drawCatalog(s){
 const ok=s.version===version, revision=ok?s.revision:"";
 const key=JSON.stringify([ok,revision,s.catalog_error]);
 if(drawnCatalog===key)return;
 drawnCatalog=key;
 const tb=$("episodes"),eps=ok?(s.episodes||[]):[];tb.replaceChildren();
 for(const e of eps){const tr=tb.insertRow();
   ["#"+e.index,e.duration.toFixed(1)+" s",e.length,e.task].forEach((v,i)=>{const td=tr.insertCell();td.textContent=v;if(i===3)td.className="taskcell"});
   const td=tr.insertCell(),b=$("deleteControl").content.firstElementChild.cloneNode(true);b.title=b.ariaLabel="删除 #"+e.index;
   b.onclick=()=>deleteEpisode(e,revision,eps.length);td.append(b);}
 if(!eps.length){const tr=tb.insertRow(),td=tr.insertCell();td.colSpan=5;
   td.textContent=!ok?"等待采集服务更新":s.catalog_error?"未能读取数据目录":"还没有已保存的演示";}
 $("epcount").textContent=ok&&!s.catalog_error?eps.length+" 条":"—";
}
function draw(s,requestAt){
 last=s;cameraTiming=measureCamera(s,requestAt);
 $("net").textContent=s.catalog_only?"临时数据预览":"本机已连接";$("netdot").className="up";$("phase").textContent=labels[s.phase]||s.phase;
 document.querySelector(".navlink").hidden=!!s.catalog_only;
 $("note").textContent=s.version===version?(fault||s.note):"旧后端尚未更新；当前页面不会启动设备或录制。";
 $("version").textContent=s.version||"未识别的后端版本";
 $("episode").textContent=s.version===version&&!s.catalog_error?s.episode:"—";$("frames").textContent=s.frames;
 $("duration").textContent=(s.duration||0).toFixed(1)+" s";
 $("fps").textContent=s.recording&&s.duration>0.5?(s.frames/s.duration).toFixed(1)+" fps":"—";
 const cf=$("camfps"),ct=cameraTiming;
 cf.textContent=ct&&ct.fps!=null?(ct.estimate?"≈ ":"")+ct.fps.toFixed(1)+" fps":ct&&s.phase==="following"?"测速中":"—";
 cf.title=ct&&ct.estimate?"根据旧后端预览计数估算；不是浏览器刷新率":
    ct&&ct.fourcc?`${ct.fourcc}，驱动报告 ${ct.nominal} fps；此处为最近约 2 秒的实测值`:"";
 $("hz").textContent=s.hz?Math.round(s.hz)+" Hz":"—";
 $("hz").title=s.p95_ms!=null?"最近控制周期间隔 p95："+s.p95_ms+" ms":"尚无控制周期样本";
 $("dataset").textContent=short(s.dataset);$("dataset").title=s.dataset||"";
 $("taskText").textContent=s.version===version?(s.task||"尚未设置"):"—";
 if(s.version===version&&!taskDirty&&document.activeElement!==$("task"))$("task").value=s.task||"";
 const observedAt=requestAt-(s.age===null?Infinity:s.age)*1000, fresh=performance.now()-observedAt<650;
 if(fresh&&s.frame!==shown&&!pendingImage){
   const frame=s.frame,img=new Image();pendingImage=true;
   img.onload=()=>{pendingImage=false;if(!connected||!last||last.frame!==frame||performance.now()-observedAt>=650)return;
     img.id="camera";img.alt="实时腕部相机画面";$("camera").replaceWith(img);shown=frame;refreshAt=observedAt;cameraLabel(true);controls()};
   img.onerror=()=>{pendingImage=false};img.src="/teleop/frame?n="+(++seq);
 }
 if(!fresh||!shown||performance.now()-refreshAt>=650)reference();
 [...$("joints").rows].forEach((r,i)=>{
   const l=s.leader?s.leader[i]:null, st=s.state?s.state[i]:null, d=(l!=null&&st!=null)?l-st:null;
   [l,st,d].forEach((v,k)=>r.cells[k+1].textContent=v==null?"—":(v>0?"+":"")+v.toFixed(1));
   r.cells[3].className=d!==null&&Math.abs(d)>20?"jump":"";
 });
 const ol=$("log");ol.replaceChildren();for(const [t,m] of s.events){const li=document.createElement("li"),tt=document.createElement("time");tt.textContent=t;li.append(tt,document.createTextNode(m));ol.append(li)}
 if(!ol.firstChild){const li=document.createElement("li");li.textContent="暂无事件";ol.append(li)}
 drawCatalog(s);
 controls();
}
async function poll(){const started=performance.now();try{const r=await fetch("/api/teleop",{cache:"no-store",signal:AbortSignal.timeout(1800)});if(!r.ok)throw Error();const s=await r.json();connected=true;draw(s,started)}
 catch(e){connected=false;cameraTiming=null;previewTimes=[];$("camfps").textContent="—";reference();$("net").textContent="连接中断";$("netdot").className="";$("camstatus").textContent="离线";$("phase").textContent="状态未知";
  $("note").textContent="控制端离线；如有异常请现场断电。";controls()}setTimeout(poll,200)}
async function command(what,body={task:$("task").value.trim()}){if(!connected||!last||(busy&&what!=="stop")||(last.version!==version&&what!=="stop"))return;
 busy=true;fault="";catalogFault="";controls();
 try{const r=await fetch("/cmd/teleop/"+what,{method:"POST",headers:{"Content-Type":"application/json","X-Console-Key":last.token},body:JSON.stringify(body),signal:AbortSignal.timeout(5000)});
   const out=await r.json();if(!r.ok)throw Error(out.error||"命令被拒绝");if(what==="task")taskDirty=false}
 catch(e){fault=e.message;if(["record_start","record_stop","delete_episode","reload_episodes"].includes(what))catalogFault=fault;$("note").textContent=fault}finally{busy=false;controls()}}
function deleteEpisode(e,revision,total){
 if(!connected||!last||last.version!==version||busy||last.record_state!=="idle"||last.editing||last.catalog_error||revision!==last.revision)return;
 const effect=total===1?"这是最后一条，删完后下次录制从 #0 开始。":"删除后其余序号会重排。";
 if(confirm(`删除 #${e.index}「${e.task}」（${e.length} 帧）？\n${effect} 此操作无法撤销。`))
   return command("delete_episode",{episode:e.index,revision});
}
$("reload").onclick=()=>command("reload_episodes",{});
$("taskSet").onclick=()=>command("task");
$("task").addEventListener("input",()=>{taskDirty=true;controls()});
$("task").addEventListener("keydown",e=>{if(e.key==="Enter"){e.preventDefault();command("task")}});
for(const n of ["init","follow","pause","discard","stop"])$(n).onclick=()=>command(n);
$("rec").onclick=()=>command("record_start");
$("save").onclick=()=>command("record_stop");
poll();
