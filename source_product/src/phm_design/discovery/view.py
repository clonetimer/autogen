"""Standalone, offline Chinese evidence viewer for PHM discovery runs."""

import json
from math import isfinite


def _number(x):
    return type(x) in (float, int) and isfinite(x)


def _valid(p):
    if p["schema"] != "phm.autogen.discovery-view.v1" or type(p["time_confirmed"]) is not bool:
        return False
    t, v, seg = p["elapsed"], p["values"], p["segments"]
    audit, structure = p["audit"], p["structure"]
    n, ids = len(t), [c["id"] for c in structure["channels"]]
    m = len(ids)
    if not (3 <= n <= 100000 and 1 <= m <= 16 and len(set(ids)) == m
            and structure["scope"] == "FULL_DESCRIPTIVE"
            and n == structure["records"] == audit["records"] == len(v) == len(seg)
            and ids == audit["channels"]
            and type(p["train_end"]) is int and type(p["validation_end"]) is int
            and 0 < p["train_end"] == audit["train_end"] < p["validation_end"] < n
            and all(isinstance(p[k], str) for k in ("title", "unit", "context", "clock_note"))
            and all(isinstance(p[k], dict) for k in ("channel_labels", "group_labels"))):
        return False
    if not (t[0] == 0 and all(map(_number, t)) and all(a < b for a, b in zip(t, t[1:]))
            and all(len(row) == m and all(map(_number, row)) for row in v)
            and seg[0] == 0 and seg[-1] + 1 == audit["segments"]
            and all(type(s) is int for s in seg)
            and all(b - a in (0, 1) for a, b in zip(seg, seg[1:]))
            and len(audit["regular_interval_s"]) == 2):
        return False
    edges = [(i, i + 1) for i in range(1, n) if seg[i] != seg[i - 1]]
    if edges != [(b["left_row"], b["right_row"]) for b in audit["breaks"]]:
        return False
    for field in ("level_correlation", "difference_correlation"):
        matrix = structure[field]
        if len(matrix) != m or any(
            len(row) != m or any(x is not None and not (_number(x) and -1 <= x <= 1) for x in row)
            for row in matrix
        ):
            return False
    if not (isinstance(structure["groups"], list) and all(
            type(c["unique"]) is int and 0 < c["unique"] <= n
            and isinstance(c.get("lags", []), list) for c in structure["channels"]
    )):
        return False
    return all(
        r["channel"] in ids and type(r["records"]) is int and r["records"] >= 0
        and (r["gain"] is None or _number(r["gain"]))
        for rows in (p["results"], p.get("events", [])) for r in rows
    )


def render(payload):
    """Serialize one aligned, post-evaluation view. Never interpolate data as HTML or code."""
    try:
        if not _valid(payload):
            raise ValueError
        source = json.dumps(payload, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    except (KeyError, IndexError, TypeError, OverflowError, ValueError) as exc:
        raise ValueError("DISCOVERY_VIEW_INVALID_INPUT") from exc
    escaped = source.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    return _PAGE.replace("/*PAYLOAD*/", escaped)


_PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'none'; base-uri 'none'; form-action 'none'">
<title>波形信息结构与自监督实验 · AutoGen</title>
<style>
:root{--ink:#152e40;--muted:#506b7c;--teal:#00736c;--pale:#e2f5ef;--blue:#245b99;--red:#9c481a;--line:#dbe5e8;--paper:#f0f4f6;--font:system-ui,"PingFang SC","Microsoft YaHei",sans-serif}
*{box-sizing:border-box;min-width:0}
body{margin:0;background:var(--paper);font:14px/1.55 var(--font);color:var(--ink);font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
h1,h2,h3,p{margin:0}h1{font-size:clamp(22px,2.35vw,30px);font-weight:650}h2{font-size:17px;letter-spacing:.025em}h3{font-size:14px}
button,select{color:inherit;font:inherit;font-size:13px;border:1px solid #ccdbe0;border-radius:7px;background:#fff;cursor:pointer;padding:5px 10px;max-width:100%}
button:disabled{color:#879da4;cursor:default}
button:not(:disabled):hover,select:hover{border-color:#53a19c}
:focus-visible{outline:3px solid #e59d4c;outline-offset:2px}
[hidden]{display:none!important}
small,.small{font-size:12px;color:var(--muted)}
.flex,.line,.bar{display:flex;align-items:center;flex-wrap:wrap;gap:8px}
.line{justify-content:space-between}
.wrap{width:min(1480px,95%);margin:0 auto}
header{background:linear-gradient(110deg,#0d2439,#123c4e 64%,#10514f);color:white}
header .wrap{padding:17px 0 19px}
.brand{font:600 12px/1.3 monospace;letter-spacing:2.2px;color:#87e1d1;text-transform:uppercase}
#context{color:#d5e7eb;font-size:13px;margin-top:2px;max-width:840px}
.badge{background:#ffffff12;border:1px solid #b4cac950;border-radius:7px;color:#dff7f2;padding:3px 8px;letter-spacing:.03em;font-size:12px}
.card{border-radius:13px;border:1px solid var(--line);background:white;box-shadow:0 2px 3px #12324804}
#facts{display:grid;grid-template-columns:repeat(5,1fr);padding:13px 0;margin:14px 0}
#facts div{display:grid;gap:1px;padding:0 20px;border-right:1px solid var(--line);align-content:start}
#facts div:last-child{border:none}
#facts b{font-size:21px;font-weight:650;line-height:1.4}
#facts span{color:var(--muted);font-size:12px}
#explore{display:grid;grid-template-columns:minmax(0,1.85fr) minmax(388px,1fr);gap:14px}
.panel{padding:16px 18px}
.index{display:inline-block;color:var(--teal);font:600 12px/1.2 monospace;margin-right:8px;vertical-align:2px}
#channel{font-weight:600;border-color:#9fc8c0;color:#04645f;background:#f2fcf9}
#buttons{display:flex;flex-wrap:wrap;gap:6px;margin:12px 0 10px}
#buttons button{padding:3px 10px;border-color:var(--line);font-size:12px}
button[aria-pressed=true],#buttons button[aria-pressed=true]{font-weight:600;border-color:var(--teal);color:white;background:var(--teal)}
#readings{display:flex;gap:5px 15px;align-items:center;flex-wrap:wrap;font-size:12px;color:var(--muted);margin-bottom:5px}
#readings b{color:var(--ink);font-size:13px}
canvas{display:block;width:100%;height:240px;touch-action:pan-y;cursor:crosshair}
#overview{height:47px;border-radius:6px;cursor:grab;touch-action:none;background:#f5f8f9}
#cursorRead{background:#eef8f6;padding:5px 10px;color:#0b5b56;font-size:13px;border-radius:5px;margin:5px 0 9px;font-weight:550}
#zoomIn,#zoomOut,#reset{font-size:12px;padding:2px 9px}
#legend{justify-content:flex-start;gap:14px;display:flex;flex-wrap:wrap;align-items:center;margin:9px 0}
#legend span:before{content:"";display:inline-block;background:var(--swatch);width:9px;height:9px;margin-right:5px;border-radius:2px}
#overviewNote{margin-top:7px}
#matrix{display:grid;gap:3px;font-size:12px;margin:10px auto 12px;max-width:419px}
#matrix span{font-weight:600;color:var(--muted);display:grid;place-content:center;line-height:1.2}
#matrix button{height:clamp(24px,2.65vw,35px);border:0;border-radius:4px;padding:0;letter-spacing:-.02em;font-size:clamp(10px,.9vw,13px)}
#matrix button:hover,#matrix button.active{box-shadow:inset 0 0 0 2px #14344b, inset 0 0 0 3px white}
#matrix span.axis{color:var(--teal);font-weight:800}
#pair{margin:6px 0;padding:7px 10px;background:#f1f6f8;border-radius:6px;min-height:40px}
#pair strong{font-size:14px}
#scale{height:7px;flex:1;background:linear-gradient(90deg,#a94914,#f5f7f8,#046861);border-radius:6px}
#groups{border-top:1px solid var(--line);margin-top:8px;padding-top:7px}
#tasks,#details{margin-top:14px}
.scroll{overflow:auto;max-width:100%}
#tasks .scroll{max-height:520px}
#tasks th{position:sticky;top:0}
table{width:100%;border-collapse:collapse;font-size:13px;text-align:right;white-space:nowrap}
th{background:#eff5f7;color:#496475;font-size:12px;font-weight:600}
th,td{padding:9px 12px;border-bottom:1px solid #e4ecef}
th:first-child,td:first-child,td.left,th.left{text-align:left}
tr:last-child td{border-bottom:0}
tr:hover td{background:#f9fbfc}
.pill{display:inline-block;font-size:12px;border-radius:5px;padding:2px 8px;background:#edf2f5;color:#506875}
.good{color:#00625b;background:#e0f5ed}.bad{background:#fff0e3;color:#91490e}
#summary{margin:8px 0;color:var(--muted);font-size:13px}
#notes{padding:11px 0 0;border-top:1px solid var(--line)}
summary{cursor:pointer;font-weight:600}
#limits{margin:14px auto 22px;padding:5px 2px 10px;color:var(--muted);font-size:13px}
#limits p{margin:4px 0}
@media(max-width:1080px){
 #explore{grid-template-columns:minmax(0,1.55fr) minmax(345px,1fr)}
 .panel{padding:13px}
 #matrix{gap:2px}
 #facts div{padding:0 12px}
}
@media(max-width:885px){
 #explore{grid-template-columns:minmax(0,1fr)}
 #facts{grid-template-columns:repeat(3,1fr);gap:9px 0}
 #facts div{padding:0 13px;border:none}
 #matrix button{height:34px;font-size:12px}
 #matrix{max-width:480px}
}
@media(max-width:525px){
 .wrap{width:94%}
 .panel{padding:12px}
 header .wrap{padding:14px 0}
 #facts{margin:9px 0;padding:10px 0;gap:8px 0}
 #facts div{padding:0 9px}
 #facts span:first-child{min-height:34px}
 #facts b{font-size:16px}
 #facts span{font-size:11px}
 h2{font-size:16px}
 #plot{height:210px}
 #legend{gap:10px}
 #matrix button{font-size:10px;height:29px}
 th,td{padding:7px 9px}
 #buttons button{padding:4px 8px}
 #channel{max-width:100%}
}
</style>
</head>
<body>
<header>
 <div class="wrap">
  <div class="line">
   <div class="flex brand"><svg viewBox="0 0 34 20" width="34" height="20" aria-hidden="true"><path d="M0 11H6L10 3L16 17L21 7L24 11H34" fill="none" stroke="currentColor" stroke-width="2"/></svg>AUTOGEN / PHM　V9</div>
   <div class="flex"><span class="badge">无标签</span><span class="badge">离线分析</span></div>
  </div>
  <h1 id="topic">波形信息结构与自监督实验</h1>
  <p id="context"></p>
 </div>
</header>
<main class="wrap">
 <section class="card" id="facts" aria-label="采集概况"></section>
 <div id="explore">
  <section class="card panel">
   <div class="line">
    <h2><span class="index">01</span>原始波形</h2>
    <select id="channel" aria-label="选择波形通道"></select>
   </div>
   <div id="buttons"></div>
   <div id="readings"></div>
   <div style="position:relative"><canvas id="plot" tabindex="0" aria-label="通道波形。移动指针或使用左右方向键查看数值"></canvas><canvas id="marker" style="position:absolute;inset:0;pointer-events:none;height:100%" aria-hidden="true"></canvas></div>
   <div id="cursorRead"></div>
   <div class="line"><div id="legend" class="small">
    <span style="--swatch:#97ccc5">训练</span><span style="--swatch:#b3bdd6">验证</span><span style="--swatch:#ddb88f">测试</span><span style="--swatch:#a84419">分段边界</span>
   </div>
   <div class="bar"><button id="zoomIn">放大</button><button id="zoomOut">缩小</button><button id="reset">全程</button></div></div>
   <canvas id="overview" aria-label="全程概览，可拖动缩放或平移窗口"></canvas>
   <div id="overviewNote" class="small">在概览图拖选范围，拖动选区平移。各段按相对时间绘制，断点不连线。</div>
  </section>
  <section class="card panel">
   <div class="line">
    <h2><span class="index">02</span>通道相关性</h2>
    <div class="bar"><button id="level" aria-pressed="true">原值</button><button id="difference" aria-pressed="false">一阶差分</button></div>
   </div>
   <div class="small" id="matrixHint">全程描述 · 点击色块查看通道对并切换至对应行波形</div>
   <div id="matrix"></div>
   <div class="flex small"><span>−1</span><span id="scale"></span><span>+1</span></div>
   <div id="pair"></div>
   <div id="groups" class="small"></div>
  </section>
 </div>
 <section id="tasks" class="card panel">
  <div class="line">
   <h2><span class="index">03</span>自监督任务 · 留出测试</h2>
   <div class="bar"><select id="benchmark" aria-label="基线集合"><option value="matched">允许基线取整</option><option value="original">原始简单基线</option></select><select id="taskFilter" aria-label="按任务筛选"></select><select id="targetFilter" aria-label="按通道筛选"></select></div>
  </div>
  <p id="summary"></p>
  <div class="scroll">
   <table><thead id="head"></thead><tbody id="results"></tbody></table>
  </div>
  <p id="notes" class="small"></p>
 </section>
 <section id="eventCard" class="card panel" style="margin-top:14px" hidden>
  <h2>离散读数 · 变化事件</h2>
  <p class="small">预测下一点读数改变的概率，以训练段变化率为基线。Brier 分数是预测概率与实际结果的均方误差，越小越好。末两列单独统计一步温度预测在读数变化和不变时的精确命中率，采用 8 点历史，与概率任务的 4 点历史不同。读数改变不等于故障。</p>
  <div class="scroll"><table><thead><tr><th>通道</th><th>验证选定</th><th>测试数</th><th>测试变化率</th><th>选定测试 Brier</th><th>基线测试 Brier</th><th>相对改善</th><th>变档时命中</th><th>不变时命中</th></tr></thead><tbody id="eventRows"></tbody></table></div>
 </section>
 <details id="structureDetails" class="card panel" style="margin-top:14px">
  <summary>全程信息结构 · 数值台阶、短时相关与周期候选</summary>
  <div class="scroll"><table><thead><tr><th>通道</th><th>均值</th><th>标准差</th><th>取值数</th><th>观测步距</th><th>相邻重复</th><th>差分滞后 1</th><th>差分滞后 2</th><th>候选周期</th></tr></thead><tbody id="structureRows"></tbody></table></div>
  <p class="small">观测步距仅描述导出数据，不代表仪器分辨率。差分及滞后统计仅使用段内数据。周期复现按全程与前后半段对照筛选，不能据此推断日历节律。</p>
 </details>
 <details id="details" class="card panel">
  <summary>时钟与分段记录</summary>
  <p class="small" id="clock"></p>
  <div class="scroll" style="max-height:260px">
   <table><thead><tr><th>原始行号</th><th>相邻间隔（秒）</th><th>下一段起始相对时间</th></tr></thead><tbody id="breaks"></tbody></table>
  </div>
 </details>
 <div id="limits"></div>
</main>
<script type="application/json" id="seed">/*PAYLOAD*/</script>
<script>
'use strict';
const $=id=>document.getElementById(id);
const P=JSON.parse($('seed').textContent),A=P.audit,S=P.structure,C=S.channels;
const values=P.values,T=P.elapsed,sg=P.segments,N=T.length,M=C.length;
const unit=P.unit, time=P.time_confirmed;
const finite=Number.isFinite;
function add(el,tag,text,cls){
 const node=document.createElement(tag);if(cls)node.className=cls;
 if(text!==undefined)node.textContent=text;
 el.appendChild(node);return node;
}
const label=i=>P.channel_labels[C[i].id]||C[i].id;
const nameOf=id=>P.channel_labels[id]||id;
const group=id=>P.group_labels[id]||id;
const axis=i=>String(i+1);
function num(n,p=6){
 if(!finite(n))return '—';
 if(!n)return '0';
 if(Math.abs(n)<10**(-p)||Math.abs(n)>=1e7)return n.toExponential(2);
 return String(Number(n.toFixed(p)));
}
const nfmt=n=>n.toLocaleString('zh-CN');
const pct=(n,p=1)=>finite(n)?(n*100).toFixed(p)+'%':'—';
const rfmt=n=>finite(n)?n.toFixed(3):'—';
const duration=x=>x>=3600?num(x/3600,3)+' h':x>=60?num(x/60,2)+' min':num(x,3)+' s';
const clockPart=i=>i<P.train_end?'训练':i<P.validation_end?'验证':'测试';
document.title=P.title+' · AutoGen';
$('topic').textContent=P.title;
$('context').textContent=P.context+(time?'':'　'+P.clock_note);
if(!time)$('overviewNote').textContent='在概览图拖选范围，拖动选区平移。横轴采用原始行号，断点不连线。';
function fact(caption,value,sub){
 const node=add($('facts'),'div');add(node,'span',caption);
 add(node,'b',value);add(node,'span',sub);
}
fact('对齐采样行',nfmt(N),M+' 个通道');
fact(time?'训练段中位间隔':'假定时基 · 中位间隔',num(A.median_interval_s,3)+' s',
     (time?'名义频率 ':'条件估计 ')+num(A.nominal_hz,6)+' Hz');
fact(time?(A.modulo_s?'最短相对时长':'相对时长'):'按假定时基展开',duration(A.span_s),A.wraps+' 次显示回绕');
fact('连续段',nfmt(A.segments),nfmt(A.breaks.length)+' 处分段边界');
fact('留出测试',nfmt(N-P.validation_end)+' 行','仅本次记录的末段');
const buttons=[];
for(let i=0;i<M;i++){
 const c=C[i],l=axis(i)+' · '+label(i);
 $('channel').add(new Option(l,c.id));
 const b=add($('buttons'),'button',axis(i));
 b.title=l;b.setAttribute('aria-label',l);
 b.onclick=()=>select(i);buttons.push(b);
}
let channel=0,pair=Math.min(1,M-1),matrix='level',lo=0,hi=N-1,at=Math.floor((N-1)/2),chart=null;
const X=time?T:T.map((_,i)=>i+1);
const unitX=()=>!time?['行',1]:(X[hi]-X[lo]>7200?['h',3600]:X[hi]-X[lo]>120?['min',60]:['s',1]);
const can=(id)=>{
 const e=$(id),w=e.clientWidth,h=e.clientHeight,d=Math.min(2,window.devicePixelRatio||1);
 if(e.width!==Math.round(w*d)||e.height!==Math.round(h*d)){
   e.width=Math.round(w*d);e.height=Math.round(h*d);
 }
 const g=e.getContext('2d');g.setTransform(d,0,0,d,0,0);g.clearRect(0,0,w,h);
 g.font='11px system-ui, sans-serif';g.lineWidth=1;g.lineJoin='round';return {g,w,h};
}
const clamp=(i,a,b)=>Math.min(b,Math.max(i,a));
function nearest(value){
 let a=0,b=N-1;
 while(b-a>1){
  const mid=(a+b)>>1;
  if(X[mid]<value)a=mid;else b=mid;
 }
 return Math.abs(X[a]-value)<Math.abs(X[b]-value)?a:b;
}
function point(e,el){
 const r=el.getBoundingClientRect();
 return clamp(e.clientX-r.left,0,r.width);
}
function drawWave(view,L,R,mini){
 const {w,h,g}=view, left=mini?0:69,right=mini?w:w-10,top=mini?4:9,bottom=mini?h-4:h-27;
 if(right<=left)return;
 const start=X[L],span=X[R]-start;
 const px=i=>left+(X[i]-start)/span*(right-left);
 let a=Infinity,b=-Infinity;
 for(let i=L;i<=R;i++){const v=values[i][channel];a=Math.min(a,v);b=Math.max(b,v);}
 const pad=(b-a)*.07||Math.max(1,Math.abs(a))*.003;
 a-=pad;b+=pad;
 const py=i=>bottom-(values[i][channel]-a)/(b-a)*(bottom-top);
 if(!mini){
   const splits=[0,P.train_end,P.validation_end,N];
   const walls=splits.map(i=>i===0?left:i===N?right:clamp((px(i-1)+px(i))/2,left,right));
   ['#edf8f6','#f1f3fa','#fff7ee'].forEach((color,i)=>{
    g.fillStyle=color;g.fillRect(walls[i],top,walls[i+1]-walls[i],bottom-top);
   });
   g.fillStyle='#496375';g.strokeStyle='#d4e1e5';g.textAlign='right';
   const precision=clamp(Math.ceil(-Math.log10((b-a)/4))+1,0,9);
   for(let j=0;j<5;j++){
    const y=top+j*(bottom-top)/4;
    g.beginPath();g.moveTo(left,y);g.lineTo(right,y);g.stroke();
    const rawLabel=b-j*(b-a)/4;
    const text=rawLabel.toFixed(precision);
    g.fillText(text.length>10?rawLabel.toExponential(3):text,left-6,y+4,left-8);
   }
   const [unitName,factor]=unitX(),ticks=Math.min(R-L,Math.max(1,Math.floor((right-left)/90)));
   for(let j=0;j<=ticks;j++){
    const frac=j/ticks;
    const i=clamp(nearest(start+span*frac),L,R);
    const text=(time?num(X[i]/factor,Math.max(2,precision>5?3:2)):nfmt(i+1))+(j===ticks?' '+unitName:'');
    g.textAlign=j===0?'left':j===ticks?'right':'center';g.fillText(text,px(i),h-7);
   }
   chart={left,right,px,py,top,bottom};
 }
 // Group only within a continuous segment and a screen pixel. Keep the first,
 // last, minimum and maximum in chronological order so isolated spikes survive.
 g.strokeStyle=mini?'#759ca6':'#006d6b';g.lineWidth=mini ? .9 : 1.35;g.beginPath();
 for(let i=L;i<=R;){
   let end=i;
   while(end<R&&sg[end+1]===sg[i])end++;
   if(i===end){g.fillStyle='#006d6b';g.fillRect(px(i)-1,py(i)-1,2,2);}
   g.moveTo(px(i),py(i));
   if(end-i<2*(right-left)){
     for(let k=i+1;k<=end;k++)g.lineTo(px(k),py(k));
   }else{
     for(let j=i;j<=end;){
       let m=j,mn=j,mx=j,col=Math.floor(px(j));
       while(m<end&&Math.floor(px(m+1))===col){
         m++;
         if(values[m][channel]<values[mn][channel])mn=m;
         if(values[m][channel]>values[mx][channel])mx=m;
       }
       for(const k of [j,Math.min(mn,mx),Math.max(mn,mx),m])g.lineTo(px(k),py(k));
       j=m+1;
     }
   }
   if(!mini&&i>L){g.fillStyle='#a84419';g.fillRect((px(i-1)+px(i))/2-.75,bottom-5,1.5,6);}
   i=end+1;
 }
 g.stroke();
 if(mini){
   const l=px(lo),r=px(hi);
   g.fillStyle='#dce5ebba';g.fillRect(0,0,l,h);g.fillRect(r,0,w-r,h);
   g.fillStyle='#057a7410';g.fillRect(l,0,r-l,h);
   g.strokeStyle='#087f7a';g.lineWidth=1.5;g.strokeRect(l+.75,1,Math.max(1,r-l-1.5),h-2);
   g.fillStyle='#057570';for(const x of [l,r])g.fillRect(clamp(x-2,0,w-4),h*.27,4,h*.46);
 }
}
function drawCursor(){
 const {g}=can('marker');
 if(!chart)return;
 const x=chart.px(at),y=chart.py(at);
 g.strokeStyle='#143c53';g.setLineDash([3,3]);g.beginPath();
 g.moveTo(x,chart.top);g.lineTo(x,chart.bottom);g.stroke();g.setLineDash([]);
 g.fillStyle='#006d6b';g.strokeStyle='#fff';g.lineWidth=1.5;
 g.beginPath();g.arc(x,y,4.2,0,2*Math.PI);g.fill();g.stroke();
 $('cursorRead').textContent='第 '+nfmt(at+1)+' 行　'+clockPart(at)+'段　'+
  (time?'相对时间 '+duration(T[at])+'　':'')+label(channel)+'　'+num(values[at][channel],9)+' '+unit;
}
function draw(){
 drawWave(can('plot'),lo,hi,false);drawWave(can('overview'),0,N-1,true);drawCursor();
 $('zoomIn').disabled=hi-lo<=Math.min(4,N-1);
 $('zoomOut').disabled=$('reset').disabled=lo===0&&hi===N-1;
}
function view(l,r){
 const span=clamp(Math.round(r-l),Math.min(4,N-1),N-1);
 lo=clamp(Math.round((r+l-span)/2),0,N-1-span);hi=lo+span;
 at=clamp(at,lo,hi);draw();
}
function zoom(k){const n=(hi-lo)*k/2;view(at-n,at+n);}
$('zoomIn').onclick=()=>zoom(.25);
$('zoomOut').onclick=()=>zoom(4);
$('reset').onclick=()=>view(0,N-1);
function move(e){
 if(!chart)return;
 const p=clamp((point(e,$('plot'))-chart.left)/(chart.right-chart.left),0,1);
 at=clamp(nearest(X[lo]+(X[hi]-X[lo])*p),lo,hi);drawCursor();
}
$('plot').onpointermove=move;$('plot').onpointerdown=move;
$('plot').onkeydown=e=>{
 if(['ArrowLeft','ArrowRight','Home','End'].includes(e.key)){
   e.preventDefault();
   at=e.key==='Home'?lo:e.key==='End'?hi:clamp(at+(e.key==='ArrowLeft'?-1:1),lo,hi);drawCursor();
 }
};
const overview=$('overview');
const idx=e=>nearest(X[0]+point(e,overview)/overview.clientWidth*(X[N-1]-X[0]));
let drag=null;
overview.onpointerdown=e=>{
 const start=idx(e);
 drag={l:lo,r:hi,start,pan:hi-lo<N-1&&start>lo&&start<hi};
 overview.setPointerCapture(e.pointerId);
};
overview.onpointermove=e=>{
 if(!drag)return;
 const j=idx(e),d=drag;
 if(d.pan)view(d.l+j-d.start,d.r+j-d.start);
 else view(Math.min(j,d.start),Math.max(j,d.start));
};
overview.onpointerup=overview.onpointercancel=overview.onlostpointercapture=()=>{drag=null;};
let frame;window.addEventListener('resize',()=>{cancelAnimationFrame(frame);frame=requestAnimationFrame(draw);});
function pairRead(){
 const p=$('pair');p.replaceChildren();
 add(p,'strong',label(channel)+'　×　'+label(pair));
 add(p,'div','原值 '+rfmt(S.level_correlation[channel][pair])+'　 一阶差分 '+rfmt(S.difference_correlation[channel][pair]),'small');
 for(const el of document.querySelectorAll('.cell')){
  el.classList.toggle('active',Number(el.dataset.i)===channel&&Number(el.dataset.j)===pair);
 }
}
function matrixDraw(){
 $('level').setAttribute('aria-pressed',String(matrix==='level'));
 $('difference').setAttribute('aria-pressed',String(matrix==='difference'));
 const grid=$('matrix'); grid.replaceChildren();
 const R=S[matrix+'_correlation'];
 grid.style.gridTemplateColumns='18px repeat('+M+',minmax(0,1fr))';
 add(grid,'span','');
 for(let j=0;j<M;j++)add(grid,'span',axis(j),j===pair?'axis':'').title=label(j);
 for(let i=0;i<M;i++){
  add(grid,'span',axis(i),i===channel?'axis':'').title=label(i);
  for(let j=0;j<M;j++){
   const n=R[i][j],v=finite(n)?n:0;
   const text=finite(n)?(Math.abs(n)>=.995?(n>=0?'1':'−1'):(Math.abs(v)<.005?0:v).toFixed(2).replace(/^(-?)0\./,'$1.')):'—';
   const b=add(grid,'button',M>10?'':text,'cell');
   const edge=v>=0?[4,104,97]:[169,73,20];
   const color=[245,247,248].map((c,k)=>Math.round(c+(edge[k]-c)*Math.abs(v)));
   b.style.background='rgb('+color.join(',')+')';
   const [r,g,blue]=color.map(c=>c/255<=.04045?c/3294.6:((c/255+.055)/1.055)**2.4);
   b.style.color=.2126*r+.7152*g+.0722*blue>.179?'black':'white';
   b.dataset.i=i;b.dataset.j=j;
   b.title=label(i)+' × '+label(j)+'  '+rfmt(n);b.setAttribute('aria-label',b.title);
   b.onclick=()=>{pair=j;select(i);};
  }
 }
 pairRead();
}
$('level').onclick=()=>{matrix='level';matrixDraw();};
$('difference').onclick=()=>{matrix='difference';matrixDraw();};
$('groups').textContent='组内标准化后，第一主成分解释率　'+S.groups.map(g=>group(g.group)+' '+pct(g.common_fraction)).join('　');
function select(i){
 channel=i;
 $('channel').value=C[i].id;
 for(let k=0;k<M;k++)buttons[k].setAttribute('aria-pressed',String(k===i));
 const c=C[i],container=$('readings');
 container.replaceChildren();
 for(const [key,val] of [['全程范围',num(c.min)+' – '+num(c.max)+' '+unit],['取值数',nfmt(c.unique)],['相邻重复',pct(c.repeat_fraction)],['观测步距',num(c.step,8)]]){
  const item=add(container,'span',key+' ');add(item,'b',val);
 }
 matrixDraw(); draw();
}
$('channel').onchange=()=>select(C.findIndex(c=>c.id===$('channel').value));
const tasks={forecast:'未来预测',masked:'遮挡重建',cross:'跨通道估计'};
const modelLabels={persistence:'沿用末值',lag2:'倒数第 2 个观测',history_mean:'历史均值',linear_interpolation:'线性插值',
 train_median:'训练中位数',peer_affine:'同伴仿射',ridge:'岭回归',mlp:'多层感知机',local_ridge:'单通道岭回归',
 base_rate:'训练变化率',by_level:'按读数估计',by_history:'按历史估计'};
function method(x){
 if(typeof x!=='string')return '—';
 const k=x.replace(/_grid$/,'');
 return (Object.hasOwn(modelLabels,k)?modelLabels[k]:k)+(x.endsWith('_grid')?' · 取值网格':'');
}
const formula=r=>r.kind==='masked'?'遮挡 '+r.horizon+' 点':r.kind==='forecast'?'预测 +'+r.horizon+' 点':tasks[r.kind]||r.kind;
function gainCell(row,r){
 const td=add(row,'td'),v=r.gain;
 const text=!finite(v)?'不可比':v===0?'持平':Math.abs(v)<0.00005?(v>0?'+<0.005%':'−<0.005%'):(v>0?'+':'')+pct(v,2);
 add(td,'span',text,'pill '+(!finite(v)||!v?'':v>0?'good':'bad'));
}
function tableHead(node,fields){
 const row=add(node,'tr');
 for(const f of fields)add(row,'th',f);
}
tableHead($('head'),['通道','任务','测试目标数','验证选定','简单基线','验证 MAE','选定测试 MAE','基线测试 MAE','相对改善']);
$('taskFilter').add(new Option('全部任务',''));
for(const key of new Set(P.results.map(r=>r.kind)))$('taskFilter').add(new Option(tasks[key]||key,key));
$('targetFilter').add(new Option('全部通道',''));
for(const item of C)$('targetFilter').add(new Option(nameOf(item.id),item.id));
function showTasks(){
 const task=$('taskFilter').value,target=$('targetFilter').value;
 const rows=P.results.filter(r=>(!task||task===r.kind)&&(!target||target===r.channel))
  .map(r=>$('benchmark').value==='matched'&&r.matched_control?{...r,...r.matched_control}:r);
 const better=rows.filter(r=>r.gain>0).length, worse=rows.filter(r=>r.gain<0).length;
 const ties=rows.filter(r=>r.gain===0).length;
 const body=$('results');body.replaceChildren();
 $('summary').textContent=rows.length+' 项比较　较基线改善 '+better+'　持平 '+ties+'　退化 '+worse+'　不可比 '+(rows.length-better-worse-ties);
 for(const r of rows){
  const row=add(body,'tr');
  const cell=add(row,'td');add(cell,'b',nameOf(r.channel));
  add(row,'td',formula(r));add(row,'td',nfmt(r.records));
  const flag=['ridge','mlp','local_ridge'].includes(r.selected.replace(/_grid$/,'')) && r.matched_control?.validation_passed===false;
  const locked=add(row,'td',method(r.selected)+(flag?' *':''));locked.title=r.reason||'';
  add(row,'td',method(r.reference));add(row,'td',num(r.validation_mae,8));
  add(row,'td',num(r.model_mae,8));add(row,'td',num(r.baseline_mae,8));
  gainCell(row,r);
 }
}
$('benchmark').onchange=$('taskFilter').onchange=$('targetFilter').onchange=showTasks;
$('notes').textContent='验证段选定模型，原始门槛为相对未取整简单基线改善至少 2%。默认也允许简单基线取整，保持原模型不变。星号标出在更强对照下未达到验证门槛的学习模型。MAE 为平均绝对误差（'+unit+'），越低越好。相对改善按 1 − 选定误差 / 基线误差计算。网格表示输出映射至训练段已有的读数。';
if(P.events?.length){
 $('eventCard').hidden=false;
 for(const r of P.events){
   const row=add($('eventRows'),'tr');
   for(const text of [nameOf(r.channel),method(r.selected),nfmt(r.records),pct(r.change_rate,2),num(r.model_brier),num(r.baseline_brier)])add(row,'td',text);
   gainCell(row,r);
   const comp=P.results.find(q=>q.channel===r.channel&&q.kind==='forecast'&&q.horizon===1);
   for(const key of ['changed','unchanged']){
    const cond=comp?.conditional?.[key];
    add(row,'td',cond?pct(cond.exact,2)+' / '+nfmt(cond.records)+' 点':'—');
   }
 }
}
for(let i=0;i<C.length;i++){
 const c=C[i],row=add($('structureRows'),'tr'),p=c.periodicity;
 const lag=d=>rfmt(c.lags?.find(x=>x.lag===d)?.difference_r);
 for(const value of [axis(i)+' · '+label(i),num(c.mean),num(c.std),nfmt(c.unique),num(c.step,8),pct(c.repeat_fraction),lag(1),lag(2),
 p&&p.replicated?duration(p.period_s)+(time?'':'（假设）'):'未复现'])add(row,'td',value);
}
$('clock').textContent=P.clock_note+'　分段间隔阈值 '+A.regular_interval_s.map(x=>num(x,3)).join(' – ')+' s。下表以原始行号标记。';
for(const b of A.breaks){
 const row=add($('breaks'),'tr');
 add(row,'td',b.left_row+' → '+b.right_row);add(row,'td',num(b.interval_s,5));add(row,'td',duration(T[b.right_row-1])+(time?'':'（假设）'));
}
for(const note of [P.clock_note,'全程波形、相关性与取值统计用于事后描述。建模依据限于训练段。单次记录的时间留出不能替代新设备或新工况验证。','相关性不能确定因果关系。遮挡重建和跨通道估计不能证明故障类别、健康状况或可上线性。页面含原始数值，请按原始数据权限保管。'])
 add($('limits'),'p',note);
select(0);showTasks();
</script>
</body>
</html>"""
