"""Read-only offline handoff from field evidence to pretraining decisions."""
from __future__ import annotations

import json

from phm_design.io import digest
from phm_design.semantics.capability import capabilities


def _pick(row, *fields):
    return {k: row[k] for k in fields if k in row}


def _project(review):
    """No raw points, work-order references, model parameters or split-level hashes."""
    data = _pick(review, "status", "review_sha256")
    data["issues"] = [_pick(i, "severity", "code", "action", "path", "detail")
                      for i in review["issues"]]
    if p := review["profile"]:
        data["profile"] = dict(
            records=p["records"], devices=p["devices"],
            channels=[_pick(c, "channel", "unit", "min", "max", "mean", "std",
                            "constant_windows", "observations") for c in p["channels"]])
    if s := review["search"]:
        data["search"] = _pick(s, "evaluated_graphs", "feasible_graphs", "compatible_graphs")
        data["search"]["candidates"] = [{
            **_pick(c, "graph_sha256", "components", "parameters", "macs", "provides"),
            "matches": [_pick(m, "id", "information", "priority", "met") for m in c["matches"]],
        } for c in s["candidates"]]
    return data


def _case(name, row):
    if not isinstance(name, str) or not name.strip():
        raise ValueError("VIEWER_INVALID_CASE")
    review = row["review"]
    if review.get("schema") != "phm.autogen.semantic-review.v1" or review.get("review_sha256") != digest(
            {k: v for k, v in review.items() if k != "review_sha256"}):
        raise ValueError("VIEWER_REVIEW_DIGEST")
    if any(review["inputs"].get(k + "_sha256") != digest(row[k])
           for k in ("cards", "observations", "needs")):
        raise ValueError("VIEWER_INPUT_MISMATCH")
    blocked = any(i["severity"] == "BLOCK" for i in review["issues"])
    if (review["status"] not in {"BLOCKED", "READY", "NEEDS_SAMPLES"}
            or blocked != (review["status"] == "BLOCKED")
            or review["production_approved"] is not False):
        raise ValueError("VIEWER_REVIEW_STATUS")
    cards = row["cards"]
    info = {key: row[key] for key in ("observations", "needs")}
    docs = {**info, "capabilities": capabilities(cards["components"]),
            **_pick(cards, "data", "task", "components", "strategy")}
    # Download the exact strings, avoiding JS number reformatting changing a digest.
    return dict(id=name, documents={k: json.dumps(v, ensure_ascii=False, allow_nan=False,
                                                 indent=2) + "\n" for k, v in docs.items()},
                review=_project(review))


def render(cases):
    """Render already-reviewed cases. The page does not load a numerical backend."""
    if not cases:
        raise ValueError("VIEWER_NO_CASES")
    payload = [_case(name, row) for name, row in cases.items()]
    text = json.dumps(payload, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    safe = text.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    return _PAGE.replace("/*PAYLOAD*/", safe)


_PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'none'; base-uri 'none'; form-action 'none'">
<title>AutoGen · 现场证据核对</title>
<style>
:root{--ink:#172f3a;--muted:#546d78;--line:#d7e2e6;--paper:#fff;--teal:#006860;--mint:#e1f5ee;--sand:#fff2da;--ochre:#864905;--navy:#133341;--blue:#255b8c;--pale:#edf4fa}
*{box-sizing:border-box;min-width:0}
body{margin:0;background:#f1f5f6;color:var(--ink);font:14px/1.6 system-ui,"PingFang SC","Microsoft YaHei",sans-serif;overflow-wrap:anywhere;font-variant-numeric:tabular-nums}
h1,h2,h3,h4,p,pre{margin:0}
h1{font-size:clamp(23px,2.5vw,30px);letter-spacing:.03em;line-height:1.35}h2{font-size:19px}h3{font-size:16px}h4{font-size:14px}
button,select{color:inherit;font:inherit;cursor:pointer;border:1px solid var(--line);border-radius:8px;background:white;padding:8px 12px;max-width:100%}
button:hover{border-color:#90b5bc;background:#edf7f8}
button:focus-visible,summary:focus-visible,select:focus-visible{outline:3px solid #eda53d;outline-offset:2px}
summary{cursor:pointer}
[hidden]{display:none!important}
code,pre,.mono{font:13px/1.55 ui-monospace,"SFMono-Regular","Cascadia Mono",Consolas,monospace}
small,.small{color:var(--muted);font-size:12px}.sub{color:var(--muted);font-size:13px}.tight{line-height:1.4}
.wrap{width:min(1420px,94%);margin:0 auto}
.row{display:flex;gap:9px;flex-wrap:wrap;align-items:center}
.between{justify-content:space-between}
.stack{display:grid;grid-template-columns:minmax(0,1fr);gap:14px;align-content:start}
header{color:white;background:linear-gradient(108deg,#122b3d,#113f4b 72%,#095a59)}
header .wrap{padding:19px 0 22px}
.brand{font:bold 12px/1.5 ui-monospace,monospace;letter-spacing:2px;color:#93ebd7;margin-bottom:6px}
.header-notes{color:#e3f0f1;font-size:13px;display:grid;text-align:right;gap:3px}
#project{color:#a1dcd5}
.layout{display:grid;grid-template-columns:minmax(184px,19%) minmax(0,1fr);align-items:start;gap:18px;margin:20px auto}
.card{background:white;border-radius:12px;border:1px solid var(--line);box-shadow:0 2px 4px #162e3e04}
.pad{padding:18px}
.line{padding:14px 18px;border-bottom:1px solid var(--line)}
.selector{padding:8px}
.selector>h3{padding:8px 9px 12px}
#cases{display:grid;gap:4px;max-height:72vh;overflow-y:auto}
.case{display:grid;grid-template-columns:10px 1fr;gap:10px;text-align:left;padding:12px 9px;background:transparent;border-color:transparent}
.case strong,.case small{display:block}
.case[aria-pressed=true]{background:#e9f5f4;border-color:#91c7bd;color:var(--teal)}
.case:hover{background:#eff5f6}
.dot{width:8px;height:8px;border-radius:50%;background:#dc922a;align-self:start;margin-top:7px}
.dot.good{background:#088477}.dot.wait{background:#668cbb}
#smallSwitch{display:none}
.tag{display:inline-block;border-radius:6px;padding:3px 8px;background:#edf2f5;color:#465f6f;font-weight:600;font-size:12px}
.tag.good{color:var(--teal);background:var(--mint)}
.tag.stop{color:var(--ochre);background:var(--sand)}
.tag.wait{color:var(--blue);background:var(--pale)}
#status{font-size:14px;padding:5px 10px}
#decision{font-weight:650;font-size:clamp(17px,1.45vw,21px);line-height:1.5;margin-top:10px}
#next{font-size:13px;margin-top:6px;color:var(--muted)}
#time{margin-top:15px}
#time span{font-size:12px;color:var(--muted);padding-right:12px;border-right:1px solid var(--line)}
#time span:last-child{border:0}
#time b{font-size:13px;color:var(--ink);font-weight:600}
.tabs{display:flex;gap:26px;border-bottom:1px solid #c9d8df;padding:0 3px}
.tabs button{padding:5px 1px 10px;border-radius:0;border:0;border-bottom:3px solid transparent;background:transparent;font-weight:650;color:var(--muted)}
.tabs button[aria-pressed=true]{border-color:var(--teal);color:var(--teal)}
#issues{gap:8px}
.issue{border:1px solid #efce91;border-left:4px solid #d08a16;background:#fffaf0;padding:12px 15px;border-radius:9px}
.issue.warn{background:var(--pale);border-color:#bfdbf6;border-left-color:#5184b3}
.issue b{font-size:14px}
.issue p{margin-top:5px}
.issue span{color:var(--ochre);font-weight:bold}.issue.warn span{color:var(--blue)}
.grid{display:grid;gap:15px;grid-template-columns:minmax(0,1fr) minmax(0,1.1fr) minmax(0,1.1fr)}
.columns{padding:12px 18px;font-weight:650;background:#f5f9fa;border-block:1px solid var(--line)}
.columns i{font:600 13px ui-monospace,monospace;font-style:normal;color:var(--teal);margin-right:8px}
.requirement{padding:16px 18px}
.requirement+.requirement{border-top:1px solid var(--line)}
.requirement>div{display:grid;align-content:start;gap:6px}
.sample+.sample{padding-top:7px;border-top:1px dashed var(--line)}
.need-title{display:flex;gap:6px;flex-wrap:wrap;align-items:center}
.caption{color:var(--muted);font-size:13px}
#candidateSelect{font-weight:600;color:var(--teal);max-width:min(100%,380px);padding:6px 11px;font-size:13px}
#cost{margin-top:8px}
#cost code{font-size:12px}
.stats{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));padding:16px 0;gap:10px}
.metric{padding:0 16px;border-left:1px solid var(--line)}
.metric:first-child{border:0}
.metric strong{font-size:20px;display:block;line-height:1.5}
.metric span{display:block;color:var(--muted);font-size:12px}
details{border-top:1px solid var(--line)}
summary{padding:13px 18px;font-weight:600}
#parts{padding:0 18px 17px;display:grid;gap:9px}
.part{background:#f4f8fa;padding:12px;border-radius:8px}
.part>p{margin-top:4px}
.part code,.field{color:var(--teal);font-weight:bold}
.matrix{display:grid;gap:12px;grid-template-columns:repeat(2,minmax(0,1fr))}
.source,.binding{display:grid;align-content:start;gap:7px;padding:14px;border:1px solid var(--line);border-radius:9px}
.binding{background:#f7fbfb}
.note{border-top:1px solid var(--line);padding:12px 18px;color:var(--muted);font-size:13px}
.explain{background:var(--pale);color:var(--blue);border-radius:8px;padding:12px 15px;font-size:13px}
.docs{display:flex;gap:7px;flex-wrap:wrap}
.docs button{font-size:13px;flex:1 0 auto}
.docs button[aria-pressed=true]{background:var(--mint);border-color:#68afa4;color:var(--teal);font-weight:600}
#download{background:var(--teal);color:white;font-weight:bold;font-size:13px;border:0}
#download:hover{background:#065a54}
pre{background:#14303e;color:#e8f4fd;white-space:pre-wrap;overflow-wrap:anywhere;padding:16px;max-height:475px;overflow:auto;border-radius:9px}
footer{padding:0 2px 15px;font-size:12px;color:var(--muted)}
#footprint{font:12px ui-monospace,monospace}
@media(max-width:1020px){
 .layout{grid-template-columns:minmax(0,1fr);gap:14px}
 .selector{display:none}#smallSwitch{display:flex}#caseSelect{flex:1}
 .header-notes{max-width:40%}
}
@media(max-width:730px){
 .wrap{width:92%}.layout{margin:14px auto}.header-notes{display:none}
 .pad,.line,.requirement{padding:14px}.grid{grid-template-columns:minmax(0,1fr);gap:11px}.columns{display:none}
 .requirement>div::before{content:attr(data-label);color:var(--teal);font-weight:600;font-size:12px}
 .requirement>div+div{border-top:1px dashed var(--line);padding-top:10px}
 .tabs{gap:18px}.tabs button{font-size:13px}
 .stats,.matrix{grid-template-columns:repeat(2,minmax(0,1fr))}
 .metric:nth-child(3){border:0}
 .metric strong{font-size:18px}
 .row{gap:7px}#time{margin-top:12px}#time span{border:0}
 #candidateSelect{width:100%}#cost{display:grid;justify-items:start;gap:4px}
 .docs button{padding:7px 9px}
}
@media(max-width:515px){.matrix{grid-template-columns:minmax(0,1fr)}}
</style>
</head>
<body>
<header><div class="wrap row between">
 <div><div class="brand row">
 <svg width="33" height="18" viewBox="0 0 33 18" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linejoin="round" aria-hidden="true"><path d="M0 12H6L10 4L15 16L19 7L22 12H29"/><circle cx="30" cy="12" r="2" fill="currentColor"/></svg>
 AUTOGEN / PHM</div><h1>现场证据与建模条件</h1></div>
 <div class="header-notes"><span>训练前核对 · 离线报告</span><code id="project"></code></div>
</div></header>
<noscript>请使用启用 JavaScript 的浏览器离线查看。</noscript>
<div class="wrap layout">
 <aside class="card selector"><h3>切换现场情形</h3><div id="cases"></div></aside>
 <main class="stack">
  <label class="row" id="smallSwitch">现场情形<select id="caseSelect"></select></label>
  <section class="card pad" aria-live="polite">
   <div class="row between"><div class="row"><span class="tag" id="origin"></span><b id="topic"></b></div><span id="status" class="tag"></span></div>
   <h2 id="decision"></h2><p id="next"></p><div class="row" id="time"></div>
  </section>
  <div class="stack" id="issues" aria-live="polite"></div>
  <nav class="tabs" aria-label="报告内容">
   <button data-pane="overview">信息匹配</button><button data-pane="sources">数据与标签</button><button data-pane="documents">描述文件</button>
  </nav>
  <section id="overview" class="stack">
   <div class="stats card" id="stats"></div>
   <article class="card">
    <div class="pad">
     <div class="row between"><h3 id="comparison">逐项核对</h3><select id="candidateSelect" aria-label="切换候选结构"></select></div>
     <div class="row caption" id="cost"></div>
    </div>
    <div class="columns grid"><div><i>01</i>现场输入</div><div><i>02</i>任务所需信息</div><div><i>03</i>候选结构能力</div></div>
    <div id="requirements"></div>
    <details id="partDetails"><summary>查看候选组件的计算方法与信息损失</summary><div id="parts"></div></details>
    <p class="note" id="limit"></p>
   </article>
  </section>
  <section id="sources" class="stack" hidden>
   <article class="card"><h3 class="line">采集通道和训练样本</h3><div id="signals" class="pad matrix"></div><p class="note" id="sampleNote"></p></article>
   <article class="card pad stack"><h3>标签与证据截止时间</h3><div id="label" class="stack"></div></article>
   <article class="card"><h3 class="line">来源清单</h3><div class="pad matrix" id="inventory"></div><p class="note">清单可保留待授权和暂不使用的来源。只有显式映射的字段才作为模型输入接受检查。</p></article>
  </section>
  <section id="documents" class="card pad stack" hidden>
   <nav class="docs" id="docs" aria-label="选择描述文件"></nav>
   <div class="row between"><code id="filename"></code><button id="download">下载 JSON</button></div>
   <p class="sub" id="docNote"></p><pre id="documentBody" tabindex="0"></pre>
  </section>
  <footer class="row between"><span>本页只核对训练前条件。设备适用性与上线许可须另行验证。</span><span id="footprint"></span></footer>
 </main>
</div>
<script type="application/json" id="seed">/*PAYLOAD*/</script>
<script>
'use strict';
const titles=new Map(Object.entries({
 compressor:'空压机压力波形',inspection:'齿轮箱油样点检',late:'采样数据迟到',weak:'工单尚未复核',
 aggregated:'仅保留秒均值',alarm_only:'只有告警记录'
}));
const statusText={READY:'可进入试训',BLOCKED:'暂缓训练',NEEDS_SAMPLES:'待提供样本'};
const tone={READY:'good',BLOCKED:'stop',NEEDS_SAMPLES:'wait'};
const info={level:'数值水平',dispersion:'离散程度',extrema:'窗口极值',last_value:'末点值',
 net_change:'首末净变化',local_order:'相邻点顺序',global_context:'全窗上下文',
 channel_interaction:'通道间交互',tabular_value:'表格读数'};
const representation={raw:'原始采样',snapshot:'单次读数',mean:'均值',rms:'均方根',count:'计数',state:'状态量',unknown:'形式待核实'};
const forms={long_csv:'长表 CSV',wave_csv:'波形 CSV',table_csv:'数值表 CSV',event_csv:'事件 CSV',text:'文本',image:'图像',unknown:'形式待核实'};
const sourceType={plc:'PLC',historian:'历史数据库',waveform:'波形记录',inspection:'点检',alarm:'告警',work_order:'工单',lab:'化验',registry:'设备台账',document:'文档',other:'其他来源'};
const permit={approved:'已授权',denied:'未获授权',unknown:'授权待核实'};
const supply={online:'在线',delayed:'延迟到达',offline:'离线',unknown:'可用性待核实'};
const verification={confirmed:'已确认',weak:'弱标签',unknown:'待确认'};
const docs={
 observations:['现场观测','采集方式、来源权限、字段映射、最迟到达时间和标签来源。'],
 needs:['任务需求','现场决策、后续动作、必要信息和可选偏好。'],
 capabilities:['组件能力','由组件内部算子推导。独立组件的能力依赖输入，仍需结合整张图检查。'],
 data:['数据','模型输入布局、测量单位、通道顺序和数据隔离方式。'],
 task:['任务','监督目标、真值依据和评估指标。'],
 components:['组件','端口类型、内部算子和子图连接规则。'],
 strategy:['学习策略','搜索预算、训练参数和迁移策略。']
};
const fmt=n=>n==null?'—':Number(n.toPrecision(6)).toString();
const delay=s=>s>0&&s<1?fmt(s*1000)+' 毫秒':fmt(s)+' 秒';
const tagLine=(b)=>[representation[b.representation],b.sampling_hz==null?'':fmt(b.sampling_hz)+' Hz',b.unit].filter(Boolean).join(' · ');
const nameOf=id=>titles.get(id)||id;
const byId=id=>document.getElementById(id);
function el(tag,cls='',text){
 const e=document.createElement(tag);
 if(cls)e.className=cls;
 if(text!==undefined)e.textContent=text;
 return e;
}
function add(parent,tag,cls,text){
 const n=el(tag,cls,text);parent.append(n);return n;
}
function show(id,text){byId(id).textContent=text;}
function clear(id){const n=byId(id);n.replaceChildren();return n;}
function label(where,cls,text){return add(where,'span','tag '+cls,text);}
function pressed(btn,on){btn.setAttribute('aria-pressed',String(on));}
function renderHeader(id,d,r){
 const n=d.needs;
 show('project',d.data.project_id);
 show('origin',d.data.data.origin==='synthetic'?'合成示例':'来源声明 · '+d.data.data.origin);
 show('topic',nameOf(id)+'  /  '+({classification:'分类',regression:'回归'}[d.task.task.kind]||d.task.task.kind));
 show('status',statusText[r.status]);byId('status').className='tag '+tone[r.status];
 show('decision',n.decision);show('next','预期用途　'+n.action);
 const timing=clear('time');
 function fact(k,v){add(add(timing,'span','',k+'　'),'b','',v);}
 fact('决策时限','窗口结束后 '+delay(n.decision_delay_s));
 fact('目标时点',n.horizon_s===0?'当前窗口':'未来 '+delay(n.horizon_s));
 fact('真值声明',verification[d.observations.label?.verification]||'未提供');
 const issues=clear('issues');issues.hidden=!r.issues.length;
 for(const i of r.issues){
   const warn=i.severity==='WARN';
   const entry=add(issues,'article','issue'+(warn?' warn':''));
   const top=add(entry,'div','row between');
   add(top,'b','',(warn?'需留意　':'阻断原因　')+i.detail);
   add(top,'code','small',i.code+' · '+i.path);
   const action=add(entry,'p');
   add(action,'span','','建议处理　');action.append(i.action);
 }
 show('footprint','SHA256  '+r.review_sha256.slice(0,16)+'…');
}
function renderStats(d,r){
 const stats=clear('stats');
 function metric(name,count,note){
   const item=add(stats,'div','metric');
   add(item,'span','',name);add(item,'strong','',count);add(item,'span','',note);
 }
 const p=r.profile,s=r.search,obs=d.observations;
 metric('声明的来源',obs.sources.length+' 项',obs.bindings.length+' 个输入映射');
 metric('训练样本',p?p.records+' 条':'未核定',p?p.devices+' 台设备':'无可用训练摘要');
 metric('结构与预算可行',s?s.feasible_graphs+' 张':'未核定',s?'已检查 '+s.evaluated_graphs+' 张图':'未取得组网结果');
 metric('符合信息要求',s?s.compatible_graphs+' 张':'未核定',s?'列入候选 '+s.candidates.length+' 张':'待核对输入条件');
}
function renderRequirement(req,d,profile,c){
 const card=add(byId('requirements'),'section','grid requirement');
 function column(text){const col=add(card,'div');col.dataset.label=text;return col;}
 const input=column('01　现场输入');
 for(const name of req.channels){
   const sample=add(input,'div','sample');
   add(sample,'code','field',name);
   const bs=d.observations.bindings.filter(x=>x.channel===name);
   if(!bs.length)add(sample,'p','caption','未找到输入映射');
   for(const b of bs){
     add(sample,'p','sub',b.source+' / '+b.field);
     add(sample,'p','sub',tagLine(b));
   }
   const s=profile?.channels.find(x=>x.channel===name);
   if(s)add(sample,'p','caption','实测范围 '+fmt(s.min)+' 至 '+fmt(s.max)+' '+s.unit);
 }
 const target=column('02　任务所需信息');
 const title=add(target,'div','need-title');
 add(title,'h4','',info[req.information]);label(title,req.priority==='required'?'wait':'',req.priority==='required'?'必要':'偏好');
 add(target,'p','sub',req.rationale);
 const limits=['至少 '+req.min_samples+' 点'];
 if(req.min_hz>0)limits.push('采样率 ≥ '+fmt(req.min_hz)+' Hz');
 add(target,'small','',limits.join(' · '));
 const match=column('03　候选结构能力');
 const m=c?.matches.find(x=>x.id===req.id);
 const mt=add(match,'div');
 label(mt,m?(m.met?'good':'stop'):'',m?(m.met?'有对应路径':'未覆盖'):'尚未判定');
 add(match,'p','sub',d.capabilities.definitions[req.information]);
}
function renderCandidate(d,r,choice){
 const c=r.search?.candidates[choice];
 const cost=clear('cost');clear('requirements');const parts=clear('parts');
 byId('partDetails').hidden=!c;byId('partDetails').open=false;
 if(c){
   add(cost,'b','',c.parameters+' 个参数');
   add(cost,'span','','每样本估算 '+c.macs+' 次乘加');
   add(cost,'code','','图摘要 '+c.graph_sha256.slice(0,12));
   for(const name of new Set(c.components)){
     const def=d.capabilities.items.find(x=>x.id===name);
     if(!def)continue;
     const part=add(parts,'div','part');
     const title=add(part,'div','row');
     add(title,'code','',name);add(title,'small','',def.operations.join(' · '));
     add(part,'p','',def.mechanisms.join(''));
     add(part,'p','sub','可能损失　'+def.risks.join(''));
   }
 }else{
   add(cost,'span','',r.status==='NEEDS_SAMPLES'?'需提供训练样本。':'没有可用于比较的候选结构。');
 }
 for(const req of d.needs.requirements)renderRequirement(req,d,r.profile,c);
 show('limit',c?'候选仅按组件列出，可能含并行分支。存在计算路径，不代表模型会学到该信息或能识别故障。':'下游组件不能恢复现场从未采集的事实。先核对来源、时间和标签，再运行组网。');
}
function renderOverview(d,r){
 renderStats(d,r);
 const menu=clear('candidateSelect');
 const options=r.search?.candidates||[];
 menu.hidden=!options.length;
 options.forEach((c,i)=>menu.add(new Option('候选 '+(i+1)+'　'+c.components.join(' · '),String(i))));
 menu.onchange=()=>renderCandidate(d,r,menu.selectedIndex);
 renderCandidate(d,r,0);
}
function renderSources(d,r){
 const obs=d.observations,sig=clear('signals'),inventory=clear('inventory');
 if(!obs.bindings.length)add(sig,'p','sub','尚无通道映射。');
 for(const b of obs.bindings){
   const box=add(sig,'article','binding');
   const title=add(box,'div','row between');
   add(title,'code','field',b.channel);label(title,'',tagLine(b));
   add(box,'p','',b.source+' / '+b.field);
   add(box,'p','sub','声明的最大到达延迟 '+delay(b.max_delay_s));
   const s=r.profile?.channels.find(x=>x.channel===b.channel);
   if(s){
     add(box,'p','sub','实测 '+s.observations+' 点，均值 '+fmt(s.mean)+'，标准差 '+fmt(s.std)+' '+s.unit);
     if(s.constant_windows!=null)add(box,'p','sub','恒定窗口 '+s.constant_windows+' 个');
   }
 }
 show('sampleNote',obs.adapter==='historian'?'长表模式按采样点核对发生和到达时间。实测统计仅使用训练数据。':'索引模式依据每窗最晚到达记录核对时限，无法逐点验证到达延迟。');
 const lab=clear('label');
 const l=obs.label||{};
 const line=add(lab,'div','row');
 label(line,l.verification==='confirmed'?'good':'stop',verification[l.verification]||'未提供');
 add(line,'code','',l.source?l.source+' / '+l.field+' → '+d.needs.target:'未提供标签来源');
 add(lab,'p','sub',d.task.task.definition);
 add(lab,'p','sub','任务中的标签约定　'+d.task.task.label_source);
 add(lab,'p','explain','标签可在决策之后确认，仅用作监督。证据截止时间 '+obs.as_of_utc+'，缺少工单的窗口不能自动判定为正常。');
 for(const source of obs.sources){
   const entry=add(inventory,'article','source');
   const title=add(entry,'div','row');
   add(title,'h4','',sourceType[source.kind]);add(title,'code','',source.id);
   const uses=[];
   if(obs.bindings.some(b=>b.source===source.id))uses.push('输入');
   if(l.source===source.id)uses.push('标签');
   label(title,uses.length?'wait':'',uses.join(' / ')||'仅登记');
   add(entry,'p','sub',source.description);
   const labels=add(entry,'div','row');
   label(labels,'',forms[source.form]);
   label(labels,source.permission==='approved'?'good':'stop',permit[source.permission]);
   label(labels,'',supply[source.availability]);
 }
}
function pane(name){
 for(const b of document.querySelectorAll('[data-pane]')){
   const selected=b.dataset.pane===name;
   pressed(b,selected);byId(b.dataset.pane).hidden=!selected;
 }
}
function save(doc,source){
 const anchor=el('a');
 anchor.download=doc+'.json';
 anchor.href=URL.createObjectURL(new Blob([source],{type:'application/json;charset=utf-8'}));
 document.body.append(anchor);
 anchor.click();anchor.remove();setTimeout(()=>URL.revokeObjectURL(anchor.href),1000);
}
const cases=JSON.parse(byId('seed').textContent);
let current=null,openDoc='observations';
function selectDoc(doc){
 openDoc=doc;
 for(const b of document.querySelectorAll('[data-doc]'))pressed(b,b.dataset.doc===doc);
 const source=current.documents[doc];
 show('filename',doc+'.json');show('docNote',docs[doc][1]);
 show('documentBody',source);byId('documentBody').scrollTop=0;
 byId('download').onclick=()=>save(doc,source);
}
function selectCase(entry){
 current=entry;byId('caseSelect').value=entry.id;
 for(const b of document.querySelectorAll('.case'))pressed(b,b.dataset.case===entry.id);
 const d=Object.fromEntries(Object.entries(entry.documents).map(([k,v])=>[k,JSON.parse(v)]));
 renderHeader(entry.id,d,entry.review);
 renderOverview(d,entry.review);renderSources(d,entry.review);selectDoc(openDoc);
}
for(const c of cases){
 const status=c.review.status;
 const title=nameOf(c.id);
 const b=add(byId('cases'),'button','case');
 b.dataset.case=c.id;
 add(b,'span','dot '+tone[status]);
 const box=add(b,'div');
 add(box,'strong','',title);add(box,'small','',statusText[status]);
 b.onclick=()=>selectCase(c);
 byId('caseSelect').add(new Option(title+' · '+statusText[status],c.id));
}
byId('caseSelect').onchange=e=>selectCase(cases[e.target.selectedIndex]);
for(const btn of document.querySelectorAll('[data-pane]'))btn.onclick=()=>pane(btn.dataset.pane);
for(const [key,[name]] of Object.entries(docs)){
 const btn=add(byId('docs'),'button','',name);btn.dataset.doc=key;btn.onclick=()=>selectDoc(key);
}
selectCase(cases[0]);pane('overview');
</script>
</body>
</html>"""
