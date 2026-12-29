"""Offline inspection of mechanism graphs, hyperedges, evidence and channel policies."""
import json
import math

from .graph import verify
from .protocol import TYPES, UNDIRECTED


def _valid(g, p):
    """Check cross-references needed for display. The compiler owns semantic validation."""
    verify(g, "phm.autogen.information-graph.v1")
    verify(p, "phm.autogen.mechanism-policy.v1")
    if (g["id"] != p["id"] or p["graph_sha256"] != g["artifact_sha256"]
            or not all(type(g[k]) is str for k in ("title", "context", "split", "id"))):
        return False
    nodes, evidence, edges = g["nodes"], g["evidence"], g["edges"]
    for items in (nodes, evidence, edges):
        if (not isinstance(items, list) or not all(type(d["id"]) is str for d in items)
                or len(items) != len({d["id"] for d in items})):
            return False
    if not nodes or not all(n["type"] in ("entity", "channel") and isinstance(n["label"], str)
                            for n in nodes):
        return False
    ids = {n["id"] for n in nodes}
    channels = {n["id"] for n in nodes if n["type"] == "channel"}
    sources = {s["id"] for s in evidence}
    relations = {e["id"] for e in edges}
    for e in edges:
        if (not all(type(e[k]) is list and e[k] for k in ("inputs", "outputs", "evidence"))
                or not set(e["inputs"]+e["outputs"]) <= ids or not set(e["evidence"]) <= sources
                or e["kind"] not in TYPES or e["directed"] is not (e["kind"] not in UNDIRECTED)
                or e["status"] not in ("rule", "observed", "documented", "proposed")
                or not all(type(e[k]) is str for k in ("kind", "status", "condition", "note", "scope"))):
            return False
    targets = p["targets"]
    if (not isinstance(targets, list) or len(targets) != len(channels)
            or {t["channel"] for t in targets} != channels):
        return False
    for t in targets:
        if (not all(isinstance(t[k], list) for k in ("allowed", "blocked", "reason_edges"))
                or not set(t["reason_edges"]) <= relations
                or t["state"] not in ("ready", "review", "excluded", "no_inputs")
                or set(t["allowed"]+t["blocked"]) != channels
                or set(t["allowed"]).intersection(t["blocked"]) or t["channel"] not in t["blocked"]):
            return False
    return (all(isinstance(p[key], list) and set(p[key]) <= channels for key in ("excluded", "review_only"))
            and isinstance(p["mask_groups"], list) and all(isinstance(group, list) and set(group) <= channels
                                                          for group in p["mask_groups"])
            and isinstance(g["review"], list) and isinstance(g["exclude_fields"], list))


def _checks(graph, report):
    """Only show descriptive, matching, training-prefix formula residuals."""
    if (not isinstance(report, dict) or report["scope"] != "TRAIN_ONLY"
            or not isinstance(report["results"], list)
            or report.get("graph_sha256", graph["artifact_sha256"]) != graph["artifact_sha256"]):
        raise ValueError
    if "artifact_sha256" in report:
        verify(report, "phm.autogen.mechanism-checks.v1")
    units = {n["id"]: n["unit"] for n in graph["nodes"] if n["type"] == "channel"}
    remaining = {e["id"]: units[e["outputs"][0]] for e in graph["edges"] if "formula" in e}
    results = []
    for item in report["results"]:
        if (not isinstance(item, dict) or item["unit"] != remaining.pop(item["edge"])
                or item["status"] not in ("review", "unavailable")
                or type(item["rows"]) is not int or item["rows"] < 0):
            raise ValueError
        row = {k: item[k] for k in ("edge", "rows", "unit", "status", "mae")}
        row["opposite_sign_mae"] = item.get("opposite_sign_mae")
        for value in (row["mae"], row["opposite_sign_mae"]):
            if value is not None and (type(value) not in (float, int) or not math.isfinite(value) or value < 0):
                raise ValueError
        if row["status"] == "review" and (row["mae"] is None or not row["rows"]):
            raise ValueError
        if row["status"] == "unavailable" and (row["rows"] or row["mae"] is not None
                                               or row["opposite_sign_mae"] is not None):
            raise ValueError
        results.append(row)
    return dict(scope="TRAIN_ONLY", results=results)


def render(cases):
    """Embed graphs, policies and optional formula summaries. Keep all submitted text inert."""
    try:
        if not isinstance(cases, list) or not cases:
            raise ValueError
        rows = []
        for row in cases:
            graph, policy = row["graph"], row["policy"]
            if not _valid(graph, policy):
                raise ValueError
            display = dict(graph=graph, policy=policy)
            if row.get("checks") is not None:
                display["checks"] = _checks(graph, row["checks"])
            rows.append(display)
        encoded = json.dumps(rows, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    except (TypeError, ValueError, KeyError, OverflowError, RecursionError) as exc:
        raise ValueError("MECHANISM_VIEW_INVALID_INPUT") from exc
    safe = encoded.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    return _HTML.replace("/*DATA*/", safe)


_HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'none'; base-uri 'none'; form-action 'none'">
<title>工业设备机理与信息关系图 · AutoGen</title>
<style>
:root{--ink:#162e42;--blue:#1b527e;--teal:#006e64;--muted:#536e7e;--line:#d9e4e7;--fog:#f2f6f7;--amber:#98521c}
*{box-sizing:border-box;min-width:0}
body{margin:0;color:var(--ink);background:var(--fog);font:14px/1.55 system-ui,'PingFang SC','Microsoft YaHei',sans-serif;overflow-wrap:anywhere;font-variant-numeric:tabular-nums}
.wrap{width:min(1460px,95%);margin:auto}
header{background:linear-gradient(116deg,#10293d,#143f52 64%,#08534f);color:white}
header .wrap{padding:18px 0 21px}
h1,h2,h3,p{margin:0}
h1{font-size:clamp(21px,2vw,28px);font-weight:650;letter-spacing:.025em}
h2{font-size:16px}h3{font-size:14px}
small,.small{font-size:12px;color:var(--muted)}
.row,.bar,.spread{display:flex;align-items:center;flex-wrap:wrap;gap:8px}
.spread{justify-content:space-between}
header .brand{font:600 12px/1.4 ui-monospace,monospace;letter-spacing:.14em;color:#95eade}
header small{color:#d2e8e9}
.brand svg{height:20px;width:30px}
input,button,select{border:1px solid #cbdade;border-radius:7px;padding:6px 10px;max-width:100%;font:inherit;font-size:13px;color:inherit;background:white}
button,select,summary,[role=button]{cursor:pointer}
button:disabled{cursor:default;opacity:.5}
button:not(:disabled):hover,select:hover{border-color:#5ba59c}
button[aria-pressed=true]{background:#e6f7f3;color:var(--teal);font-weight:600;border-color:#88c9be}
:focus-visible{outline:3px solid #df9653;outline-offset:2px}
[hidden]{display:none!important}
#dataset{width:clamp(280px,30vw,440px);padding:8px 10px;color:#194353;font-size:15px;font-weight:650}
#facts{display:grid;grid-template-columns:repeat(5,1fr);padding:12px 0}
.fact{border-right:1px solid var(--line);padding:0 18px;display:flex;align-items:baseline;gap:9px;color:var(--muted);font-size:13px}
.fact:first-child{padding-left:0}.fact:last-child{border:none}
.fact strong{font-size:22px;color:var(--ink);line-height:1.3}
.fact:last-child strong{color:var(--amber)}
#explore{display:grid;grid-template-columns:minmax(0,2.1fr) minmax(337px,1fr);gap:14px;align-items:stretch}
section,aside{border:1px solid var(--line);border-radius:13px;background:#fff;box-shadow:0 2px 5px #14395403;padding:17px 18px}
section+section,main>section{margin-top:14px}
.index{display:inline-block;font:bold 12px ui-monospace,monospace;color:var(--teal);margin-right:9px}
#focus{max-width:min(35vw,375px);font-weight:600;color:var(--teal);background:#f5fcfa;border-color:#abd3cf}
#relation{width:100%;max-width:440px;flex:1}
#map{margin-top:12px;border:1px solid var(--line);border-radius:9px;background:radial-gradient(#dbe7e8 .8px,transparent 1px) 0 0/15px 15px,#f8fbfc;overflow:auto;max-height:560px}
#graph{display:block;width:100%}
#graph g[role=button]:hover rect,#graph g[role=button]:focus rect{stroke:#cb7322;stroke-width:2.2}
#graph g[role=button]:focus{outline:none}
#graph text{user-select:none}
#caption{padding:8px 0}
#legend{gap:15px;margin-top:11px}
#legend span::before{content:'';display:inline-block;width:8px;height:8px;border-radius:2px;margin-right:5px;background:var(--c)}
#legend span:nth-child(1){--c:#2266a3}#legend span:nth-child(2){--c:#008477}
#legend span:nth-child(3){--c:#a15d21}#legend span:nth-child(4){--c:#7757a3}
#trace{position:relative}
#detail{position:absolute;inset:52px 10px 15px 18px;overflow:auto;padding-right:9px}
#traceHead{border-bottom:1px solid var(--line);padding-bottom:9px}
#detail h3{margin:7px 0 3px}
#detail p{margin-top:6px}
#edgeId{color:var(--muted);font:12px/1.4 ui-monospace,monospace}
.evidence,.formula,.pairings{padding:10px 12px;border-radius:8px;background:#f1f6f8;margin-top:10px}
.evidence{border-left:3px solid #9ab5c2}
.evidence code{display:block;font:12px/1.45 ui-monospace,monospace;margin:4px 0}
.formula{background:#edf5ff;color:#1f4672}.formula b{display:block;font-size:15px}
.pill{background:#e4f4ef;color:var(--teal);border-radius:5px;padding:2px 7px;font-size:12px;font-weight:600}
.proposed,.warn{color:#995016;background:#fff1df}.observed{color:#1f548a;background:#e7f0fb}
.rule{color:#694a96;background:#f2ecfb}
#metrics{display:grid;grid-template-columns:repeat(2,1fr);gap:5px;margin-top:8px}
#metrics div{background:var(--fog);border-radius:6px;padding:6px 9px}
#metrics b{display:block}
#policy{border-top:1px solid var(--line);padding-top:11px;margin-top:12px}
#policy h3{color:var(--teal)}
summary{font-size:13px;font-weight:600}
details{margin-top:9px}
.tags{display:flex;gap:5px;flex-wrap:wrap;margin-top:7px}
.tags button,.tags span{padding:4px 8px;font-size:12px}
.tags button{font-family:ui-monospace,monospace;text-align:left}
#query{min-width:180px;width:clamp(180px,25vw,330px)}
.scroller{overflow:auto;margin-top:12px}
table{width:100%;border-collapse:collapse;text-align:left;min-width:795px}
th,td{padding:9px 10px;border-bottom:1px solid #e5edef;font-size:13px}
th{font-size:12px;color:#426173;background:#eff5f6}
td:nth-child(1){width:14%}td:nth-child(2){width:35%}td:nth-child(3){width:12%}td:nth-child(4){width:14%}
tr.chosen td{background:#edf9f6}
td button{color:var(--teal);font-weight:600;border:none;text-align:left;padding:0;background:none}
td button:hover{text-decoration:underline}
#pager{margin-top:12px}
#review .entry{padding:9px 0;border-top:1px solid var(--line)}
#review .entry:first-child{margin-top:10px}
#method{margin:10px 0 5px}
footer{margin:15px 0 24px;color:var(--muted);font-size:12px}
@media(max-width:1040px){
 #explore{grid-template-columns:1fr}
 #detail{position:static;max-height:550px;padding-top:6px}
 #focus{max-width:54vw}
 #bar{width:100%}
 #query{flex:1}
}
@media(max-width:680px){
 .wrap{width:94%}header .wrap{padding:13px 0}
 header .spread>div:last-child,#dataset{width:100%}
 #facts{padding:10px 0}
 .fact{display:block;padding:0 4px;text-align:center;font-size:11px}
 .fact strong{display:block;font-size:19px}
 section,aside{padding:13px}
 #explore{gap:10px}main>section{margin-top:10px}
 #focus{max-width:100%;width:100%}
 #map{max-height:520px}
 #legend{gap:6px 10px}
 #query{width:100%;flex-basis:100%}
 #bar select{flex:1}
}
</style>
</head>
<body>
<header><div class="wrap spread">
<div><div class="brand row"><svg viewBox="0 0 34 20" aria-hidden="true"><path d="M4 11 17 4 30 15 4 11" stroke="currentColor" fill="none" stroke-width="1.5"/><g fill="currentColor"><circle cx="4" cy="11" r="3"/><circle cx="17" cy="4" r="3"/><circle cx="30" cy="15" r="3"/></g></svg>AUTOGEN / PHM　V10</div>
<h1>工业设备机理与信息关系图</h1></div>
<div><label for="dataset"><small id="caseCount"></small></label><br><select id="dataset"></select></div>
</div></header>
<main class="wrap">
<div id="facts"></div>
<div id="explore">
<section id="canvas">
<div class="spread"><h2><span class="index">01</span>节点邻域</h2>
<div class="bar"><select id="focus" aria-label="当前节点"></select><button id="reset">复位</button></div></div>
<div id="legend" class="row small"><span>设备 / 系统</span><span>测点 / 信号</span><span>待验证</span><span>策略</span></div>
<div id="map"><svg id="graph" role="group" aria-label="节点邻接图，选择节点切换焦点，选择关系查看依据"></svg></div>
<div id="caption" class="small" aria-live="polite"></div>
<div class="row"><button id="back" aria-label="上一条邻接关系">‹</button>
<select id="relation" aria-label="选择与当前节点相连的关系"></select>
<button id="forward" aria-label="下一条邻接关系">›</button><button id="compact" aria-pressed="false">仅选中关系</button></div>
<div id="policy"></div>
</section>
<aside id="trace"><div id="traceHead" class="spread"><h2><span class="index">02</span>证据追溯</h2><span id="status" class="pill"></span></div><div id="detail" aria-live="polite"></div></aside>
</div>
<section>
<div class="spread"><h2><span class="index">03</span>关系索引</h2><div class="bar" id="bar">
<input id="query" type="search" placeholder="搜索测点、设备、关系或证据" aria-label="搜索关系">
<select id="kind" aria-label="按关系类型筛选"></select>
<select id="scope" aria-label="按证据范围筛选"></select>
</div></div>
<div class="scroller"><table><thead><tr><th>关系 · 点击定位</th><th>参与节点</th><th>依据</th><th>范围</th><th>适用条件</th></tr></thead>
<tbody id="records"></tbody></table></div>
<div id="pager" class="spread"><span class="small" id="match"></span><div class="bar"><button id="prev">上一页</button><button id="next">下一页</button></div></div>
</section>
<section><h2><span class="index">04</span>使用边界与复核</h2>
<p id="method"></p><p id="split" class="small"></p>
<details><summary id="reviewTitle"></summary><div id="review"></div></details>
<details><summary>遮挡组与排除字段</summary><div id="groups"></div></details>
<details><summary>图与策略摘要</summary><div id="digest" class="small"></div></details>
</section>
<footer>本页为离线研究视图。箭头表示记录的依赖方向，虚线表示无向关系。统计相关不能证明物理因果，模型输入的实际可用性仍需现场核实。</footer>
</main>
<script type="application/json" id="seed">/*DATA*/</script>
<script>
'use strict';
const $=id=>document.getElementById(id);
const cases=JSON.parse($('seed').textContent);
const kinds={contains:'设备组成',measures:'测点归属',transfer:'物理传递',control:'控制关系',derives:'数值派生',association:'统计关联',alias:'近重复 / 同值',mask:'成组遮挡'};
const statuses={documented:'文档依据',observed:'观测证据',proposed:'待验证',rule:'策略约定'};
const scopes={REFERENCE:'参考资料',TRAIN_ONLY:'仅训练段',RETROSPECTIVE:'事后回顾',PROPOSED:'拟议'};
const roles={sensor:'传感器',status:'状态',command:'命令',setpoint:'设定值',derived:'派生量',context:'工况',unknown:'待确认'};
const states={ready:'可供复核',review:'需核对',excluded:'已排除',no_inputs:'无可用输入'};
const bases={document:'文档',observation:'观测',hypothesis:'假设',policy:'策略'};
const metrics={r:'原值相关',pairs:'有效配对数',difference_r:'差分相关',scale:'判定依据',slow_r:'慢变相关',difference_pairs:'差分配对数',
 slow_groups:'慢变组数',slow_method:'慢变分组',rmse_sd:'均方根误差 / 标准差',max_error_sd:'最大误差 / 标准差'};
const scales={exact:'同值',near:'高度接近',level:'原值',increment:'差分',both:'原值和差分',slow:'慢变',segment:'按片段',block32:'每 32 行'};
const colors={documented:'#117569',observed:'#2c65a0',proposed:'#9a551c',rule:'#76539a'};
const tr=(obj,k)=>Object.hasOwn(obj,k)?obj[k]:k;
const num=x=>typeof x==='number'?Number(x.toPrecision(6)).toString():'—';
function el(container,tag,text,cls){
 const n=document.createElement(tag);
 if(text!==undefined)n.textContent=text;
 if(cls)n.className=cls;
 container.append(n);return n;
}
function button(box,label,action){
 const b=el(box,'button',label);b.onclick=action;return b;
}
function replaceOptions(s,items){
 s.replaceChildren();for(const [k,v] of items)s.add(new Option(v,k));
}
const members=e=>[...e.inputs,...e.outputs];
const summary=e=>e.directed?e.inputs.join(' + ')+' → '+e.outputs.join(' + '):members(e).join(' · ');
let g,p,nodes,edges,refs,targets,checks,adj,anchor,active,local,compact=false,page=0;
const present=id=>nodes.get(id).label+'  ·  '+id;
const focusPreferred=e=>e.outputs[0];
function nodeTags(box,ids,go=false){
 const row=el(box,'div',undefined,'tags');
 if(!ids.length)el(row,'span','无','small');
 for(const k of ids){
  const b=button(row,k,()=>{focusOn(k);if(go)$('canvas').scrollIntoView({block:'start'})});
  b.title=present(k);
 }
}
function list(box,label,ids,go=false){
 const d=el(box,'details');el(d,'summary',label+' · '+ids.length);nodeTags(d,ids,go);
}
function showPolicy(){
 const box=$('policy');box.replaceChildren();
 const n=nodes.get(anchor),t=targets.get(anchor);
 const top=el(box,'div',undefined,'spread');
 el(top,'h3',n.label);
 el(top,'span',t?tr(states,t.state):'设备 / 系统','pill '+(t&&t.state!=='ready'?'warn':''));
 const info=t?[tr(roles,n.role),n.unit,num(n.hz)+' Hz',n.quantity,n.source_type].filter(Boolean):[n.kind];
 el(box,'p',[anchor,...info].join('  ·  '),'small');
 if(!t){
  list(box,'直接相连的节点',[...new Set(local.flatMap(members).filter(id=>id!==anchor))]);return;
 }
 const hidden=new Set(p.mask_groups.filter(group=>group.includes(anchor)).flat());hidden.delete(anchor);
 if(hidden.size){el(box,'p','需要同时遮挡的通道','small');nodeTags(box,[...hidden]);}
 const panel=el(box,'details');
 el(panel,'summary','同刻重建　候选 '+t.allowed.length+' 路　·　阻断 '+t.blocked.length+' 路');
 el(panel,'p','阻断列表包含目标本身。此处仅列出同刻信息可见性，未评价预测效果。','small');
 el(panel,'h3','阻断通道');nodeTags(panel,t.blocked);
 el(panel,'h3','候选通道');nodeTags(panel,t.allowed);
 if(t.reason_edges.length){
  el(panel,'h3','策略依据');
  const row=el(panel,'div',undefined,'tags');
  for(const k of t.reason_edges)button(row,k,()=>jump(edges.get(k)));
 }
}
function formula(box,e){
 const f=e.formula,b=el(box,'div',undefined,'formula');
 if(f.op==='water_heat'){
  el(b,'b','Q = '+(f.sign<0?'−':'')+'ρ cₚ V̇ (T回 − T供)');
  el(b,'div','ρ = '+f.rho_kg_m3+' kg/m³　cₚ = '+f.cp_j_kg_k+' J/(kg·K)','small');
  el(b,'div','输入依次为流量、回水温度、供水温度。需核对单位和符号。','small');
 }else{
  const scale=['°F','degF'].includes(nodes.get(e.inputs[0]).unit)?' × 5/9':'';
  const equations={sum:'y = x₁ + x₂',difference:'y = x₁ − x₂',temperature_span:'ΔT = (T₁ − T₂)'+scale,dc_power:'P = U × I'};
  el(b,'b',tr(equations,f.op));
  el(b,'div','依次代入上方输入，输出单位为 '+nodes.get(e.outputs[0]).unit+'。','small');
 }
 const c=checks.get(e.id);
 if(!c)return;
 const line=el(box,'div',undefined,'evidence');line.id='checks';
 el(line,'b','仅训练段 · '+c.rows+' 行');
 if(c.status==='review'){
  el(line,'div','声明公式 MAE　'+num(c.mae)+' '+c.unit);
  if(c.opposite_sign_mae!==null)el(line,'div','反号对照 MAE　'+num(c.opposite_sign_mae)+' '+c.unit);
  el(line,'div','平均绝对误差仅供复核，不自动修改公式或确认机理。','small');
 }else el(line,'div','没有可用的残差核对结果。','small');
}
function details(){
 const box=$('detail');box.replaceChildren();box.scrollTop=0;
 const e=active;
 $('status').textContent=e?tr(statuses,e.status):'未连接';
 $('status').className='pill '+(e?e.status:'');
 if(!e){el(box,'p','当前节点没有已声明或检出的关系。可切换节点或检查来源。');return;}
 el(box,'h3',tr(kinds,e.kind)+'　·　'+tr(scopes,e.scope));
 el(box,'div',e.id).id='edgeId';
 el(box,'p',e.note);
 el(box,'p','适用条件　'+e.condition,'small');
 if(e.domain)el(box,'p','机理领域　'+e.domain,'small');
 if(e.when)el(box,'p','同时满足　'+e.when.map(p=>p.channel+' '+({eq:'=',lt:'<',le:'≤',gt:'>',ge:'≥'})[p.op]+' '+p.value+' '+p.unit).join(' 且 '),'small');
 if(e.lag_steps!==undefined)el(box,'p','滞后　'+e.lag_steps+' 步','small');
 const pair=el(box,'div',undefined,'pairings');
 el(pair,'small',e.directed?'依赖方向 · 依声明顺序':'无向关系 · 同组成员');
 el(pair,'div',summary(e));
 if(e.formula)formula(box,e);
 if(e.metrics){
  const grid=el(box,'div');grid.id='metrics';
  for(const [k,v] of Object.entries(e.metrics)){
   const cell=el(grid,'div');el(cell,'small',tr(metrics,k));
   el(cell,'b',k==='scale'||k==='slow_method'?tr(scales,v):typeof v==='number'?num(v):v===null?'—':JSON.stringify(v));
  }
 }
 el(box,'h3','来源记录 · '+e.evidence.length);
 for(const k of e.evidence){
  const r=refs.get(k),card=el(box,'div',undefined,'evidence');
  el(card,'b',tr(bases,r.kind)+'　·　'+tr(scopes,r.scope));
  el(card,'code',k+'　'+r.source);
  el(card,'div',r.note,'small');
  if(r.sha256){const h=el(card,'details');el(h,'summary','来源 SHA-256');el(h,'code',r.sha256);}
 }
}

// Each relation is rendered exactly once per neighborhood. Its labelled hub
// keeps multiple ports together, even when the focused member is an input.
function svg(box,tag,attrs={},text){
 const n=document.createElementNS('http://www.w3.org/2000/svg',tag);
 for(const [k,v] of Object.entries(attrs))n.setAttribute(k,v);
 if(text!==undefined)n.textContent=text;
 box.append(n);return n;
}
function label(group,x,y,value,size,color,bold,width,mono=false){
 const node=svg(group,'text',{x,y,fill:color,'font-size':size,'font-weight':bold?'600':'400',
   'font-family':mono?'ui-monospace,monospace':'inherit','text-anchor':'middle'},value);
 if(node.getComputedTextLength()>width){
  const a=Array.from(value);let lo=0,hi=a.length;
  while(lo+1<hi){
   const mid=Math.floor((lo+hi)/2);node.textContent=a.slice(0,mid).join('')+'…';
   if(node.getComputedTextLength()<=width)lo=mid;else hi=mid;
  }
  node.textContent=a.slice(0,lo).join('')+'…';
 }
}
function clickBox(box,caption,action,attrs){
 const group=svg(box,'g',{...attrs,tabindex:0,role:'button','aria-label':caption});
 svg(group,'title',{},caption);
 group.onclick=action;
 group.onkeydown=ev=>{if(ev.key==='Enter'||ev.key===' '){ev.preventDefault();action()}};
 return group;
}
function drawNode(layer,k,x,y,w,origin){
 const n=nodes.get(k),isChannel=n.type==='channel';
 const group=clickBox(layer,present(k),()=>{focusOn(k,origin);$('focus').focus({preventScroll:true})},{'data-node':k});
 const color=isChannel?'#006e64':'#225f93',focused=k===anchor;
 svg(group,'rect',{x:x-w/2,y:y-28,rx:8,width:w,height:56,fill:focused?color:isChannel?'#f1fbf8':'#eff6fd',stroke:focused?color:isChannel?'#80bfb3':'#89adcd'});
 const main=focused?'white':color,secondary=focused?'#e2f5f6':'#526b7a';
 label(group,x,y-4,n.label,13,main,true,w-10);
 label(group,x,y+15,k,11,secondary,false,w-10,true);
}
function drawHub(layer,e,x,y,w){
 const group=clickBox(layer,tr(kinds,e.kind)+' · '+e.id,()=>choose(e),{'data-relation':e.id,'aria-pressed':e===active});
 const color=colors[e.status]||colors.documented;
 svg(group,'rect',{x:x-w/2,y:y-23,rx:20,width:w,height:46,fill:e===active?color:'white',stroke:color,'stroke-width':e===active?2:1.2});
 label(group,x,y-2,tr(kinds,e.kind),13,e===active?'white':color,true,w-10);
 label(group,x,y+13,tr(statuses,e.status),11,e===active?'white':color,false,w-10);
}
function wire(layer,e,d,head){
 const color=colors[e.status]||colors.documented;
 const style={d,fill:'none',stroke:color,'stroke-width':e===active?1.85:1.3,'stroke-linejoin':'round'};
 if(!e.directed)style['stroke-dasharray']='4 4';
 else style['marker-'+head]='url(#tip-'+e.status+')';
 svg(layer,'path',style);
}
function curve(a,x,b,y){
 const m=(a+b)/2;
 return 'M '+a+' '+x+' C '+m+' '+x+' '+m+' '+y+' '+b+' '+y;
}
function landscape(w,paths,lines,boxes){
 const side=Math.min(258,Math.floor(w*.302)),mid=Math.min(154,Math.floor(w*.19));
 const gutter=(w-side*2-mid)/4;
 const x1=gutter+side/2,x2=w/2,x3=w-x1;
 const spans=paths.map(p=>Math.max(98,p.others.length*68+12));
 const h=Math.max(230,spans.reduce((a,b)=>a+b,0)+18);
 const cy=h/2;
 let cursor=(h-spans.reduce((a,b)=>a+b,0))/2;
 paths.forEach(({edge:e,others},i)=>{
  const y=cursor+spans[i]/2;
  const ports=others.length;
  others.forEach((k,j)=>{
   const ly=y+(j-(ports-1)/2)*68;
   const head=e.inputs.includes(k)?'end':'start';
   wire(lines,e,curve(x1+side/2,ly,x2-mid/2,y),head);
   drawNode(boxes,k,x1,ly,side,e);
  });
  wire(lines,e,curve(x2+mid/2,y,x3-side/2,cy),e.inputs.includes(anchor)?'start':'end');
  drawHub(boxes,e,x2,y,mid);cursor+=spans[i];
 });
 drawNode(boxes,anchor,paths.length?x3:x2,cy,side,active);
 return h;
}
// On narrow devices put one full hyperedge on a vertical bus. All ports
// remain reachable through the relation picker and node selector.
function portrait(w,lines,boxes){
 const e=active,x=w/2,side=Math.min(w-70,292);
 if(!e){drawNode(boxes,anchor,x,100,side,null);return 200;}
 const hubY=64*e.inputs.length+38,mid=Math.min(155,w-78);
 const h=(e.inputs.length+e.outputs.length)*64+76;
 for(const [i,ids] of [e.inputs,e.outputs].entries()){
  const turn=i===0?-1:1,stop=x+turn*side/2,rail=x+turn*(side/2+16);
  ids.forEach((id,j)=>{
   const y=(i===0?38:hubY+64)+j*64;
   wire(lines,e,'M '+stop+' '+y+' H '+rail+' V '+hubY+' H '+(x+turn*mid/2),i===0?'end':'start');
   drawNode(boxes,id,x,y,side,e);
  });
 }
 drawHub(boxes,e,x,hubY,mid);
 return h;
}
function draw(){
 const root=$('graph'),w=Math.max(210,$('map').clientWidth);
 root.replaceChildren();
 const defs=svg(root,'defs'),lines=svg(root,'g'),boxes=svg(root,'g');
 for(const [k,c] of Object.entries(colors)){
  const marker=svg(defs,'marker',{id:'tip-'+k,orient:'auto-start-reverse',markerWidth:8,markerHeight:8,refX:7,refY:4,markerUnits:'userSpaceOnUse'});
  svg(marker,'path',{d:'M 0 0 L 8 4 L 0 8 Z',fill:c});
 }
 const narrow=w<560,paths=[];
 let resolved=0;
 if(active){
  const ranked=[active,...local.filter(e=>e!==active)];
  for(const edge of ranked){
   const others=members(edge).filter(k=>k!==anchor);
   if(paths.length&&(compact||narrow||paths.length>=4||resolved+others.length>6))break;
   paths.push({edge,others});resolved+=others.length;
  }
 }
 const h=narrow?portrait(w,lines,boxes):landscape(w,paths,lines,boxes);
 root.setAttribute('viewBox','0 0 '+w+' '+h);root.setAttribute('height',h);
 $('compact').disabled=narrow||local.length<=1;
 $('compact').setAttribute('aria-pressed',String(compact||narrow));
 $('caption').textContent='当前显示 '+paths.length+' / '+local.length+' 条邻接关系。点击节点切换焦点，点击关系查看证据。虚线无向。';
}
function choose(e){
 active=e;$('relation').value=e?.id||'';
 $('map').scrollTop=0;
 draw();details();table();
}
function focusOn(k,preferred){
 anchor=k;$('focus').value=k;
 local=adj.get(k);
 replaceOptions($('relation'),local.map((e,i)=>[e.id,(i+1)+' · '+tr(kinds,e.kind)+'　'+summary(e)]));
 if(!local.length)$('relation').add(new Option('无邻接关系',''));
 $('relation').disabled=!local.length;
 $('back').disabled=$('forward').disabled=local.length<2;
 showPolicy();choose(local.includes(preferred)?preferred:local[0]);
}
function jump(e){
 focusOn(focusPreferred(e),e);
 $('canvas').scrollIntoView({block:'start'});
}
function initial(){
 const e=g.edges.find(r=>r.kind==='derives'&&r.formula)||g.edges.find(r=>r.kind==='derives')
  ||g.edges.find(r=>r.kind==='alias')||g.edges.find(r=>!['contains','measures'].includes(r.kind))||g.edges[0];
 focusOn(e?focusPreferred(e):g.nodes[0].id,e);
}
function sourceMatches(e,q){
 return !q||[e.id,e.note,e.condition,...members(e).map(present),...e.evidence.map(k=>refs.get(k).source+' '+k)]
  .some(t=>String(t).toLowerCase().includes(q));
}
function table(){
 const q=$('query').value.trim().toLowerCase(),kind=$('kind').value,scope=$('scope').value;
 const result=g.edges.filter(e=>(!kind||e.kind===kind)&&(!scope||e.scope===scope)&&sourceMatches(e,q));
 const box=$('records'),size=10;box.replaceChildren();
 const count=Math.max(1,Math.ceil(result.length/size));
 page=Math.min(count-1,Math.max(0,page));
 for(const e of result.slice(page*size,page*size+size)){
  const row=el(box,'tr');if(e===active)row.className='chosen';
  const td=el(row,'td');
  button(td,tr(kinds,e.kind),()=>jump(e));el(td,'div',e.id,'small');
  el(row,'td',summary(e));
  el(el(row,'td'),'span',tr(statuses,e.status),'pill '+e.status);
  el(row,'td',tr(scopes,e.scope));el(row,'td',e.condition);
 }
 if(!result.length)el(el(box,'tr'),'td','没有符合条件的关系。').colSpan=5;
 $('match').textContent=result.length+' 条关系　·　第 '+(page+1)+' / '+count+' 页';
 $('prev').disabled=!page;$('next').disabled=page+1>=count;
}
function showReview(){
 $('method').textContent=g.context;
 $('split').textContent='数据划分　'+g.split;
 $('reviewTitle').textContent='待核对项 · '+g.review.length;
 const box=$('review');box.replaceChildren();
 for(const row of g.review){
  const entry=el(box,'div',undefined,'entry');
  el(entry,'span',row.code,'pill warn');
  if(nodes.has(row.subject))button(entry,row.subject,()=>{focusOn(row.subject);$('canvas').scrollIntoView()});
  else if(edges.has(row.subject))button(entry,row.subject,()=>jump(edges.get(row.subject)));
  else el(entry,'b','　'+row.subject);
  el(entry,'div',row.note);
 }
 if(!g.review.length)el(box,'p','没有列出的复核项。','small');
 const how=$('groups');how.replaceChildren();
 for(const group of p.mask_groups)nodeTags(how,group,true);
 list(how,'排除通道',p.excluded,true);
 list(how,'待复核通道',p.review_only,true);
 el(how,'p','单独排除的字段　'+(g.exclude_fields.join(' · ')||'无'),'small');
 const receipt=$('digest');receipt.replaceChildren();
 for(const [k,v] of [['图',g],['策略',p]])el(receipt,'p',k+' SHA-256　'+(v.artifact_sha256||'未提供'));
}
function select(i){
 g=cases[i].graph;p=cases[i].policy;
 checks=new Map((cases[i].checks?.results||[]).map(row=>[row.edge,row]));
 $('dataset').value=String(i);
 nodes=new Map(g.nodes.map(n=>[n.id,n]));edges=new Map(g.edges.map(e=>[e.id,e]));
 refs=new Map(g.evidence.map(s=>[s.id,s]));targets=new Map(p.targets.map(t=>[t.channel,t]));
 adj=new Map(g.nodes.map(n=>[n.id,[]]));
 for(const e of g.edges)for(const k of members(e))adj.get(k).push(e);
 const facts=$('facts');facts.replaceChildren();
 for(const [key,count] of [['实体',nodes.size-targets.size],['通道',targets.size],['关系',edges.size],['遮挡组',p.mask_groups.length],['复核项',g.review.length]]){
  const f=el(facts,'div',undefined,'fact');el(f,'strong',count);el(f,'span',key);
 }
 replaceOptions($('focus'),g.nodes.map(n=>[n.id,(n.type==='entity'?'设备 · ':'通道 · ')+present(n.id)]));
 for(const [id,field,label,map] of [['kind','kind','全部关系',kinds],['scope','scope','全部范围',scopes]]){
  replaceOptions($(id),[['',label],...[...new Set(g.edges.map(e=>e[field]))].map(k=>[k,tr(map,k)])]);
 }
 compact=false;page=0;$('query').value='';initial();showReview();
}
$('caseCount').textContent='数据集选择　/　'+cases.length+' 份图谱';
replaceOptions($('dataset'),cases.map(({graph},i)=>[String(i),graph.title]));
$('dataset').onchange=()=>select(Number($('dataset').value));
$('focus').onchange=()=>focusOn($('focus').value);
$('relation').onchange=()=>choose(edges.get($('relation').value));
$('reset').onclick=()=>select(Number($('dataset').value));
$('compact').onclick=()=>{compact=!compact;draw()};
for(const [id,step] of [['back',-1],['forward',1]])$(id).onclick=()=>choose(local[(local.indexOf(active)+step+local.length)%local.length]);
$('query').oninput=$('kind').onchange=$('scope').onchange=()=>{page=0;table()};
$('prev').onclick=()=>{page--;table()};$('next').onclick=()=>{page++;table()};
select(0);
window.addEventListener('resize',draw);
</script>
</body>
</html>"""
