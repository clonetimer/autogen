"""Render an offline, read-only inspector for a neural composition plan."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from phm_design.industrial_contracts.json_io import read_json
from phm_design.io import digest


_KINDS = ("data", "task", "components", "strategy")


def _document(obj):
    # Preserve JSON number spelling on download, including integral floats.
    return json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def _summary(report, hashes):
    """Keep fold scores only. Do not copy predictions, raw samples or weights."""
    if not report:
        return {}
    if "study_sha256" in report and digest({
            k: v for k, v in report.items() if k not in ("study_sha256", "plan")
    }) != report["study_sha256"]:
        raise ValueError("VIEWER_STUDY_DIGEST")
    selected = report.get("selected_graph_sha256")
    if selected is not None and selected not in hashes:
        raise ValueError("VIEWER_SELECTED_GRAPH_MISMATCH")
    scores = {}
    for candidate in report.get("candidates", []):
        key = candidate["graph_sha256"]
        if key not in hashes or key in scores:
            raise ValueError("VIEWER_CANDIDATE_MISMATCH")
        scores[key] = {
            "worst": candidate.get("worst_score"), "macro": candidate.get("macro_score"),
            "folds": [{"device": row["physical_id"], "score": row["score"],
                       **{k: row[k] for k in ("recall", "specificity", "balanced_accuracy") if k in row}}
                      for row in candidate.get("folds", [])],
        }
    return {"selected": selected, "scores": scores, "macro_metric": report.get("macro_metric")}


def render(cards, plan, report=None):
    """Create a self-contained HTML file without loading the training backend."""
    if "cards_sha256" in plan and digest(cards) != plan["cards_sha256"]:
        raise ValueError("VIEWER_CARDS_MISMATCH")
    if "plan_sha256" in plan and digest({
            k: v for k, v in plan.items() if k != "plan_sha256"}) != plan["plan_sha256"]:
        raise ValueError("VIEWER_PLAN_DIGEST")
    candidates = plan["candidates"]
    hashes = {spec["graph_sha256"] for spec in candidates}
    if len(hashes) != len(candidates) or any(
            digest(spec["graph"]) != spec["graph_sha256"] for spec in candidates):
        raise ValueError("VIEWER_GRAPH_IDENTITY")
    if report and report.get("plan_sha256") and report["plan_sha256"] != plan.get("plan_sha256"):
        raise ValueError("VIEWER_PLAN_MISMATCH")
    payload = {
        "cards": {key: _document(cards[key]) for key in _KINDS},
        "plan": {k: plan.get(k) for k in (
            "plan_sha256", "devices", "records", "planned_fit_calls", "evaluated_graphs",
            "feasible_graphs", "deferred_graphs", "proposal_limit_reached", "method")},
        "excluded": plan.get("excluded", []),
        "candidates": [{**spec, "graph": _document(spec["graph"])} for spec in candidates],
        "review": _summary(report, hashes),
    }
    source = json.dumps(payload, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    source = source.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    return _PAGE.replace("/*PAYLOAD*/", source)


def main(argv=None):
    parser = argparse.ArgumentParser(description="生成离线网络结构检查器")
    parser.add_argument("--cards", type=Path, required=True, help="四份描述文件所在目录")
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--report", type=Path, help="与计划匹配的训练报告，可省略")
    parser.add_argument("--output", type=Path, required=True, help="新建 HTML 文件")
    args = parser.parse_args(argv)
    try:
        cards = {name: read_json(args.cards / (name + ".json")) for name in _KINDS}
        html = render(cards, read_json(args.plan), read_json(args.report) if args.report else None)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(html)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.error(str(exc))


_PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'none'; base-uri 'none'; form-action 'none'">
<title>AutoGen · 网络结构检查器</title>
<style>
:root{--ink:#142c45;--muted:#52697e;--line:#dce4e9;--teal:#006d65;--mint:#e3f6f1;--bg:#f1f5f8;--paper:white}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.55 system-ui,"Microsoft YaHei",sans-serif;overflow-wrap:anywhere}
h1,h2,h3,p,pre,dl,dd{margin:0}
h1{font-size:clamp(22px,2.3vw,31px);letter-spacing:.02em}h2{font-size:17px}h3{font-size:14px}
button,select{font:inherit;color:inherit;border:1px solid var(--line);border-radius:8px;background:var(--paper);padding:9px 14px;cursor:pointer}
button:hover{background:#f0f8fa;border-color:#90b6bb}button:focus-visible,select:focus-visible,summary:focus-visible{outline:3px solid #f1ac44;outline-offset:2px}
[hidden]{display:none!important}
.mono,code,pre,.kpi strong{font-family:ui-monospace,"Cascadia Mono","SFMono-Regular",Consolas,monospace;font-variant-numeric:tabular-nums}
.wrap{max-width:1500px;padding:0 3.3%;margin:auto}
.row{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:10px}
.row>*{min-width:0}
header{background:linear-gradient(115deg,#11263d 15%,#14344d 64%,#0c5055);color:white}
header .wrap{padding-top:23px;padding-bottom:20px}
.brand{display:flex;align-items:center;gap:9px;font:bold 12px monospace;letter-spacing:2px;color:#8be2ce;margin-bottom:8px}
#subtitle{font-size:13px;max-width:780px;color:#e2eef6;margin-top:4px}
.tag{font-size:12px;border-radius:5px;background:#eef3f7;padding:3px 7px;white-space:nowrap;display:inline-block}
header .tag{color:#e2fff6;background:#ffffff13;border:1px solid #ffffff39}
nav{background:white;border-bottom:1px solid var(--line)}
.nav{display:flex;align-items:center;gap:24px}
.nav button{padding:14px 1px;border-radius:0;border:none;border-bottom:3px solid transparent;font-weight:600;color:var(--muted)}
.nav button[aria-pressed=true]{color:var(--teal);border-bottom-color:var(--teal)}
#project{margin-left:auto;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
main.wrap{padding-top:18px;padding-bottom:25px}
.muted,small{color:var(--muted);font-size:12px}
.note{font-size:13px;color:var(--muted);margin:9px 0 0}
.panel{background:white;border:1px solid var(--line);border-radius:13px;min-width:0;box-shadow:0 2px 3px #13273905}
.pad{padding:18px}.rule{border-bottom:1px solid var(--line);padding:15px 17px}
.action{background:var(--teal);color:white;border:1px solid var(--teal);font-weight:600}
.action:hover{background:#07574f;color:white}
.pill{color:var(--teal);background:var(--mint);font-weight:600}
.kpis{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));padding:16px 0;margin-bottom:15px}
.kpi{padding:0 20px;border-left:1px solid var(--line);display:grid;gap:4px;align-content:space-between}
.kpi:first-child{border-left:none}.kpi strong{font-size:23px;line-height:1.25}
.bar{background:#e8eef1;height:4px;border-radius:8px;margin-top:4px;overflow:hidden}
.bar span{display:block;height:100%;background:#138579;border-radius:8px}
.workspace{display:grid;grid-template-columns:minmax(215px,22%) minmax(335px,1fr) minmax(276px,27%);gap:15px;align-items:start}
.choicebox{max-height:705px;overflow-y:auto;padding:8px;display:grid;gap:5px}
.choice{width:100%;text-align:left;border-color:transparent;display:grid;gap:6px;padding:11px;min-width:0}
.choice[aria-pressed=true]{border-color:#70b1a8;background:#effaf7;box-shadow:inset 3px 0 var(--teal)}
.choice .row{gap:4px}.choice strong{font-size:13px}.choice small{display:block}
.route{font-size:13px;line-height:1.45}.small{font-size:12px;padding:7px 10px}
#shortlist{display:none;width:100%;margin-bottom:14px}
#shortlist select{min-width:0;width:100%;display:block}
#diagram{--h:72px;position:relative;background:radial-gradient(#d7e4ea 1px,transparent 1px) 0 0/16px 16px,#f9fbfc;overflow:hidden}
#diagram svg{position:absolute;top:0;left:0;width:100%;height:100%;pointer-events:none}
.block{position:absolute;transform:translateX(-50%);height:var(--h);width:min(225px,72%);text-align:left;padding:7px 12px 7px 14px;display:grid;align-content:center;border:1px solid #bfd2df;box-shadow:0 3px 5px #173b510d;border-radius:9px}
.block:before{content:"";position:absolute;width:4px;top:10px;bottom:10px;left:-1px;background:var(--accent);border-radius:3px}
.split{width:min(202px,44%)}
.block strong{overflow:hidden;white-space:nowrap;text-overflow:ellipsis;font:600 15px/1.4 ui-monospace,monospace}
.block small,.accent{color:var(--accent);font-weight:600}.block span{font-size:12px}
.block[aria-pressed=true]{border-color:var(--accent);box-shadow:0 0 0 3px color-mix(in srgb,var(--accent) 16%,transparent)}
.ports{border-top:1px solid var(--line);padding:12px 17px;font-size:12px}
#detail{scroll-margin-top:12px}
#detailTitle{font-size:21px;margin:6px 0 9px}
dl{display:grid;grid-template-columns:auto minmax(0,1fr);gap:8px 14px}
dt{color:var(--muted)}dd{text-align:right;font-weight:600;font-size:13px}
.op{margin-top:10px;padding:12px;border:1px solid var(--line);border-radius:8px;background:#f7fafb}
.op p{margin-top:4px;font-size:13px}.op b{font-size:14px}
#review{margin-top:15px}#review td,#review th{padding:9px;text-align:right}
#review td:first-child,#review th:first-child{text-align:left}
table{width:100%;border-collapse:collapse}th{color:var(--muted);font-size:12px}td{border-top:1px solid var(--line)}
.files{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin:12px 0}
.files button{text-align:left;padding:13px;min-width:0}
.files button[aria-pressed=true]{color:var(--teal);border-color:var(--teal);background:var(--mint)}
.files code{display:block;font-size:12px}
pre{white-space:pre-wrap;overflow-wrap:anywhere;padding:14px;background:#142e44;color:#e2f4ff;border-radius:9px;max-height:510px;overflow:auto;font-size:13px;line-height:1.65;margin-top:12px}
.details{margin-top:14px;border-top:1px solid var(--line)}
details{padding:14px 0;border-bottom:1px solid var(--line)}
summary{cursor:pointer;font-weight:600}
.budget{display:grid;grid-template-columns:1fr 1fr;gap:15px}
.closing{margin:16px 0;color:var(--muted);font-size:12px}
#back{display:none}
@media(max-width:965px){
 .workspace{grid-template-columns:minmax(0,1fr) minmax(270px,36%)}
 #left{display:none}#shortlist{display:block}
 .kpi{padding:0 12px}.kpi strong{font-size:20px}
}
@media(max-width:700px){
 .wrap{padding:0 4%}.workspace,.budget{grid-template-columns:1fr}
 #project{display:none}.nav{justify-content:space-between;gap:4px}.nav button{font-size:13px}
 .files,.kpis{grid-template-columns:repeat(2,minmax(0,1fr));row-gap:15px}
 .files{row-gap:8px}.kpi:nth-child(3){border:none}.kpi strong{font-size:19px}
 .pad{padding:14px}.block.split{padding-right:6px;padding-left:10px}.split strong{font-size:13px}
 header .wrap{padding-top:17px;padding-bottom:15px}#back{display:inline-block}
 #subtitle{font-size:12px}header .tag{margin-top:3px}
 #review td,#review th{padding:8px 3px;font-size:12px}#review table{table-layout:fixed}
}
</style>
</head>
<body>
<header><div class="wrap">
<div class="row">
 <div><div class="brand">
 <svg aria-hidden="true" width="31" height="19" viewBox="0 0 31 19" fill="none" stroke="currentColor" stroke-width="1.6">
 <path d="M4 9L15 3L27 9L15 16Z"/><circle cx="4" cy="9" r="2.5" fill="currentColor"/><circle cx="15" cy="3" r="2.3" fill="#113247"/><circle cx="27" cy="9" r="2.5" fill="currentColor"/><circle cx="15" cy="16" r="2.3" fill="#113247"/>
 </svg> AUTOGEN / PHM</div>
 <h1>神经网络结构检查器</h1></div>
 <div class="row"><span class="tag" id="origin"></span><span class="tag" id="task"></span><span class="tag" id="stage"></span><span class="tag">离线报告</span></div>
</div><p id="subtitle"></p>
</div></header>
<nav><div class="nav wrap" id="tabs">
<button data-pane="graphs">网络结构</button><button data-pane="limits">预算与筛选</button><button data-pane="documents">描述文件</button>
<small class="mono" id="project"></small></div></nav>
<main class="wrap">
<section id="graphs" aria-label="网络结构">
 <div id="none" class="panel pad" hidden>没有可展示的候选结构。请查看预算与筛选记录。</div>
 <div id="live">
 <div id="shortlist"><select id="select" aria-label="切换候选网络"></select></div>
 <div id="kpis" class="panel kpis" aria-live="polite"></div>
 <div class="workspace">
  <aside class="panel" id="left"><div class="row rule"><h2>候选网络</h2><span class="tag" id="count"></span></div>
   <div class="choicebox" id="choices"></div></aside>
  <article class="panel">
   <div class="row rule"><h2 id="current"></h2><button class="action small" id="downloadGraph">下载 graph.json</button></div>
   <div id="diagram" aria-label="点击节点查看组件内部算子"></div>
   <div class="row ports"><span class="muted">点击节点查看算子 · B 为批量</span><code id="hash"></code></div>
  </article>
  <aside class="panel" id="detail">
   <div class="rule"><div class="row"><h2>节点检查</h2><button id="back" class="small">返回拓扑</button></div>
    <div id="node"></div></div>
   <div class="pad" id="operators"></div>
  </aside>
 </div>
 <div id="review" class="panel pad"></div></div>
</section>
<section id="limits" hidden>
 <div class="budget"><section class="panel pad"><h2>搜索限制</h2><div id="searchLimits"></div></section>
 <section class="panel pad"><h2>学习策略</h2><div id="strategy"></div></section></div>
 <section class="panel pad" style="margin-top:15px"><h2>候选排除记录</h2><div id="evaluated"></div><p class="note" id="reasons"></p>
 <div class="details" id="exclusions"></div></section>
</section>
<section id="documents" class="panel pad" hidden>
 <h2>四份独立的 JSON 描述</h2><p class="note">查看或下载原始配置。组件描述包含角色、类型化端口与算子连接。参数权重另存于模型快照。</p>
 <div id="files" class="files"></div><div class="row"><h3 id="filename"></h3><button class="small action" id="downloadFile"></button></div>
 <pre id="source"></pre>
 <h3 style="margin-top:18px">本地复核</h3>
 <p class="note">将四份文件放到 cards 目录，回到网络结构页下载当前候选的 graph.json。在已安装开发包的环境中运行以下命令。输出文件需要使用新名称。</p>
 <pre>python -m phm_design.composition inspect --cards cards --graph graph.json --output inspection.json</pre>
</section>
<p class="closing">本页展示离线结构和训练内证据。部署前需使用独立设备验证性能、时延和资源消耗。</p>
<noscript>该文件需启用浏览器的本地 JavaScript 才能查看结构。</noscript>
</main>
<script type="application/json" id="seed">/*PAYLOAD*/</script>
<script>
'use strict';
const $=id=>document.getElementById(id);
const fmt=n=>Number.isFinite(n)?n.toLocaleString('zh-CN'):'—';
const score=n=>Number.isFinite(n)?n.toLocaleString('zh-CN',{maximumSignificantDigits:5}):'—';
const bytes=n=>!Number.isFinite(n)?'—':n<1024?n+' B':n<1048576?(n/1024).toFixed(1)+' KiB':(n/1048576).toFixed(2)+' MiB';
const shape=s=>s.join(' × ');
const number=i=>String(i+1).padStart(2,'0');
const roles=new Map(Object.entries({
 input:['输入','#52697e'],encoder:['序列编码','#1b6494'],readout:['时间读出','#007361'],
 feature:['特征映射','#1b6494'],fusion:['分支融合','#80428d'],head:['输出头','#a05315']
}));
const meanings=new Map(Object.entries({
 mean:'沿时间轴取均值。',statistics:'拼接均值、标准差、最小值、最大值、末值、首尾差和均方根。',
 last:'提取最后一个时间点。',tail_mean:'对窗口末段取均值。',difference:'取相邻时间点一阶差分，首点补零。',
 conv:'沿时间轴卷积，左侧补零。',res_tcn:'两层时序卷积与残差支路相加后归一化。',
 self_attention:'在当前完整窗口内执行多头自注意力。',linear:'沿最后一维做仿射变换。',
 norm:'对最后一维做层归一化。',concat:'沿最后一维拼接输入。',add:'将对应位置逐元素相加。',
 gated_add:'按输入学习两条支路的混合权重。',silu:'逐元素 SiLU 激活。',relu:'负值截断到零。',tanh:'逐元素双曲正切激活。'
}));
const metrics=new Map(Object.entries({
  worst_recall_specificity:'召回率与特异度的较低值 ↑',macro_f1:'宏 F1 ↑',mae:'平均绝对误差 ↓'
}));
const reasons=new Map(Object.entries({
 ELEMENTWISE_FUSION_SHAPE_MISMATCH:'逐元素融合要求相同形状',FUSION_LAYOUT_MISMATCH:'融合端口布局不同',
 PRIMITIVE_COUNT_BUDGET:'展开后的算子数量超限',COMPONENT_DEPTH_BUDGET:'组件深度超限',
 COMPOSITION_PARAMETER_BUDGET:'参数量超限',COMPOSITION_MAC_BUDGET:'乘加估算超限',
 TRAIN_MEMORY_ESTIMATE:'训练批量内存估算超限',DUPLICATE_EXPANSION:'不同配置展开为相同算子图',
 COMPOSITION_MEMORY_BUDGET:'内存估算超限',GRAPH_TENSOR_BUDGET:'中间张量尺寸超限',
 PARALLEL_DISABLED:'策略未允许并行分支',DEGENERATE_NORMALIZATION_WIDTH:'单通道归一化会丢失信号',
 COMPONENT_INPUT_LAYOUT:'组件输入类型不兼容',COMPONENT_OUTPUT_LAYOUT:'组件输出类型不兼容'
}));
// A graph can fan out and merge once. Reserve a lane for each exclusive
// branch, including a direct skip from a shared ancestor into the merge.
function layout(spec){
 const input={id:'input',role:'input',component:'input',inputs:[],shape:spec.input_shape};
 const nodes=new Map(), lanes=[new Set(),new Set()];
 for(const raw of [input,...spec.nodes]){
   const parents=raw.inputs.map(id=>nodes.get(id));
   const path=new Set([raw.id,...parents.flatMap(p=>[...p.path])]);
   const row=1+Math.max(-1,...parents.map(p=>p.row));
   nodes.set(raw.id,{...raw,path,row});
   if(parents.length===2) parents.forEach((p,i)=>lanes[i]=p.path);
 }
 for(const node of nodes.values()){
   const [left,right]=lanes.map(l=>l.has(node.id));
   node.x=left===right ? 0.5 : left ? 0.25 : 0.75;
   node.y=18+node.row*101;
 }
 return nodes;
}
function route(spec){
 const names=new Map([['input','']]);
 for(const node of spec.nodes){
   const parts=node.inputs.map(id=>names.get(id));
   const label=parts.length>1?'('+parts.map(x=>x||'输入').join(' ∥ ')+')':parts[0];
   names.set(node.id,(label?label+' → ':'')+node.component);
 }
 return names.get(spec.nodes.at(-1).id);
}
function put(parent,tag,value='',klass=''){
 const el=document.createElement(tag);
 if(klass) el.className=klass;
 el.textContent=value;
 parent.append(el);
 return el;
}
function download(name,raw){
 const link=document.createElement('a');
 const url=URL.createObjectURL(new Blob([raw],{type:'application/json;charset=utf-8'}));
 link.href=url;link.download=name;document.body.append(link);link.click();link.remove();
 setTimeout(()=>URL.revokeObjectURL(url),2000);
}
function fields(parent,values){
 const dl=put(parent,'dl');
 dl.style.marginTop='12px';
 for(const [key,value] of values){
   put(dl,'dt',key);put(dl,'dd',value??'—');
 }
}
function press(el,active){el.setAttribute('aria-pressed',String(active))}
const {cards,plan,candidates,excluded,review}=JSON.parse($('seed').textContent);
const data=JSON.parse(cards.data), {task,objective}=JSON.parse(cards.task), strategy=JSON.parse(cards.strategy);
const handoff=strategy.mode==='transfer', metric=metrics.get(objective.metric)||objective.metric;
const winner=candidates.findIndex(c=>c.graph_sha256===review.selected);
let current=Math.max(0,winner), selected, positions;
const result=c=>review.scores?.[c.graph_sha256];
const label=i=>winner===i?(handoff?'沿用结构':'训练内入选'):'';
$('project').textContent=data.project_id;
$('origin').textContent=new Map(Object.entries({
  synthetic:'合成数据',measured:'实测数据',native_physics_simulation:'物理仿真'
})).get(data.data?.origin)||'数据来源待核实';
$('subtitle').textContent=task.definition;
$('stage').textContent=handoff?'跨设备迁移':'初次设计';
$('task').textContent=(data.input.layout==='tabular'?'表格':'时序')+' · '+(task.kind==='classification'?task.labels.length+' 分类':'回归');
$('count').textContent=candidates.length+' 个';
function unlocked(node){
 if(!handoff||strategy.trainable==='all')return true;
 if(strategy.trainable==='head')return node.role==='head';
 return strategy.trainable.includes(node.id);
}
function kpi(title,value,bound,description,format=fmt){
 const box=put($('kpis'),'div','','kpi');
 put(box,'small',title);put(box,'strong',format(value));put(box,'small',description);
 const fill=put(put(box,'div','','bar'),'span');
 const pct=Number.isFinite(value)&&bound>0?100*value/bound:0;
 fill.style.width=Math.min(100,Math.max(pct,0))+'%';
 if(pct>85) fill.style.background='#ba6a1b';
}
function reviewScores(c){
 const box=$('review');box.replaceChildren();
 const scores=result(c);
 const title=put(box,'div','','row');
 put(title,'h2',handoff?'迁移记录':'训练内比较');
 put(title,'small',objective.metric==='mae'?metric+' · '+task.unit:metric,'tag');
 if(!scores?.folds?.length){
   put(box,'p',handoff?'本次沿用父模型拓扑。独立验证应覆盖新增设备和原有工况。':'此候选没有可展示的逐设备评分。结构计划不提供模型效果结论。','note');
   return;
 }
 const binary=review.macro_metric==='balanced_accuracy';
 const macro=binary?'各设备平衡准确率均值':'设备均值';
 put(box,'p','最差设备 '+score(scores.worst)+'　·　'+macro+' '+score(scores.macro)+'　·　每折留出一台设备','note');
 const table=put(box,'table');
 const header=put(put(table,'thead'),'tr');
 put(header,'th','留出设备');
 if(binary) for(const col of ['召回率','特异度','平衡准确率'])put(header,'th',col);
 put(header,'th','该折得分');
 const body=put(table,'tbody');
 for(const fold of scores.folds){
   const row=put(body,'tr');
   put(row,'td',fold.device,'mono');
   if(binary)for(const key of ['recall','specificity','balanced_accuracy'])put(row,'td',score(fold[key]),'mono');
   put(row,'td',score(fold.score),'mono');
 }
}
function inspect(node,fromClick=false){
 selected=node.id;
 const c=candidates[current], meta=$('node'), ops=$('operators');
 meta.replaceChildren();ops.replaceChildren();
 for(const button of $('diagram').querySelectorAll('button')) press(button,button.dataset.id===selected);
 const heading=put(meta,'h3',node.component,'mono');
 heading.id='detailTitle';
 const info=put(meta,'span',roles.get(node.role)[0]+' · '+node.id,'tag');
 info.style.color=roles.get(node.role)[1];
 if(node.role==='input'){
   fields(meta,[['输入形状',shape(node.shape)],['类型',c.dtype],['通道数',data.input.channels.length]]);
   put(ops,'h3','输入顺序');
   for(const ch of data.input.channels){
     const row=put(ops,'div','','op');put(row,'b',ch.name,'mono');
     put(row,'p',[ch.modality,ch.unit,ch.sampling_hz?ch.sampling_hz+' Hz':''].filter(Boolean).join(' · '));
   }
 }else{
   if(handoff && node.parameters) put(meta,'span',unlocked(node)?'允许更新':'冻结参数','tag');
   fields(meta,[...node.inputs.map((source,i)=>['输入 x'+i,source+' / '+shape(positions.get(source).shape)]),
       ['输出',shape(node.shape)],['参数量',fmt(node.parameters)],['单样本乘加估算',fmt(node.macs)]]);
   const primitives=c.primitive_nodes.filter(p=>p.owner===node.id);
   put(ops,'h3','展开算子 · '+primitives.length);
   put(ops,'p','下方编号属于展开后的算子图。','note');
   for(const op of primitives){
     const row=put(ops,'div','','op');
     put(row,'b',op.id+' · '+op.op,'mono');
     const args=Object.entries(op.args).map(([k,v])=>k+'='+v).join('   ');
     if(meanings.has(op.op)) put(row,'p',meanings.get(op.op));
     if(args) put(row,'p',args,'mono');
     put(row,'p',op.inputs.join(', ')+' → '+shape(op.shape),'mono');
     put(row,'p','参数 '+fmt(op.parameters)+' · 乘加 '+fmt(op.macs),'muted');
   }
   if(node.role==='head'){
      put(ops,'p',task.kind==='classification'?'类别顺序　'+task.labels.join(' / '):'回归单位　'+task.unit,'note');
   }
 }
 if(fromClick && matchMedia('(max-width:700px)').matches) $('detail').scrollIntoView({block:'start'});
}
const space='http://www.w3.org/2000/svg';
function svg(parent,name,values){
 const child=document.createElementNS(space,name);
 for(const [k,v] of Object.entries(values)) child.setAttribute(k,v);
 parent.append(child);return child;
}
function draw(spec){
 const surface=$('diagram');surface.replaceChildren();
 positions=layout(spec);
 const height=positions.size?[...positions.values()].at(-1).y+90:0;
 surface.style.height=height+'px';
 const lines=svg(surface,'svg',{viewBox:'0 0 540 '+height,preserveAspectRatio:'none','aria-hidden':'true'});
 const mark=svg(svg(lines,'defs',{}),'marker',{id:'arrow',refX:5,refY:3,markerWidth:6,markerHeight:6,orient:'auto'});
 svg(mark,'path',{d:'M0,0 L6,3 L0,6Z',fill:'#6c8799'});
 for(const node of positions.values()){
   node.inputs.forEach((key,i)=>{
     const parent=positions.get(key);
     const x=540*parent.x,y=parent.y+72,x2=540*node.x+(node.inputs.length===2?(i?28:-28):0),y2=node.y-3;
     const lane=i?405:135, start='M'+x+' '+y;
     const path=node.inputs.length===2 && parent.x===.5
       ? start+' v13 H'+lane+' V'+(y2-13)+' H'+x2+' V'+y2
       : start+' V'+(y2-13)+' H'+x2+' V'+y2;
     svg(lines,'path',{d:path,fill:'none',stroke:'#6c8799','stroke-width':1.8,'marker-end':'url(#arrow)'});
   });
   const b=put(surface,'button','',node.x===.5?'block':'block split');
   b.style.left=node.x*100+'%';b.style.top=node.y+'px';
   b.dataset.id=node.id;b.title=node.component;
   const [name,color]=roles.get(node.role);b.style.setProperty('--accent',color);
   put(b,'small',node.id==='input'?'输入 · '+spec.dtype:name+' · '+node.id);
   put(b,'strong',node.id==='input'?(data.input.layout==='tabular'?'数值表格':'同步波形'):node.component);
   put(b,'span',shape(node.shape),'mono');
   b.onclick=()=>inspect(node,true);
 }
}
function show(i){
 current=i;
 const c=candidates[i];
 $('current').textContent='网络 '+number(i)+(label(i)?' · '+label(i):'');
 $('select').selectedIndex=i;
 Array.from($('choices').children).forEach((b,j)=>press(b,j===i));
 $('hash').textContent='SHA256 '+c.graph_sha256.slice(0,10);$('hash').title=c.graph_sha256;
 $('kpis').replaceChildren();
 const trainable=c.nodes.filter(unlocked).reduce((a,n)=>a+n.parameters,0);
 kpi('模型总参数量',c.parameters,strategy.max_parameters,
   (handoff?'可更新 '+fmt(trainable)+' · ':'')+'上限 '+fmt(strategy.max_parameters));
 kpi('单样本乘加估算',c.macs,strategy.max_macs,'上限 '+fmt(strategy.max_macs));
 kpi('展开算子数',c.primitive_count,strategy.max_nodes,c.nodes.length+' 个组件实例 · 上限 '+strategy.max_nodes);
 kpi('训练内存估算',c.estimated_train_bytes,strategy.max_memory_mb*1048576,
   (plan.records?fmt(plan.records)+' 条样本':'单样本')+' · 上限 '+fmt(strategy.max_memory_mb)+' MiB',bytes);
 draw(c);reviewScores(c);
 inspect(c.nodes.find(n=>n.role==='encoder'||n.role==='feature')||c.nodes[0]);
}
$('live').hidden=!candidates.length;$('none').hidden=!!candidates.length;
$('downloadGraph').onclick=()=>download('graph.json',candidates[current].graph);
$('back').onclick=()=>$('current').scrollIntoView({block:'start'});
$('select').onchange=e=>show(e.target.selectedIndex);
candidates.forEach((c,i)=>{
 const title='网络 '+number(i), path=route(c), s=result(c);
 const b=put($('choices'),'button','','choice');
 const row=put(b,'div','','row');
 put(row,'strong',title);
 if(label(i)) put(row,'span',label(i),'tag pill');
 put(b,'span',path,'route mono');
 put(b,'small',fmt(c.parameters)+' 参数'+(Number.isFinite(s?.worst)?' · 最差 '+score(s.worst):''));
 b.onclick=()=>show(i);
 put($('select'),'option',[title,label(i),path].filter(Boolean).join(' · '));
});
if(candidates.length){
 show(current);
 $('choices').scrollTop=Math.max(0,$('choices').children[current].offsetTop-$('choices').offsetTop-10);
}
fields($('searchLimits'),[
 ['候选网络',candidates.length+' / '+strategy.max_candidates],['组件深度上限',strategy.max_depth],
 ['算子数量上限',strategy.max_nodes],['并行分支',strategy.allow_parallel?'允许':'关闭'],
 ['参数量上限',fmt(strategy.max_parameters)],['单样本乘加上限',fmt(strategy.max_macs)],
 ['内存上限',fmt(strategy.max_memory_mb)+' MiB'],['单次拟合时限',strategy.max_fit_seconds+' 秒']
]);
put($('searchLimits'),'p','计算量及内存均为静态估算。实际峰值与硬件、批量及运行时有关。','note');
fields($('strategy'),[
 ['模式',handoff?'沿用父模型结构':'初次设计'],['主指标',metric],['优化器',strategy.optimizer],
 ['学习率',strategy.learning_rate],['优化步数',strategy.steps],['随机种子',strategy.seed],
 ['训练设备',fmt(plan.devices)],['计划拟合次数',fmt(plan.planned_fit_calls)],
 ...(handoff?[['可更新范围',Array.isArray(strategy.trainable)?strategy.trainable.join(', '):strategy.trainable==='head'?'仅输出头':'全部参数'],['父版本摘要',strategy.parent_sha256]]:[])
]);
if(Number.isFinite(plan.evaluated_graphs)){
 const stats=$('evaluated');
 put(stats,'p','已检查 '+fmt(plan.evaluated_graphs)+' 个结构，其中 '+fmt(plan.feasible_graphs)+
     ' 个可行。进入计划 '+candidates.length+' 个，暂缓 '+fmt(plan.deferred_graphs)+' 个。','note');
 if(plan.proposal_limit_reached)put(stats,'p','达到提案数量上限，未穷举全部可能的组合。','note');
}
$('reasons').textContent=excluded.length?'按原因汇总。展开一项可查看示例。':'该计划没有记录被排除的候选。';
for(const item of excluded){
 const entry=put($('exclusions'),'details');
 const reason=String(item.reason);
 put(entry,'summary',(reasons.get(reason.split(':')[0])||reason)+'　× '+fmt(item.count));
 put(entry,'p',reason,'note mono');
 if(item.example) put(entry,'pre',JSON.stringify(item.example,null,2));
}
function showFile(name){
 $('filename').textContent=name+'.json';
 $('source').textContent=cards[name];$('source').scrollTop=0;
 $('downloadFile').textContent='下载 '+name+'.json';
 $('downloadFile').onclick=()=>download(name+'.json',cards[name]);
 for(const b of $('files').children)press(b,b.dataset.name===name);
}
for(const [name,title] of [['data','数据'],['task','任务'],['components','组件'],['strategy','学习策略']]){
 const b=put($('files'),'button');b.dataset.name=name;
 put(b,'b',title);put(b,'code',name+'.json');b.onclick=()=>showFile(name);
}
showFile('data');
const tabs=$('tabs').querySelectorAll('button');
function pane(name){
 for(const tab of tabs){
   const active=tab.dataset.pane===name;
   $(tab.dataset.pane).hidden=!active;press(tab,active);
 }
}
for(const tab of tabs)tab.onclick=()=>pane(tab.dataset.pane);
pane('graphs');
</script>
</body>
</html>"""


if __name__ == "__main__":
    main()
