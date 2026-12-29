"""Generate a self-contained waveform desk. All notes stay in memory until exported."""
from __future__ import annotations

import argparse
import json
from math import isfinite
from pathlib import Path
import re

from ..industrial.telemetry import utc
from ..industrial_contracts.json_io import read_json
from ..io import digest
from .annotations import blank_annotations


_METRICS = ("mean", "rms", "std", "mean_abs_step", "peak_to_peak")
_SHA = re.compile("[0-9a-f]{64}")


def _number(x):
    return type(x) in (float, int) and abs(x) <= 1e140 and isfinite(x)


def _check(report):
    if (not isinstance(report, dict) or report.get("schema") != "phm.autogen.wave-review.v1"
            or report.get("review_sha256") != digest({
                k: v for k, v in report.items() if k != "review_sha256"
            }) or not _SHA.fullmatch(report["input_sha256"])):
        raise ValueError("WAVE_VIEW_IDENTITY")
    channels, n = report["channels"], report["window_samples"]
    names = [c["name"] for c in channels]
    if (type(n) is not int or n < 2 or not names or len(names) != len(set(names))
            or not all(isinstance(c["unit"], str) and isinstance(c["name"], str) for c in channels)
            or not _number(report["sampling_hz"]) or not 1e-6 <= report["sampling_hz"] <= 1e6
            or not 0 < len(report["queue"]) <= report["records"]):
        raise ValueError("WAVE_VIEW_DIMENSIONS")
    seen = set()
    for row in report["queue"]:
        rid = row["record_id"]
        if (not isinstance(rid, str) or not rid or rid in seen
                or not _SHA.fullmatch(row["source_sha256"])
                or not isinstance(row["physical_id"], str)
                or row["selection"] not in ("contrast", "coverage", "insufficient")
                or utc(row["start_utc"]) >= utc(row["end_utc"])):
            raise ValueError("WAVE_VIEW_RECORD")
        seen.add(rid)
        feats = row["features"]
        if ([f["channel"] for f in feats] != names
                or not all(_number(f[key]) for f in feats for key in _METRICS)):
            raise ValueError("WAVE_VIEW_FEATURES")
        ref = row["reference"]
        if ref is not None and ref["record_id"] == rid:
            raise ValueError("WAVE_VIEW_SELF_REFERENCE")
        for item in ([row, ref] if ref is not None else [row]):
            if (len(item["values"]) != n or not all(
                    isinstance(p, list) and len(p) == len(names) and all(map(_number, p))
                    for p in item["values"])):
                raise ValueError("WAVE_VIEW_SAMPLES")
    # Honor the round-trip rules of the annotation importer before presenting the queue.
    blank_annotations(report)


def render(review):
    """Bind the original review, including the source hashes, to a read-only data island."""
    try:
        _check(review)
        source = json.dumps(review, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    except (KeyError, OverflowError, TypeError, RecursionError) as exc:
        raise ValueError("WAVE_VIEW_INVALID_REVIEW") from exc
    return _HTML.replace("/*WAVE_REVIEW*/", source.replace("<", r"\u003c").replace(">", r"\u003e")
                         .replace("&", r"\u0026"))


def main(argv=None):
    parser = argparse.ArgumentParser(description="生成未标注波形的本地复核页面")
    parser.add_argument("--review", required=True, type=Path, help="波形复核清单 JSON")
    parser.add_argument("--output", required=True, type=Path, help="新建 HTML 文件")
    args = parser.parse_args(argv)
    try:
        html = render(read_json(args.review))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(html)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


_HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'none'; base-uri 'none'; form-action 'none'">
<title>原始波形复核 · AutoGen</title>
<style>
:root{--ink:#18333d;--muted:#516b77;--line:#d9e4e6;--light:#f1f6f6;--teal:#006e68;--peer:#ac6019;--alert:#934719}
*{box-sizing:border-box;min-width:0}
body{margin:0;color:var(--ink);background:var(--light);font:14px/1.6 system-ui,"PingFang SC","Microsoft YaHei",sans-serif;overflow-wrap:anywhere}
header{background:linear-gradient(105deg,#112c39,#144451);color:white}
.wrap{max-width:1650px;margin:auto;padding:22px clamp(16px,2.2vw,38px)}
.row{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
.space{justify-content:space-between}
.brand{font:600 12px/1.3 ui-monospace,monospace;letter-spacing:2px;color:#92e4d6}
h1{font-size:26px;margin:8px 0 2px;letter-spacing:.04em}
h2{font-size:16px;margin:0}
header p{margin:0;color:#d6e8eb}
.tag{border:1px solid #81b3b981;border-radius:5px;padding:2px 8px;letter-spacing:0;font:12px/1.6 system-ui;color:#e8fbfe}
button,select,input,textarea{font:inherit;color:inherit}
button,select,input:not([type=checkbox],[type=range]),textarea{background:white;border:1px solid #bfced2;border-radius:6px;padding:7px 9px}
button{cursor:pointer;font-weight:600}
button:hover:not(:disabled){border-color:var(--teal);color:var(--teal)}
:focus-visible{outline:3px solid #57b8d6;outline-offset:2px}
button:disabled{opacity:.45;cursor:default}
#download{background:#93ead6;color:#10383d;border:none;padding:10px 16px}
#download:hover{background:white}
.summary{display:flex;flex-wrap:wrap;gap:6px 18px;background:white;border-bottom:1px solid var(--line);color:var(--muted)}
.summary b{color:var(--ink);font-size:16px}
.summary .wrap{padding-block:10px;width:100%;gap:6px 24px}
.layout{display:grid;grid-template-columns:clamp(214px,18vw,272px) minmax(0,1fr) clamp(265px,22vw,338px);align-items:start;gap:16px}
.panel{border:1px solid var(--line);background:white;border-radius:12px;padding:16px;box-shadow:0 2px 4px #0e354204}
.panel+.panel{margin-top:14px}
.muted,small{color:var(--muted);font-size:12px}
.mono,code,output,td{font-family:ui-monospace,"SFMono-Regular",Consolas,monospace;font-variant-numeric:tabular-nums}
.mono,code{font-size:12px}
#clock span{display:inline-block}
#list{max-height:70vh;overflow:auto;margin:10px -7px 0;padding:3px}
.queue-item{display:block;width:100%;text-align:left;border:1px solid transparent;border-bottom-color:var(--line);padding:9px;font-weight:400}
.queue-item[aria-current=true]{border-color:#5ea99e;background:#e6f7f3;color:var(--teal)}
.queue-item .row,.queue-item small{display:flex;justify-content:space-between;gap:4px;font-size:12px}
.queue-item strong{display:block;margin:2px 0}
#record{display:none}
#record,#channels{max-width:100%}
#current{font-size:18px}
#previous,#next{padding:5px 9px;font-size:13px}
#context{margin:6px 0 0;color:var(--muted);font-size:13px}
#reason{margin-block:12px;background:#f2f8f7;padding:10px 12px;font-size:13px;border-left:3px solid #3a938a}
#reason strong{color:var(--teal);margin-right:8px}
input[type=checkbox],input[type=range]{accent-color:var(--teal)}
.legend{font-size:12px}
.legend label{cursor:pointer;align-items:center;display:inline-flex;gap:4px;max-width:100%}
.legend i{display:inline-block;width:20px;border-top:3px solid var(--teal);vertical-align:middle;margin-right:4px}
.legend label i{border-top:2px dashed var(--peer)}
#compareLine[hidden]{display:none}
.figure{margin:12px 0 4px}
.figure svg{display:block;width:100%;height:158px;cursor:crosshair;touch-action:pan-y}
.figure output{color:var(--teal);font-size:13px;font-weight:600}
.figure output span,.other{color:#995110}
.figure b{font-size:14px}
#cursor{width:100%;margin:0;cursor:pointer}
.trace-controls{padding:4px 0 8px}
.trace-controls label,.trace-controls output{font-size:12px;color:var(--muted)}
details{font-size:13px;margin-top:8px}
summary{cursor:pointer;font-weight:600}
details p{margin:6px 0}
.metrics{overflow:auto}
table{width:100%;font-size:12px;text-align:right;border-collapse:collapse;white-space:nowrap}
th{font-weight:500;color:var(--muted)}
td,th{padding:7px;border-bottom:1px solid #e4ebee}
td:first-child,th:first-child{text-align:left}
td:first-child{font-family:inherit}
.delta{color:var(--teal)}
.editor label{display:block;margin:12px 0 4px;font-size:13px;font-weight:600}
.editor input,.editor textarea,.editor select{width:100%;font-size:14px}
.editor textarea{resize:vertical;display:block}
.editor p{font-size:12px;color:var(--muted);margin:7px 0}
#errors:not(:empty),#warnings:not(:empty){font-size:13px;color:var(--alert);background:#fff6e8;border-radius:6px;padding:10px;margin-top:12px}
#errors:empty,#warnings:empty{display:none}
#saved{color:var(--teal)}
#progress{font-size:12px;color:#dbf6f0;margin-top:6px;text-align:right}
hr{border:none;border-top:1px solid var(--line);margin:14px 0}
@media(max-width:1140px){
.layout{grid-template-columns:minmax(0,1fr) 285px}
nav.panel{grid-column:1/-1;display:flex;align-items:center;flex-wrap:wrap;gap:12px;padding:12px 16px}
#list{display:none}#record{display:block;flex:1;min-width:200px;width:100%}
}
@media(max-width:790px){
.layout{grid-template-columns:minmax(0,1fr);gap:12px;padding-top:12px}
.wrap{padding-inline:12px}
.panel{padding:13px}
h1{font-size:22px}
header .wrap{padding-block:15px}
#progress{text-align:left}
.actions{display:flex;flex-wrap:wrap;align-items:center;gap:0 12px}
.figure svg{height:138px}
.editor input,.editor textarea,.editor select{font-size:16px}
}
</style>
</head>
<body>
<header>
<div class="wrap row space">
<div>
<div class="brand row">
<svg width="48" height="22" viewBox="0 0 48 22" fill="none" aria-hidden="true"><path d="M1 11h10l4-7 6 15 5-17 6 14 4-5h11" stroke="currentColor" stroke-width="2.2" stroke-linejoin="round"/></svg>
AUTOGEN / PHM <span class="tag" id="origin"></span><span class="tag">离线复核</span></div>
<h1>原始波形复核</h1>
<p>按设备和工况比较波形。候选顺序用于安排复核，不代表故障概率。</p>
</div>
<div class="actions">
<button id="download">下载复核草稿 ↓</button>
<div id="progress" aria-live="polite"></div>
</div>
</div>
</header>
<div class="summary"><div class="wrap row" id="summary"></div></div>
<main class="layout wrap">
<nav class="panel" aria-label="复核队列">
<div class="row space"><h2>复核队列</h2><small id="portion"></small></div>
<select id="record" aria-label="选择记录"></select><div id="list"></div>
</nav>
<section>
<div class="panel">
<div class="row space">
<h2 id="current"></h2>
<div class="row"><button id="previous">上一条</button><button id="next">下一条</button></div>
</div>
<p id="context"></p>
<div class="mono" id="clock"></div>
<div id="reason"></div>
<div class="row space legend">
<div class="row"><span><i></i>当前窗口</span>
<label id="compareLine"><input type="checkbox" id="compare" checked><i></i><span id="peer"></span></label>
</div>
<select id="channels" aria-label="显示通道组"></select>
</div>
<div class="muted" id="scope"></div>
<div id="traces"></div>
<div class="trace-controls">
<div class="row space"><label for="cursor">移动游标读取样点</label><output id="sample"></output></div>
<input type="range" id="cursor" min="0" step="1" value="0">
</div>
<details><summary>比较口径与数值差异</summary>
<p>对照来自相同设备和工况，按各窗口的相对时间对齐。差值为当前窗口减去对照窗口，单位与原通道相同。</p>
<div class="metrics"><table><thead><tr><th>通道与测量项</th><th>当前</th><th>对照</th><th>差值</th></tr></thead><tbody id="features"></tbody></table></div>
</details>
</div>
<div id="warnings" role="note"></div>
<div class="panel"><details><summary>记录来源与完整性</summary><div id="hashes"></div></details></div>
</section>
<aside class="panel editor">
<h2>人工复核</h2>
<p>记录现场观察。没有独立依据时，保留未知或待复查。</p>
<label for="status">复核状态</label>
<select id="status" autocomplete="off"><option value="UNKNOWN">未知</option><option value="RECHECK">待复查</option><option value="CONFIRMED">人工确认</option></select>
<label for="finding">观察与结论</label>
<textarea id="finding" autocomplete="off" rows="4" maxlength="1024" placeholder="记录变化位置、工况或仍需核实的事项"></textarea>
<label for="reference">依据编号</label>
<input id="reference" autocomplete="off" maxlength="128" placeholder="复测记录或工单编号">
<label for="reviewer">复核人标识</label>
<input id="reviewer" autocomplete="off" maxlength="128" placeholder="可追溯的内部代号">
<label for="confirmed_utc">确认时间 · UTC</label>
<input id="confirmed_utc" autocomplete="off" maxlength="20" placeholder="YYYY-MM-DDTHH:MM:SSZ" spellcheck="false">
<p>人工确认须填全以上四项。请使用独立依据，确认时间不得早于窗口结束。</p>
<div role="alert" id="errors"></div><p id="saved" aria-live="polite"></p>
<hr>
<strong>草稿仅在本页暂存</strong>
<p>切换记录会保留填写内容。关闭或刷新前请下载 JSON。导出涵盖整个队列，未经复核的记录保留未知状态。页面不上传文件，不训练模型。</p>
</aside>
</main>
<script type="application/json" id="seed">/*WAVE_REVIEW*/</script>
<script>
'use strict';
const fields=['status','finding','reference','reviewer','confirmed_utc'];
function emptyDraft(review){
  return {schema:'phm.autogen.annotations.v1',review_sha256:review.review_sha256,
    records:review.queue.map(({record_id,physical_id,source_sha256})=>
      ({record_id,physical_id,source_sha256,status:'UNKNOWN',finding:'',reference:'',reviewer:'',confirmed_utc:''}))};
}
function violation(records,i,end){
  const row=records[i], t=row.confirmed_utc;
  if(row.status==='CONFIRMED'){
    if(fields.some(k=>!row[k].trim()))return '人工确认缺少信息，请补齐观察结论、独立依据、复核人和时间，或改为待复查。';
    if(records.some((r,j)=>j!==i&&r.status==='CONFIRMED'&&r.reference.trim()===row.reference.trim()))
      return '该确认依据已用于其他窗口，请复查原始记录。';
  }
  if(t){
    const d=new Date(t);
    if(!/^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$/.test(t)||t.startsWith('0000')||
       !Number.isFinite(d.getTime())||d.toISOString()!==t.slice(0,-1)+'.000Z')
      return '请使用有效的 UTC 时间，格式如 2026-01-02T08:30:00Z。';
    // Strings ending in UTC seconds have fixed-width prefixes, including sub-ms end times.
    if(t.slice(0,19)<end.slice(0,19)||(t.slice(0,19)===end.slice(0,19)&&/[1-9]/.test(end.slice(19))))
      return '确认时间不得早于窗口结束。';
  }
  return '';
}
function features(points,c){
  let lo=Infinity,hi=-Infinity,mean=0,m2=0,sq=0,diff=0;
  points.forEach((p,i)=>{
    const x=p[c],d=x-mean;
    mean+=d/(i+1); m2+=d*(x-mean); sq+=x*x;
    lo=Math.min(lo,x); hi=Math.max(hi,x);
    if(i)diff+=Math.abs(x-points[i-1][c]);
  });
  return {mean,rms:Math.sqrt(sq/points.length),std:Math.sqrt(Math.max(0,m2/points.length)),
    mean_abs_step:diff/(points.length-1),peak_to_peak:hi-lo};
}
const $=id=>document.getElementById(id);
const review=JSON.parse($('seed').textContent), queue=review.queue, draft=emptyDraft(review);
const fmt=x=>Number(x.toPrecision(5)).toString();
const labels={UNKNOWN:'未知',RECHECK:'待复查',CONFIRMED:'人工确认'};
const picks={contrast:'组内差异',coverage:'覆盖抽样',insufficient:'对照不足'};
const measures={mean:'均值',std:'标准差',rms:'均方根',peak_to_peak:'峰峰值',mean_abs_step:'相邻差绝对值均值'};
const size=review.window_samples,hz=review.sampling_hz,groupSize=3;
let active=0, plots=[];
function put(parent,name,content,cls){
  const el=document.createElement(name);
  if(content!==undefined)el.textContent=content;
  if(cls)el.className=cls;
  parent.append(el); return el;
}
function svg(parent,name,props,text){
  const el=document.createElementNS('http://www.w3.org/2000/svg',name);
  for(const [k,v] of Object.entries(props))el.setAttribute(k,v);
  if(text!==undefined)el.textContent=text;
  parent.append(el); return el;
}
function currentReference(){
  return $('compare').checked?queue[active].reference:null;
}
function at(i){return fmt(i/hz)+' s'}
function position(){
  const i=Number($('cursor').value), row=queue[active], ref=currentReference();
  $('sample').textContent='第 '+(i+1)+' / '+size+' 点 · '+at(i);
  for(const p of plots){
    const here=row.values[i][p.c], x=p.x(i);
    p.line.setAttribute('x1',x);p.line.setAttribute('x2',x);
    p.dot.setAttribute('cx',x);p.dot.setAttribute('cy',p.y(here));
    p.output.textContent=String(here);
    if(ref)put(p.output,'span','  /  '+String(ref.values[i][p.c]));
  }
}
function plot(c,row,ref,channel){
  const box=put($('traces'),'div',undefined,'figure'), title=put(box,'div',undefined,'row space');
  put(title,'b',channel.name+' · '+channel.unit);
  const output=put(title,'output');
  const g=svg(box,'svg',{role:'img','aria-label':channel.name+'，单位 '+channel.unit+'，横轴为窗口内相对秒数'});
  const w=Math.max(box.clientWidth,220),h=parseFloat(getComputedStyle(g).height)||158;
  const l=68,r=w-14,t=10,b=h-26, tickCount=w>455?4:2;
  let low=Infinity,high=-Infinity;
  for(const block of ref?[row,ref]:[row])for(const p of block.values){
    low=Math.min(low,p[c]); high=Math.max(high,p[c]);
  }
  const gap=high-low||(Math.abs(low)||1);
  low-=gap*.08; high+=gap*.08;
  const x=i=>l+(r-l)*i/(size-1), y=v=>b-(b-t)*(v-low)/(high-low);
  const axis={fill:'#526e79','font-family':'monospace','font-size':10,'text-anchor':'end'};
  for(let j=0;j<=4;j++){
    const yp=t+(b-t)*j/4;
    svg(g,'line',{x1:l,x2:r,y1:yp,y2:yp,stroke:'#e2eaed'});
    svg(g,'text',{...axis,x:l-8,y:yp+4},fmt(high-(high-low)*j/4));
  }
  for(let j=0;j<=tickCount;j++){
    const xp=l+(r-l)*j/tickCount,anchor=j===0?'start':j===tickCount?'end':'middle';
    svg(g,'line',{x1:xp,x2:xp,y1:b,y2:t,stroke:'#e2eaed'});
    svg(g,'text',{...axis,x:xp,y:b+18,'text-anchor':anchor},at(j*(size-1)/tickCount));
  }
  function wave(data,other){
    const points=data.map((p,i)=>x(i).toFixed(2)+','+y(p[c]).toFixed(2)).join(' ');
    svg(g,'polyline',{class:other?'peer':'raw',points,fill:'none',stroke:other?'#b56824':'#006e68',
        'stroke-width':other?1.7:2,'stroke-linejoin':'round','stroke-dasharray':other?'5 4':'none'});
  }
  if(ref)wave(ref.values,true);
  wave(row.values,false);
  const line=svg(g,'line',{y1:t,y2:b,stroke:'#365a63','stroke-dasharray':'3 2'});
  const dot=svg(g,'circle',{r:4,fill:'#006e68',stroke:'white','stroke-width':1.5});
  g.onpointerdown=g.onpointermove=ev=>{
    if(ev.type==='pointermove'&&ev.pointerType==='touch'&&!ev.buttons)return;
    const f=(ev.clientX-g.getBoundingClientRect().left-l)/(r-l);
    $('cursor').value=Math.round(Math.max(0,Math.min(f,1))*(size-1));position();
  };
  return {c,output,line,dot,x,y};
}
function draw(){
  const row=queue[active], ref=currentReference();
  $('traces').replaceChildren();$('features').replaceChildren();plots=[];
  const from=Number($('channels').value);
  review.channels.slice(from,from+groupSize).forEach((channel,k)=>{
    const c=from+k;
    plots.push(plot(c,row,ref,channel));
    const now=row.features[c], peer=ref?features(ref.values,c):null;
    for(const [key,label] of Object.entries(measures)){
      const tr=put($('features'),'tr');
      put(tr,'td',channel.name+' · '+label+' ('+channel.unit+')');
      put(tr,'td',fmt(now[key]));put(tr,'td',peer?fmt(peer[key]):'—','other');
      put(tr,'td',peer?fmt(now[key]-peer[key]):'—','delta');
    }
  });
  position();
}
function errorAt(i){return violation(draft.records,i,queue[i].end_utc)}
function refresh(){
  let counts={UNKNOWN:0,RECHECK:0,CONFIRMED:0},bad=0;
  draft.records.forEach((note,i)=>{
    const issue=errorAt(i);
    if(issue)bad++;else counts[note.status]++;
    const text=issue?'待补全':labels[note.status];
    const target=$('list').children[i];
    target.setAttribute('aria-current',String(i===active));
    target.querySelector('.state').textContent=text;
    $('record').options[i].textContent=(i+1)+' · '+note.record_id+' · '+text;
  });
  $('errors').textContent=errorAt(active);
  $('saved').textContent='';
  $('progress').textContent='未知 '+counts.UNKNOWN+'　待复查 '+counts.RECHECK+
    '　人工确认 '+counts.CONFIRMED+(bad?'　待补全 '+bad:'');
}
function show(i){
  active=i;
  const row=queue[i];
  $('record').value=i;
  $('current').textContent=row.record_id;
  $('context').textContent='设备 '+row.physical_id+'　工况 '+row.environment_id+'　会话 '+row.session_id;
  $('clock').replaceChildren();
  put($('clock'),'span',row.start_utc+' → ');put($('clock'),'span',row.end_utc+'（不含终点）');
  $('previous').disabled=!i;$('next').disabled=i===queue.length-1;
  $('reason').replaceChildren();put($('reason'),'strong',picks[row.selection]);
  put($('reason'),'span',row.reason);
  $('compareLine').hidden=!row.reference;
  $('peer').textContent=row.reference?'对照 '+row.reference.record_id:'';
  $('scope').textContent='同设备、同工况共 '+row.peer_count+' 个窗口（含本窗）。'+
     (row.reference?'对照仅供比较，健康状态未知。':'没有可叠加的对照。');
  $('hashes').replaceChildren();
  for(const [label,key] of [['波形文件',row.source_sha256],['输入批次',review.input_sha256],
                             ['复核清单',review.review_sha256]]){
    put($('hashes'),'p',label+' SHA-256'); put($('hashes'),'code',key);
  }
  for(const field of fields)$(field).value=draft.records[i][field];
  refresh();draw();
  const selected=$('list').children[i],list=$('list');
  if(list.clientHeight){
    const top=selected.getBoundingClientRect().top-list.getBoundingClientRect().top;
    if(top<0||top+selected.offsetHeight>list.clientHeight)list.scrollTop+=top-4;
  }
}
function download(){
  const bad=queue.findIndex((_,i)=>errorAt(i));
  if(bad>=0){
    show(bad);$('errors').scrollIntoView({block:'center'});
    $('errors').textContent='未下载。'+queue[bad].record_id+' · '+errorAt(bad);
    return;
  }
  const file=new Blob([JSON.stringify(draft,null,2)+'\n'],{type:'application/json'});
  const a=document.createElement('a');
  a.href=URL.createObjectURL(file);a.download='annotations.json';document.body.append(a);
  a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(a.href),5000);
  $('saved').textContent='已请求下载 '+queue.length+' 条复核草稿，请核对保存结果。';
}
$('origin').textContent=review.origin==='synthetic'?'合成示例':review.origin==='measured'?'实测记录':review.origin;
for(const [name,value] of [['原始窗口',review.records],['设备',review.devices],['工况',review.environments],
 ['通道',review.channels.length],['采样率',hz+' Hz'],['每窗',size+' 点'],
 ['到达时间',review.arrival_scope==='point'?'逐点记录':'未知']]){
  put(put($('summary'),'span',name+' '),'b',value);
}
$('portion').textContent=queue.length+' / '+review.records+' 窗';
queue.forEach((row,i)=>{
  const btn=put($('list'),'button',undefined,'queue-item');
  btn.dataset.index=i;
  const first=put(btn,'span',undefined,'row muted');
  put(first,'span',String(i+1).padStart(2,'0')+'　'+picks[row.selection]);
  put(first,'span','','state');
  put(btn,'strong',row.record_id);
  put(btn,'small',row.physical_id+' · '+row.environment_id);
  btn.onclick=()=>show(i);
  put($('record'),'option').value=i;
});
for(let first=0;first<review.channels.length;first+=groupSize){
  put($('channels'),'option','通道 '+(first+1)+' – '+Math.min(first+groupSize,review.channels.length)).value=first;
}
$('channels').hidden=review.channels.length<=groupSize;
const notes=new Map();
for(const item of review.issues){
  const line=item.detail+' '+item.action;
  notes.set(line,(notes.get(line)||0)+1);
}
for(const [line,count] of notes)put($('warnings'),'div',line+(count>1?'（共 '+count+' 项）':''));
for(const field of fields){
  $(field).oninput=$(field).onchange=()=>{
    draft.records[active][field]=$(field).value.trim();
    refresh();
  };
}
$('cursor').max=size-1;$('cursor').value=Math.floor((size-1)/2);
$('cursor').oninput=position;
$('previous').onclick=()=>show(active-1);
$('next').onclick=()=>show(active+1);
$('record').onchange=e=>show(Number(e.target.value));
$('compare').onchange=$('channels').onchange=draw;
$('download').onclick=download;
let frame;
window.addEventListener('resize',()=>{cancelAnimationFrame(frame);frame=requestAnimationFrame(draw)});
show(0);
</script>
</body>
</html>"""


if __name__ == "__main__":
    main()
