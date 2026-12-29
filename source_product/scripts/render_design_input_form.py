"""Build a self-contained Chinese model input editor and CSV template exporter."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

if __name__ == "__main__":  # Run from a source checkout without installing training dependencies.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from phm_design.design_input.catalog import build_schema, validate_contract
from phm_design.industrial.telemetry import MAX_VALUES, RESERVED
from phm_design.industrial_contracts.json_io import read_json


TEMPLATES = ("pump", "furnace", "quality", "sorting", "life", "pump-update")


def render(templates: dict[str, dict]) -> str:
    """Embed only JSON data, escaping the HTML script terminator even inside strings."""
    data = {
        "templates": templates,
        "schema": build_schema(),
        "reserved": sorted(RESERVED | {"start_utc", "end_utc", "event_observed"}),
        "maxValues": MAX_VALUES,
    }
    payload = json.dumps(data, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    payload = payload.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    return _PAGE.replace("/*DATA*/", payload)


def main(argv=None):
    parser = argparse.ArgumentParser(description="生成离线模型设计输入助手")
    parser.add_argument("--examples", required=True, type=Path, help="包含六个示例目录的根目录")
    parser.add_argument("--output", required=True, type=Path, help="输出 HTML 文件")
    args = parser.parse_args(argv)
    templates = {name: read_json(args.examples / name / "contract.json") for name in TEMPLATES}
    for name, contract in templates.items():
        errors = validate_contract(contract)
        if errors:
            parser.error(f"{name}/contract.json {errors[0]['path']} {errors[0]['hint']}")
    page = render(templates)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(page, encoding="utf-8")


_PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'none'; form-action 'none'; base-uri 'none'">
<title>工业模型设计 · 输入助手</title>
<style>
:root{--ink:#162c42;--muted:#52697b;--line:#d8e3eb;--blue:#126866;--red:#ac3e14}
*{box-sizing:border-box}
body{margin:0;background:#eff4f8;color:var(--ink);font:15px/1.65 system-ui,"Microsoft YaHei",sans-serif}
header{color:white;background:linear-gradient(109deg,#10273d,#173956 66%,#125457)}
.wrap{max-width:1260px;margin:auto;padding:0 4%}
.top,.row{display:flex;gap:12px;align-items:center;flex-wrap:wrap;justify-content:space-between}
.top{padding:25px 0 48px}
.brand{letter-spacing:.09em;color:#8de4d6;font-size:12px;font-weight:700}
h1,h2,h3,p{margin:0}
h1{font-size:clamp(23px,3vw,30px);letter-spacing:.03em}
h2{display:flex;align-items:center;gap:10px;font-size:18px}
h3{font-size:15px}
p,small{font-size:13px;color:var(--muted)}
header p{color:#c4d5e1}
button,select,input,textarea{font:inherit;color:inherit;border:1px solid #b9cad7;border-radius:7px;background:white}
button,select,summary{cursor:pointer}
button{padding:8px 13px;font-weight:600;color:#1c4656;font-size:14px}
button:hover:enabled{background:#e3f4f2;border-color:#61a6a1}
button:disabled{opacity:.55;cursor:default}
.primary{background:#0c6967;color:white;border-color:var(--blue)}
.primary:hover:enabled{background:#09514e}
section,aside,.toolbar,dialog{padding:22px;background:white;border-radius:14px;border:1px solid var(--line);box-shadow:0 4px 10px #1c445405}
.toolbar{margin-top:-26px;padding:16px 20px}
.toolbar label{font-weight:650}
.toolbar select{flex:1;min-width:160px}
nav{display:flex;flex-wrap:wrap;gap:8px 22px;padding:14px 4px}
nav a{color:#23566b;text-decoration:none;font-size:14px}
nav a:hover{text-decoration:underline}
main{display:grid;grid-template-columns:minmax(0,1fr) minmax(315px,32%);gap:20px;align-items:start;padding-bottom:40px}
section{margin-bottom:16px;scroll-margin-top:10px}
.badge{display:inline-block;background:#e3f5f1;color:var(--blue);padding:4px 9px;border-radius:6px;font:bold 13px/1.4 monospace}
.grid{margin-top:12px;display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px 16px}
label{font-size:14px;display:block;font-weight:550;overflow-wrap:anywhere}
label span{color:#a9411d}
.wide{grid-column:1/-1}
select,input,textarea{padding:8px 10px;min-height:41px;width:100%;font-size:14px}
label input,label select,label textarea{margin-top:4px;font-weight:400}
input[type=checkbox]{width:17px;min-height:17px;vertical-align:middle;accent-color:var(--blue);margin:0 9px 0 0}
textarea{resize:vertical;display:block}
input:disabled{background:#eef4f7}
:focus-visible{outline:3px solid #3eaca566;outline-offset:2px}
[aria-invalid=true]{border-color:var(--red);background:#fff7ee}
.channel{margin-top:15px;background:#f6f9fc;border-radius:10px;border:1px solid var(--line);padding:15px}
.channel .grid{grid-template-columns:repeat(3,minmax(0,1fr))}
.help{margin-top:10px}
.info{font-size:13px;background:#eaf5f3;color:#135e5b;padding:11px 14px;margin-top:14px;border-radius:8px;overflow-wrap:anywhere}
.warn{background:#fff3e8;color:#8d4217}
aside{position:sticky;top:12px;max-height:calc(100vh - 24px);overflow:auto}
aside button{display:block;width:100%;margin-top:9px}
aside p{margin-top:6px}
aside h3{border-top:1px solid var(--line);margin-top:18px;padding-top:14px}
#issues{max-height:184px;overflow:auto}
#issues button,.file{font-weight:500;font-size:13px;text-align:left;overflow-wrap:anywhere}
#issues button{color:#963a14;border-color:#efcdbb}
.file{font-family:monospace;padding:5px 10px}
code,pre{font:13px/1.55 ui-monospace,monospace;white-space:pre-wrap;overflow-wrap:anywhere}
pre{background:#172e42;padding:12px;border-radius:8px;color:#d4f2f2;margin:8px 0 0}
dialog{width:min(760px,94vw);color:inherit}
dialog::backdrop{background:#10273d88}
#source{margin:12px 0;height:54vh;font:13px/1.6 monospace;white-space:pre}
#error{color:var(--red);overflow-wrap:anywhere;margin-bottom:10px}
@media(max-width:930px){main{grid-template-columns:1fr}aside{position:static;max-height:none}}
@media(max-width:590px){
  .grid,.channel .grid{grid-template-columns:1fr}
  section,.toolbar,.channel,aside{padding:14px}
  .toolbar select{flex-basis:100%}
  .top{padding-top:18px}
}
</style>
</head>
<body>
<header><div class="wrap"><div class="top">
  <div><div class="brand">AUTOGEN　/　PHM　·　V1</div>
    <h1>工业模型设计输入助手</h1>
    <p>定义预测任务与可用数据，生成可交付给建模程序的输入包。</p></div>
  <div><div class="brand">本地编辑　·　离线可用</div><p>不上传数据，关闭前请下载保存。</p></div>
</div></div></header>
<div class="wrap">
  <div class="row toolbar">
    <label for="example">起始示例</label><select id="example"></select>
    <button id="load">导入 JSON</button><input type="file" hidden id="upload" accept=".json,application/json">
    <button id="edit">查看与编辑 JSON</button>
  </div>
  <nav aria-label="跳至"><a href="#asset">01　建模对象</a><a href="#task">02　预测目标</a>
    <a href="#input">03　输入通道</a><a href="#data">04　数据划分</a>
    <a href="#budget">05　设计预算</a><a href="#lifecycle">06　更新与验收</a>
    <a href="#export">下载与预检 ↓</a></nav>
  <noscript>请使用支持 JavaScript 的本地浏览器打开此文件。</noscript>
  <main>
    <div id="fields"></div>
    <aside id="export">
      <h2>输入包预览</h2>
      <div role="status" id="status" class="info"></div>
      <div id="issues"></div>
      <p id="summary"></p>
      <p id="shape"></p>
      <button id="bundle" class="primary">下载输入包  ↓  ZIP</button>
      <p>包含配置和空白 CSV 表头。示例值均需核实，尤其是数据授权、单位与门槛。</p>
      <h3>逐个下载文件</h3><div id="files"></div>
      <p id="format"></p>
      <h3>填入数据后严格预检</h3>
      <p>解压得到 my-data 目录。填写 UTF-8 数据，在已安装项目的环境中，从目录外运行</p>
      <pre>python -m phm_design.design_input check --bundle my-data --output check.json</pre>
      <p>网页仅检查部分字段与关联规则。CSV 内容、设备隔离和训练支持范围以程序检查结果为准。</p>
    </aside>
  </main>
</div>
<dialog id="editor">
  <h2>编辑 contract.json</h2>
  <p>可在此调整候选搜索范围 search 或补充扩展说明 extensions。应用后覆盖当前表单。</p>
  <textarea id="source" aria-label="完整 JSON" spellcheck="false"></textarea>
  <p id="error" role="alert"></p>
  <div class="row"><button id="cancel">取消</button><button id="apply" class="primary">应用到表单</button></div>
</dialog>
<script type="application/json" id="seed">/*DATA*/</script>
<script>
'use strict';
const $ = id => document.getElementById(id);
const {templates,schema,reserved,maxValues} = JSON.parse($('seed').textContent);
const own = (obj,key) => Object.prototype.hasOwnProperty.call(obj,key);
const copy = x => JSON.parse(JSON.stringify(x));
const isObject = x => x !== null && typeof x === 'object' && !Array.isArray(x);
const names = {
  sequence:'固定窗口时序',tabular:'单行表格',
  classification:'分类', anomaly_detection:'异常检测', regression:'数值回归',
  forecasting:'未来值预测', remaining_life:'剩余寿命估计',
  synthetic:'合成数据',measured:'实测数据',native_physics_simulation:'物理仿真',unknown:'来源待核实',
  physical_group:'按物理设备隔离',temporal_forward:'按时间前推',
  initial:'初次建模',update:'增量更新',approved_drift:'已确认漂移',new_devices:'新增设备',new_labels:'新增标注',
  rms:'均方根',mean:'均值',median:'中位数',
  worst_recall_specificity:'最差召回率与特异度',macro_f1:'宏平均 F1',mae:'平均绝对误差',
  health_deviation:'健康偏离度',concordance:'一致性指数'
};
const examples = {
  pump:'泵 · 振动故障诊断', furnace:'工业炉 · 温度与电流异常检测',quality:'车床 · 成品外径回归',
  sorting:'分拣机 · 三分类',life:'轴承 · 剩余寿命与删失','pump-update':'泵 · 追加设备与无标签适配',
  blank:'＋ 自定义设备与任务'
};
function blank() {
  return {
    schema:schema.properties.schema.const,project_id:'',asset:{type_id:'',family:''},
    task:{kind:'classification',target:'',definition:'',label_source:'',labels:[]},
    input:{layout:'tabular',channels:[{name:'',modality:'',unit:'',available_at_decision:false}]},
    data:{origin:'unknown',license:'',split:'physical_group',embargo_seconds:0},
    objective:{metric:'macro_f1'},budget:copy(templates.quality.budget),lifecycle:{mode:'initial'}
  };
}
function el(tag,parent,text,cls) {
  const e = document.createElement(tag);
  if (text !== undefined) e.textContent = text;
  if (cls) e.className = cls;
  if (parent) parent.append(e);
  return e;
}
function button(parent,text,action,cls) {
  const b = el('button',parent,text,cls);
  b.type = 'button';
  b.onclick = action;
  return b;
}
function ruleAt(path) {
  return path.split('/').slice(1).reduce((r,k) => r.items || r.properties[k],schema);
}
// Only the JSON Schema vocabulary used by this catalog is needed for local feedback.
function inspect(v,r=schema,path='',errors=[]) {
  const add = (hint,p=path) => errors.push([p,hint]);
  if (r === false) { add('当前条件下请移除此字段'); return errors; }
  const kinds = {object:isObject(v),array:Array.isArray(v),integer:Number.isSafeInteger(v),
    string:typeof v === 'string',number:Number.isFinite(v),boolean:typeof v === 'boolean'};
  if (r.type && !kinds[r.type]) { add('请填写正确类型的值'); return errors; }
  if (own(r,'const') && v !== r.const) add('需要填写 '+r.const);
  if (r.enum && !r.enum.includes(v)) add('请选择允许的值');
  if (r.pattern && !new RegExp(r.pattern).test(v))
    add(r.pattern==='\\S' ? '请填写内容' : path.endsWith('/parent_version') ?
        '请填写 64 位小写十六进制版本号' : '以英文字母开头，仅含字母、数字、点、下划线或短横线，最多 96 位');
  if (r.maxLength && [...v].length > r.maxLength) add('最多 '+r.maxLength+' 个字符');
  if (typeof v === 'number') {
    if (v < r.minimum) add('不得小于 '+r.minimum);
    if (v > r.maximum) add('不得大于 '+r.maximum);
    if (v <= r.exclusiveMinimum) add('必须大于 '+r.exclusiveMinimum);
  }
  if (Array.isArray(v)) {
    if (v.length < r.minItems) add('至少填写 '+r.minItems+' 项');
    if (v.length > r.maxItems) add('最多填写 '+r.maxItems+' 项');
    if (r.uniqueItems && new Set(v).size !== v.length) add('各项必须唯一');
    if (r.items) v.forEach((item,i) => inspect(item,r.items,path+'/'+i,errors));
  }
  if (isObject(v)) {
    for (const k of r.required || []) if (!own(v,k)) add('请填写必填项',path+'/'+k);
    for (const [k,item] of Object.entries(v)) {
      const p = path+'/'+k;
      if (r.propertyNames && !new RegExp(r.propertyNames.pattern).test(k)) add('请使用 team.note 形式的扩展名',p);
      if (r.properties && own(r.properties,k)) inspect(item,r.properties[k],p,errors);
      else if (r.additionalProperties === false) add('未知字段',p);
      else if (isObject(r.additionalProperties)) inspect(item,r.additionalProperties,p,errors);
    }
  }
  for (const rule of r.allOf || []) inspect(v,rule,path,errors);
  if (r.if && inspect(v,r.if).length === 0) inspect(v,r.then,path,errors);
  return errors;
}

let current = 'pump', contract = copy(templates.pump), dirty = false;
function shape(c) {
  const sequence = c.input.layout === 'sequence', kind = c.task.kind;
  const classification = kind === 'classification', anomaly = kind === 'anomaly_detection';
  const binary = classification && c.task.labels?.length === 2;
  const monitor = sequence && (anomaly || (binary && !!c.monitor));
  const table = !sequence && (classification || kind === 'regression');
  const temporal = c.data.split === 'temporal_forward';
  return {sequence,kind,classification,anomaly,binary,monitor,table,temporal,
    update:c.lifecycle.mode === 'update', canRegister:monitor && binary && !temporal};
}
function issues(c) {
  const errors = inspect(c);
  const {input,task,monitor,budget,search,lifecycle} = c;
  if (task.healthy_label && !task.labels.includes(task.healthy_label))
    errors.push(['/task/healthy_label','请从类别列表中指定健康类']);
  const used = new Set(reserved.concat(task.target.toLowerCase()));
  function unique(key,path) {
    const name = key.toLowerCase();
    if (used.has(name)) errors.push([path,'与其他列、目标或保留字段冲突，请改名']);
    used.add(name);
  }
  if (input.time_field) unique(input.time_field,'/input/time_field');
  input.channels.forEach((channel,i) => {
    unique(channel.name,'/input/channels/'+i+'/name');
    if (channel.sampling_hz !== input.channels[0].sampling_hz)
      errors.push(['/input/channels/'+i+'/sampling_hz','请先将所有通道对齐至同一采样率']);
  });
  if (input.window_samples * input.channels.length > maxValues)
    errors.push(['/input/window_samples','单窗口采样值总量不得超过 '+maxValues]);
  if (monitor && !(monitor.clear_z < monitor.warning_z && monitor.warning_z < monitor.alarm_z))
    errors.push(['/monitor/warning_z','请保证解除值 < 预警值 < 报警值']);
  if (search?.encoders?.length > budget.max_trials)
    errors.push(['/budget/max_trials','试验数至少应覆盖指定的全部编码器']);
  if (lifecycle.mode === 'update') {
    if (!shape(c).canRegister)
      errors.push(['/lifecycle/mode','仅支持按设备隔离且启用健康监测的时序二分类更新']);
    if (/^0{64}$/.test(lifecycle.parent_version))
      errors.push(['/lifecycle/parent_version','请用登记库中的实际父版本替换示例占位值']);
    if (!c.acceptance) errors.push(['/acceptance','更新需配置验收门槛']);
  }
  return errors;
}
function setMonitor(c,enabled) {
  if (enabled) {
    c.monitor ??= copy(templates.pump.monitor || {});
    for (const ch of c.input.channels) ch.statistic ??= 'mean';
  } else {
    delete c.monitor;
    for (const ch of c.input.channels) {
      delete ch.statistic;
      delete ch.scale_floor;
    }
  }
}
function revise(path) {
  // Recompute conditional fields only on explicit edits, never while loading a contract.
  const c = contract, {input,task,data,budget,lifecycle} = c;
  const {sequence,classification,binary,anomaly,monitor,kind,table,temporal,update} = shape(c);
  if (['/task/kind','/task/labels','/input/layout'].includes(path)) {
    if (classification || anomaly) {
      task.labels ??= [];
      delete task.unit;
    } else {
      delete task.labels;
      delete task.healthy_label;
    }
    if (kind !== 'forecasting') delete task.horizon_seconds;
    if (sequence) input.time_field ??= 'time_utc';
    else {
      delete input.time_field;
      delete input.window_samples;
      for (const ch of input.channels) delete ch.sampling_hz;
    }
    setMonitor(c,monitor);
    if ((!monitor || !binary) && !update) delete c.acceptance;
    if (!(classification && sequence)) delete c.search;
    if (!(classification || table)) delete budget.max_parameters;
    c.objective.metric = classification ? (sequence && binary ? 'worst_recall_specificity' : 'macro_f1')
      : anomaly ? 'health_deviation' : kind === 'remaining_life' ? 'concordance' : 'mae';
  }
  if (path === '/data/split') data.embargo_seconds = temporal ? null : 0;
  if (path === '/lifecycle/mode') {
    if (update) {
      Object.assign(lifecycle,{parent_version:'',trigger:'new_devices',use_unlabeled:false});
      c.acceptance ??= copy(templates.pump.acceptance || {});
    } else c.lifecycle = {mode:'initial'};
  }
}
function panel(id,num,title,help) {
  const box = el('section',$('fields'));
  box.id = id;
  const h = el('h2',box);
  el('span',h,num,'badge');
  h.append(title);
  if (help) el('p',box,help,'help');
  return box;
}
const grid = parent => el('div',parent,undefined,'grid');
function field(parent,path,title,options={}) {
  const keys = path.slice(1).split('/'), key = keys.pop();
  const obj = keys.reduce((node,k) => node[k],contract);
  const rule = ruleAt(path), optional = options.optional;
  const label = el('label',parent,title,options.wide ? 'wide' : '');
  const initiallyBinary = key === 'labels' && shape(contract).binary;
  if (!optional) el('span',label,' *');
  const number = ['number','integer'].includes(rule.type);
  const select = !!rule.enum || rule.type === 'boolean';
  const control = el(select ? 'select' : options.textarea ? 'textarea' : 'input',label);
  control.id = path;
  control.title = rule.description;
  control.required = !optional;
  control.disabled = !!options.disabled;
  if (select) {
    if (optional || obj[key] == null) control.add(new Option('请选择',''));
    if (rule.enum) for (const item of rule.enum) control.add(new Option(names[item] || item,item));
    else for (const value of [true,false]) control.add(new Option(value ? '是' : '否',String(value)));
  } else if (number) {
    control.type = 'number';
    control.step = rule.type === 'integer' ? 1 : 'any';
    if (rule.minimum !== undefined) control.min = rule.minimum;
    if (rule.maximum !== undefined) control.max = rule.maximum;
  }
  control.value = Array.isArray(obj[key]) ? obj[key].join(', ') : obj[key] ?? '';
  control.placeholder = options.placeholder || rule.description;
  control[select ? 'onchange' : 'oninput'] = () => {
    dirty = true;
    const val = control.value;
    if (optional && val === '') delete obj[key];
    else if (number) obj[key] = val === '' ? null : Number(val);
    else if (rule.type === 'array') obj[key] = val.trim().split(/[\s,，]+/).filter(Boolean);
    else if (rule.type === 'boolean') obj[key] = val === 'true';
    else obj[key] = val;
    if (key === 'labels') {
      // A blur-triggered redraw swallows the click into the next field. Change
      // layout only when a complete label list crosses the binary boundary.
      const s = shape(contract);
      if (s.sequence && s.classification && obj[key].length >= 2 && s.binary !== initiallyBinary) {
        const start = control.selectionStart, end = control.selectionEnd;
        revise(path);
        draw();
        $(path).value = val;
        $(path).focus({preventScroll:true});
        $(path).setSelectionRange(start,end);
        return;
      }
    } else revise(path);
    if (options.refresh) draw();
    else preview();
  };
}
function renderTask(c,s) {
  const asset = panel('asset','01','建模对象','星号为当前必填项。标识以英文字母开头，可用字母、数字、点、下划线和短横线。说明文字可用中文。');
  const a = grid(asset);
  field(a,'/project_id','项目标识',{wide:true});
  field(a,'/asset/type_id','设备类型');
  field(a,'/asset/family','设备族');
  field(a,'/asset/description','设备用途、工况与适用边界',{wide:true,optional:true,textarea:true});
  const task = panel('task','02','预测目标','切换任务或数据形式时会移除不适用的配置。请同步核对目标定义、单位、真值来源与监测参数。');
  const t = grid(task);
  field(t,'/task/kind','建模任务',{refresh:true});
  field(t,'/input/layout','每个样本的数据形式',{refresh:true});
  field(t,'/task/target','预测目标标识',{wide:true});
  field(t,'/task/definition','具体预测什么，在哪一时刻判定',{wide:true,textarea:true});
  field(t,'/task/label_source','真值由谁、如何、何时确认',{wide:true,textarea:true});
  if (s.classification || s.anomaly) {
    field(t,'/task/labels','全部类别标识（逗号分隔）');
    field(t,'/task/healthy_label','健康类别标识',{optional:!s.anomaly && !s.monitor});
    if (s.anomaly) el('p',task,'异常检测只定义健康与异常两类。train.csv 仅填写经确认的健康样本，每工况至少两台设备、三个健康窗。','help');
    if (s.table) el('p',task,'每个声明类别需出现在至少两台训练设备上，健康类别可留空。','help');
    if (s.sequence && s.binary) {
      el('p',task,'初次训练至少两台设备，每台训练设备都要提供两类标签。每窗最多 4096 点。','help');
      const label = el('label',task,undefined,'help');
      const toggle = el('input',label);
      toggle.type = 'checkbox';
      toggle.id = 'health';
      toggle.checked = s.monitor;
      label.append('启用健康监测与版本验收');
      el('p',task,'普通二分类可关闭监测，省略健康类和偏离阈值。省略健康类时首个类别对应输出 0。开启监测后须指定健康类与每个通道的统计量、尺度下限。');
      toggle.onchange = () => {
        if (!toggle.checked) {
          if (s.update && !confirm('关闭监测会清除本次更新配置和验收门槛，是否继续？')) {
            toggle.checked = true;
            return;
          }
          delete c.acceptance;
          c.lifecycle = {mode:'initial'};
        }
        setMonitor(c,toggle.checked);
        dirty = true;
        draw();
      };
    }
  } else {
    field(t,'/task/unit','预测量单位');
    if (s.kind === 'forecasting') field(t,'/task/horizon_seconds','预测提前量（秒）');
    if (s.kind === 'remaining_life') el('p',task,'target 填剩余寿命或删失时长，event_observed 填 1 表示已失效，0 表示右删失。','help');
  }
  const enabled = !s.temporal && (s.monitor || s.table || (s.sequence && s.binary)) && (!s.update || s.canRegister);
  const hint = enabled ? '当前组合可进入自动设计预检。' : '可描述此组合，当前版本仅支持按设备隔离的时序二分类与异常检测、表格分类与回归。其中启用健康监测的时序二分类支持更新。';
  el('div',task,'主指标 · '+names[c.objective.metric]+'　'+hint,'info'+(enabled ? '' : ' warn'));
}
function renderChannels(c,s) {
  const box = panel('input','03','输入通道','按 CSV 列顺序填写。仅纳入决策时可得到的测量值，排除设备编号、目标和未来信息。');
  if (s.sequence) {
    const t = grid(box);
    field(t,'/input/time_field','信号表时间列名');
    field(t,'/input/window_samples','每窗采样点数');
    el('p',box,'通道需等频同步，采样率至少 0.000001 Hz。'+
      (s.monitor ? '尺度下限与统计量同单位，可根据测量分辨率和背景噪声设定。' : ''),'help');
  }
  const channels = c.input.channels;
  channels.forEach((ch,i) => {
    const path = '/input/channels/'+i+'/';
    const card = el('div',box,undefined,'channel');
    const heading = el('div',card,undefined,'row');
    el('h3',heading,'测量通道 '+(i+1));
    button(heading,'移除此通道',() => {
      channels.splice(i,1);
      dirty = true;
      draw();
    }).disabled = channels.length === 1;
    const t = grid(card);
    field(t,path+'name','列名');
    field(t,path+'modality','测量模态');
    field(t,path+'unit','单位');
    if (s.sequence) {
      field(t,path+'sampling_hz','采样率（Hz）');
      if (s.monitor) {
        field(t,path+'statistic','窗口统计量');
        field(t,path+'scale_floor','尺度下限');
      }
    }
    field(t,path+'available_at_decision','决策时已可得');
    field(t,path+'description','测点、方向及预处理',{optional:true,wide:true});
  });
  button(box,'＋ 添加通道',() => {
    const channel = {name:'',modality:'',unit:'',available_at_decision:false};
    if (s.sequence) channel.sampling_hz = channels[0].sampling_hz;
    if (s.monitor) channel.statistic = 'mean';
    channels.push(channel);
    dirty = true;
    draw();
    $('/input/channels/'+(channels.length-1)+'/name').focus();
  },'help').disabled = channels.length >= ruleAt('/input/channels').maxItems;
  if (s.monitor) {
    el('h3',box,'偏离监测','help');
    el('p',box,'解除值 < 预警值 < 报警值。请用设备允许范围校核示例值。');
    const m = grid(box);
    field(m,'/monitor/clear_z','解除值（z）');
    field(m,'/monitor/warning_z','预警值（z）');
    field(m,'/monitor/alarm_z','报警值（z）');
    field(m,'/monitor/raise_windows','触发连续窗数');
    field(m,'/monitor/clear_windows','解除连续窗数');
  }
}
function renderPolicy(c,s) {
  const d = grid(panel('data','04','数据来源与划分',s.temporal ?
    '时间前推需要明确隔离间隔，避免窗口或预测期重叠。' : '物理隔离时，同一设备的记录不得跨集合，隔离间隔固定为 0。'));
  field(d,'/data/origin','来源类型');
  field(d,'/data/license','授权依据与使用范围');
  field(d,'/data/split','样本划分',{refresh:true});
  field(d,'/data/embargo_seconds','隔离间隔（秒）',{disabled:!s.temporal});
  const b = grid(panel('budget','05','设计预算','用户无需指定网络层。时序分类可在 JSON 中调整或删除 search 候选范围。'));
  field(b,'/budget/max_trials','候选试验上限');
  field(b,'/budget/max_fit_seconds','训练时间预算（秒）');
  field(b,'/budget/max_memory_mb','内存预算（MB）');
  field(b,'/budget/seed','随机种子');
  if (s.classification || s.table) field(b,'/budget/max_parameters','模型参数量上限',{optional:true});
  const box = panel('lifecycle','06','更新与验收','登记和更新仅支持按设备隔离且启用健康监测的时序二分类。两者都需验收门槛，新增设备请复制已激活版本的配置，只调整 lifecycle。');
  const t = grid(box);
  field(t,'/lifecycle/mode','当前阶段',{refresh:true,disabled:!s.canRegister && !s.update});
  if (!s.canRegister && !s.update && !c.acceptance) return;
  if (s.update) {
    field(t,'/lifecycle/trigger','更新原因');
    field(t,'/lifecycle/parent_version','当前激活的父版本 SHA-256',{wide:true});
    field(t,'/lifecycle/use_unlabeled','使用无标签适配数据');
    el('p',box,'无论触发原因，本批只追加新设备。父版本应从登记记录复制，不可使用示例占位值。','help');
  }
  const row = el('div',box,undefined,'row help');
  el('h3',row,'验收门槛');
  if (!s.update || !c.acceptance) button(row,c.acceptance ? '移除门槛，仅设计' : '添加验收门槛',() => {
    if (c.acceptance) delete c.acceptance;
    else c.acceptance = copy(templates.pump.acceptance || {});
    dirty = true;
    draw();
  });
  if (c.acceptance) {
    el('p',box,'比例按 0 至 1 填写，例如 0.95 对应 95%。示例值不代表现场放行要求。');
    const a = grid(box);
    field(a,'/acceptance/min_devices','最少独立设备数');
    field(a,'/acceptance/min_recall','召回率下限');
    field(a,'/acceptance/max_false_alarm','误报率上限');
    field(a,'/acceptance/max_regression','相对父版最大允许退化');
    field(a,'/acceptance/alpha','校准尾部概率（0 < α ≤ 0.2）');
  }
}

function draw() {
  $('fields').replaceChildren();
  const s = shape(contract);
  renderTask(contract,s);
  renderChannels(contract,s);
  renderPolicy(contract,s);
  preview();
}
function buildFiles(c) {
  const {sequence,kind,update,canRegister} = shape(c);
  const meta = ['record_id','physical_id','session_id','environment_id','start_utc','end_utc'];
  const channels = c.input.channels.map(ch => ch.name);
  const tail = sequence ? [] : channels;
  const target = kind === 'remaining_life' ? ['target','event_observed'] : ['target'];
  const header = cols => cols.join(',')+'\r\n';
  const files = {
    'contract.json':JSON.stringify(c,null,2)+'\n',
    'train.csv':header([...meta,...target,...tail])
  };
  if (canRegister && (c.acceptance || update)) {
    files['calibration.csv'] = files['train.csv'];
    files['validation.csv'] = files['train.csv'];
  }
  if (c.lifecycle.use_unlabeled) files['unlabeled.csv'] = header([...meta,...tail]);
  if (sequence) files['signals/example.csv'] = header([c.input.time_field,...channels]);
  return files;
}
// ZIP "store" method. Only fixed local filenames and small UTF-8 text files are emitted.
function zip(files) {
  const encode = text => new TextEncoder().encode(text);
  const u16 = n => [n & 255,(n >>> 8) & 255];
  const u32 = n => [...u16(n), ...u16(n >>> 16)];
  const local = [], directories = [];
  let offset = 0;
  for (const [file,text] of Object.entries(files)) {
    const name = encode('my-data/'+file), bytes = encode(text);
    let crc = -1;
    for (const byte of bytes) {
      crc ^= byte;
      for (let i=0;i<8;i++) crc = (crc >>> 1) ^ ((crc & 1) ? 0xedb88320 : 0);
    }
    const common = [...u16(20), ...u16(0x800), ...u16(0), ...u16(0), ...u16(33),
      ...u32(~crc), ...u32(bytes.length), ...u32(bytes.length), ...u16(name.length), ...u16(0)];
    const head = new Uint8Array([...u32(0x04034b50), ...common, ...name]);
    local.push(head,bytes);
    directories.push(new Uint8Array([...u32(0x02014b50), ...u16(20), ...common,
      ...u16(0), ...u16(0), ...u16(0), ...u32(0), ...u32(offset), ...name]));
    offset += head.length + bytes.length;
  }
  const size = directories.reduce((sum,d) => sum+d.length,0);
  const count = u16(directories.length);
  const end = new Uint8Array([...u32(0x06054b50), ...u32(0), ...count, ...count,
    ...u32(size), ...u32(offset), ...u16(0)]);
  return new Blob([...local,...directories,end],{type:'application/zip'});
}
function download(name,blob) {
  const a = document.createElement('a');
  a.download = name;
  a.href = URL.createObjectURL(blob);
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href),10000);
}
function preview() {
  const errors = issues(contract);
  const status = $('status'), files = $('files'), list = $('issues');
  files.replaceChildren();
  list.replaceChildren();
  document.querySelectorAll('[aria-invalid]').forEach(node => node.removeAttribute('aria-invalid'));
  status.className = errors.length ? 'info warn' : 'info';
  status.textContent = errors.length ? '请先处理 '+errors.length+' 项提示' : '表单初检通过，待填入样本并严格预检';
  $('bundle').disabled = errors.length > 0;
  $('bundle').onclick = null;
  const {sequence,kind,update} = shape(contract);
  $('summary').textContent = [names[kind],names[contract.input.layout],contract.input.channels.length+' 个通道',
    names[contract.lifecycle.mode]].join('　/　');
  const dims = sequence ? [contract.input.window_samples || '待填',contract.input.channels.length]
    : [contract.input.channels.length];
  $('shape').textContent = '单样本输入 ['+dims.join(' × ')+']　→　'+(contract.task.target || '待填目标');
  $('format').textContent = '';
  if (errors.length) {
    for (const [path,hint] of errors) {
      const focus = $(path) || $(path.replace(/\/\d+$/,'')) || (path==='/acceptance' && $('lifecycle'));
      if (focus) focus.setAttribute('aria-invalid','true');
      const title = focus?.closest('label')?.firstChild?.textContent || path;
      button(list,title+' · '+hint,() => {
        if (!focus) return $('edit').click();
        focus.scrollIntoView({block:'center'});
        focus.focus({preventScroll:true});
      });
    }
    el('p',files,'修正后可下载配置与表头。');
    return;
  }
  const contents = buildFiles(contract);
  $('bundle').onclick = () => download('my-data.zip',zip(contents));
  for (const [name,text] of Object.entries(contents)) {
    const mime = name.endsWith('.csv') ? 'text/csv' : 'application/json';
    const b = button(files,'↓  '+name,() =>
      download(name.split('/').pop(),new Blob([text],{type:mime+';charset=utf-8'})),'file');
    b.title = name.endsWith('.csv') ? text.trim() : '保存完整配置';
  }
  $('format').textContent = '索引的起止时刻使用 UTC，含起点、不含终点，如 2026-01-01T00:00:00Z。'
    +(sequence ? '每条记录复制信号表头到 signals/<record_id>.csv，填写 '+contract.input.window_samples+' 行信号，删除占位文件。' :
      '每条记录的通道值直接填在索引末尾。')
    +(contents['validation.csv'] ? '验收需独立验证集。首次登记另需健康校准集，更新时按需补充校准，不用时删除空表。' : '')
    +(update ? '核对父版时在预检命令中追加 --registry fleet.db，路径换成已有登记库。' : '');
}
function editor(text) {
  $('source').value = text;
  $('error').textContent = '';
  $('editor').showModal();
}
function parse(text) {
  const value = JSON.parse(text);
  // JSON.parse alone silently discards repeated keys, including escaped spellings.
  const stack = [];
  for (const match of text.matchAll(/"(?:[^"\\]|\\.)*"\s*:?|[{}]/g)) {
    const token = match[0];
    if (token === '{') stack.push(new Set());
    else if (token === '}') stack.pop();
    else if (token.endsWith(':')) {
      const key = JSON.parse(token.slice(0,-1)), keys = stack[stack.length-1];
      if (keys.has(key)) throw new Error('字段重复 · '+key);
      keys.add(key);
    }
  }
  const errors = inspect(value);
  if (errors.length) throw new Error(errors.slice(0,5).map(e => e.join(' · ')).join('，'));
  return value;
}
const select = $('example');
for (const [id,title] of Object.entries(examples)) select.add(new Option(title,id));
select.add(new Option('自定义配置','custom'));
select.lastElementChild.disabled = true;
select.onchange = () => {
  if (dirty && !confirm('加载示例会覆盖当前修改，是否继续？')) {
    select.value = current;
    return;
  }
  current = select.value;
  contract = current === 'blank' ? blank() : copy(templates[current]);
  dirty = false;
  draw();
};
$('edit').onclick = () => editor(JSON.stringify(contract,null,2));
$('cancel').onclick = () => $('editor').close();
$('apply').onclick = () => {
  try {
    contract = parse($('source').value);
  } catch (err) {
    $('error').textContent = '未应用，原表单保持不变。'+err.message;
    return;
  }
  current = select.value = 'custom';
  dirty = true;
  $('editor').close();
  draw();
};
$('load').onclick = () => $('upload').click();
$('upload').onchange = async event => {
  const file = event.target.files[0];
  event.target.value = '';
  if (!file) return;
  try {
    if (file.size > 16*1024*1024) throw new Error('文件超过 16 MB');
    editor(new TextDecoder('utf-8',{fatal:true}).decode(await file.arrayBuffer()));
  } catch (err) {
    alert('未能打开 UTF-8 JSON。'+err.message);
  }
};
draw();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
