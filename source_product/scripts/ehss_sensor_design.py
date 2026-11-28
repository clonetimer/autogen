"""EHSS v1.3 source/validation adapter and matched-budget representation candidates."""
from pathlib import Path
import csv,json,re,hashlib
import numpy as np
from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import balanced_accuracy_score

CLASSES={'normal':None,'valve_internal_leakage':('directional_valve','internal_leakage'),'valve_coil_resistance':('directional_valve','coil_resistance_increase'),'valve_spool_friction':('directional_valve','spool_friction_increase'),'valve_asymmetry':('directional_valve','asymmetry_increase'),'cylinder_internal_leakage':('actuator','internal_leakage'),'cylinder_external_leakage':('actuator','external_leakage'),'cylinder_friction':('actuator','friction_increase'),'supply_pipe_blockage':('supply_pipe','blockage'),'filter_blockage':('supply_filter','blockage'),'pump_vol_efficiency':('supply_pump','volumetric_efficiency_loss'),'pump_leakage':('supply_pump','leakage_increase'),'pump_speed_loss':('pump_motor','speed_loss'),'pump_regulator_drift':('pump_regulator','regulator_drift')}
SENSORS=('position_m','velocity_m_s','pressure_a_pa','pressure_b_pa','temperature_a_k','temperature_b_k','supply_pressure_pa','supply_flow_m3_s','valve_spool_m','valve_current_a','pump_speed_rad_s')
GROUPS={'initial':SENSORS[:6],'hydraulic':SENSORS[:8],'actuator':SENSORS[:6]+SENSORS[8:]}
ROSTER=re.compile(r'(?P<name>normal|[a-z_]+?)(?:_s(?P<sev>20|50|80))?_e_(?P<exp>motion|load_probe|supply_probe)_(?P<role>train|val)_r(?P<rep>[012])(?:_task_step)?$')

def features(t,x,cmd,group,view):
    keys=GROUPS[group]; t=np.asarray(t,float); cmd=np.asarray(cmd,float)
    if t.ndim!=1 or len(t)<2 or not np.isfinite(t).all() or not (np.diff(t)>0).all() or not np.allclose(t,np.arange(len(t))*.01,atol=1e-8) or len(t)!=121: raise ValueError('expected 121 aligned samples 0..1.2 s')
    sel=(t>=.6-1e-9)&(t<=1.2+1e-9)
    z={k:np.asarray(x[k],float)[sel].copy() for k in keys}
    if any(not np.isfinite(v).all() for v in z.values()): raise ValueError('invalid required measurement')
    if view=='physics':
        if cmd.shape!=t.shape or not np.isfinite(cmd[sel]).all(): raise ValueError('missing command')
        z['position_m']-=cmd[sel]; a=z['pressure_a_pa'].copy(); b=z['pressure_b_pa'].copy(); z['pressure_a_pa']=a-b; z['pressure_b_pa']=(a+b)/2
        if 'supply_pressure_pa' in z: z['supply_pressure_pa']-=np.maximum(a,b)
    elif view!='raw': raise ValueError('invalid view')
    # Commands available to both designs: raw position + command moments vs tracking error + command moments.
    if cmd.shape!=t.shape or not np.isfinite(cmd[sel]).all(): raise ValueError('missing command')
    def stats(v): return [float(v.mean()),float(v.std()),float(np.sqrt(np.mean(v*v))),float(v[-1]-v[0])]
    return np.array([s for v in [*(z[k] for k in keys),cmd[sel]] for s in stats(v)])

def load(root,experiment='motion'):
    root=Path(root).resolve(); man=json.loads((root/'dataset_manifest.json').read_text(encoding='utf-8'))
    with (root/'scenario_index.csv').open(encoding='utf-8',newline='') as fh: idx=list(csv.DictReader(fh))
    if man['schema_version']!='ehss-diagnosis-dataset/1.3' or man['scenario_count']!=len(idx) or man['finite'] is not True: raise ValueError('manifest mismatch')
    records=[]; ids=set(); seeds=set(); hashes=set()
    for row in idx:
        if row['split'] not in ('train','val'): raise ValueError('source-only export required; protected role rejected')
        if row['experiment_id']!=experiment: continue
        sid=row['scenario_id']; m=ROSTER.fullmatch(sid)
        if not m or m['name'] not in CLASSES or m['role']!=row['split'] or m['exp']!=experiment or row['task_id']!='step': raise ValueError('unexpected roster')
        label=m['name']; sev=int(m['sev'] or 0); rep=int(m['rep']); expected_rep={'train':{0,1},'val':{2}}[row['split']]
        if rep not in expected_rep or (label=='normal')!=(sev==0): raise ValueError('unexpected replicate or severity')
        p=(root/row['path']).resolve(); directory=(root/'scenarios'/sid).resolve()
        if not directory.is_relative_to(root) or p!=directory/'timeseries.csv': raise ValueError('unsafe path')
        md=json.loads((directory/'metadata.json').read_text()); data=p.read_bytes(); sha=hashlib.sha256(data).hexdigest(); seed=int(row['seed'])
        if sid in ids or seed in seeds or sha in hashes: raise ValueError('duplicate scenario, seed or data bytes')
        if md['schema_version']!=man['schema_version'] or any(md[k]!=row[k] for k in ('scenario_id','split','experiment_id','task_id')) or md['seed']!=seed or md['finite'] is not True: raise ValueError('metadata mismatch')
        fs=md['faults']; pair=CLASSES[label]
        if (pair is None and fs) or (pair is not None and (len(fs)!=1 or (fs[0]['target'],fs[0]['mode'])!=pair or abs(fs[0]['severity']-sev/100)>1e-8 or abs(fs[0]['start_time_s']-.4)>1e-8)): raise ValueError('fault metadata mismatch')
        rr=list(csv.DictReader(data.decode().splitlines()));
        if len(rr)!=121 or int(row['sample_count'])!=121 or md['sample_count']!=121: raise ValueError('row count')
        t=np.array([float(r['time_s']) for r in rr]); cmd=np.array([float(r['command_m']) for r in rr]); x={}
        if any(r['scenario_id']!=sid or r['split']!=row['split'] for r in rr): raise ValueError('row identity')
        for k in SENSORS:
            x[k]=np.array([float(r['measurement_'+k]) if r['measurement_'+k+'_valid']=='1' else np.nan for r in rr]);
        records.append(dict(id=sid,role=row['split'],label=list(CLASSES).index(label),rep=rep,seed=seed,sha=sha,feat={g:{v:features(t,x,cmd,g,v) for v in ('raw','physics')} for g in GROUPS})); ids.add(sid); seeds.add(seed); hashes.add(sha)
    expected={(name,sev,role,rep) for name in CLASSES for sev in ([0] if name=='normal' else [20,50,80]) for role,reps in [('train',[0,1]),('val',[2])] for rep in reps}
    actual={(ROSTER.fullmatch(r['id'])['name'],int(ROSTER.fullmatch(r['id'])['sev'] or 0),r['role'],r['rep']) for r in records}
    if len(records)!=120 or actual!=expected: raise ValueError('expected complete 80/40 source/validation step cohort')
    return records

def search(X,y,groups):
    # Two fixed group folds; same four candidates for each representation.
    cv=list(StratifiedGroupKFold(2,shuffle=True,random_state=17).split(X,y,groups)); n=len(CLASSES)
    if any(set(y[a])!=set(range(n)) or set(y[b])!=set(range(n)) for a,b in cv):
        # Explicit fallback: use replicate-index groups defined by caller; no weaker splits.
        raise ValueError('source fold class coverage inadequate')
    candidates=[('lr_C0.1',make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=3000))),('lr_C1',make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=3000))),('rf_depth5',RandomForestClassifier(n_estimators=80,max_depth=5,random_state=17,n_jobs=1)),('rf_depthNone',RandomForestClassifier(n_estimators=80,max_depth=None,random_state=17,n_jobs=1))]
    scores=[]; best=None
    for name,model in candidates:
        p=np.empty((len(X),n));
        for a,b in cv: p[b]=clone(model).fit(X[a],y[a]).predict_proba(X[b])
        s=balanced_accuracy_score(y,p.argmax(1)); scores.append({'candidate':name,'source_oof_balanced_accuracy':float(s)})
        if best is None or s>best[0]: best=(s,name,model,p)
    return best[2].fit(X,y),best[3],best[1],scores
