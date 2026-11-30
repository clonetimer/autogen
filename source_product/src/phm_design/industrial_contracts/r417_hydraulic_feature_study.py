"""R4.17 frozen measured hydraulic test-rig feature study.

Same cycles, observable sensors, feature width, estimator, seed and fit count.
Only the representations differ. No label or condition metadata in features.
Group-heldout combinations of other component conditions, with a two-cycle
purge. This is one rig, not independent-device validation.
"""
from __future__ import annotations
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile
import argparse
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from phm_design.industrial_contracts.pipeline_design import fit_preprocessor,apply_preprocessor

SCHEMA="phm.autogen.r417.hydraulic-feature-comparison.v1"
DATASET_DOI="10.24432/C5CW21"
ROWS=2205
CHANNELS=("PS1","FS1","EPS1")
GENERIC=tuple(f"{ch}_{stat}" for ch in CHANNELS for stat in ("mean","std","rms","range"))
MECHANISM=("hydraulic_power_proxy_mean","hydraulic_power_proxy_std",
           "power_difference_proxy_mean","power_difference_proxy_std",
           "cycle_energy_ratio_proxy","flow_pressure_slope","flow_pressure_residual_rms",
           "pressure_flow_zero_lag_corr","pressure_flow_peak_corr","pressure_flow_peak_lag_s",
           "power_proxy_input_corr","input_power_fit_residual_rms")
PROTOCOL={"dataset_doi":DATASET_DOI,"scope":"SINGLE_MEASURED_TEST_RIG_CONDITION_HOLDOUT",
          "sensors":list(CHANNELS),"alignment":"PS1/EPS1 nonoverlapping 10-sample means to FS1 10 Hz",
          "record":"one complete 60s cycle; no window pseudoreplication",
          "eligibility":"stable profile flag 0 only; no missing imputation",
          "tasks":{"pump_leakage":{"target":2,"healthy":0},"valve_switching":{"target":1,"healthy":100}},
          "primary_task":"pump_leakage","secondary_task":"valve_switching",
          "grouping":"tuple of three other component condition labels, not input features",
          "n_splits":5,"purge_neighbor_cycles":2,
          "arms":{"generic":list(GENERIC),"mechanism":list(MECHANISM)},
          "estimators":{"LogisticRegression":{"max_iter":400,"C":1.0,"random_state":17},
                        "RandomForestClassifier":{"n_estimators":40,"n_jobs":1,"random_state":17}},
          "preprocessing":"standard_scale inside each training fold only",
          "tuning":False,"llm_calls":0,"truth_or_condition_metadata_in_features":False,
          "sensor_mapping_limit":"PS1 pressure, FS1 primary circuit flow, EPS1 motor power; p*q is a proxy, not calibrated pump efficiency"}
def _hash(raw):return hashlib.sha256(raw).hexdigest()
def _digest(value):return _hash(json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode())

def _member(z,name):
    found=[x for x in z.infolist() if Path(x.filename).name==name and not x.is_dir()]
    if len(found)!=1 or found[0].file_size>150_000_000:raise ValueError("missing/ambiguous/oversized dataset member: "+name)
    return z.read(found[0])

def load_dataset(path):
    with ZipFile(path) as outer:
        z=outer; nested=None
        if not any(Path(x).name=="profile.txt" for x in outer.namelist()):
            candidates=[x for x in outer.infolist() if x.filename.lower().endswith(".zip") and x.file_size<=100_000_000]
            if len(candidates)!=1:raise ValueError("unexpected UCI archive structure")
            nested=ZipFile(io.BytesIO(outer.read(candidates[0])));z=nested
        try:
            mats={};hashes={}
            for name,width in (("PS1.txt",6000),("FS1.txt",600),("EPS1.txt",6000),("profile.txt",5)):
                raw=_member(z,name);hashes[name]=_hash(raw)
                arr=np.loadtxt(io.BytesIO(raw),dtype=np.float64)
                if arr.shape!=(ROWS,width) or not np.isfinite(arr).all():raise ValueError("unexpected shape or nonfinite: "+name)
                if width==6000:arr=arr.reshape(ROWS,600,10).mean(axis=2)
                mats[name]=arr
        finally:
            if nested:nested.close()
    profile=mats["profile.txt"]
    expected=({3,20,100},{73,80,90,100},{0,1,2},{90,100,115,130},{0,1})
    if any(set(profile[:,i])!=v for i,v in enumerate(expected)):raise ValueError("unexpected condition coding")
    return np.stack([mats[n+".txt"] for n in CHANNELS],axis=1),profile,hashes

def _corr(x,y):
    a=x-x.mean();b=y-y.mean();den=float(np.linalg.norm(a)*np.linalg.norm(b))
    return float(np.dot(a,b)/den) if den>1e-12 else 0.0
def _linear(x,y):
    a=x-x.mean();b=y-y.mean();den=float(a@a)
    slope=float(a@b/den) if den>1e-12 else 0.
    return slope,float(np.sqrt(np.mean((b-slope*a)**2)))
def recipes(cycle):
    x=np.asarray(cycle,dtype=float)
    if x.shape!=(3,600) or not np.isfinite(x).all():raise ValueError("expected aligned physical channels only")
    p,q,w=x
    generic=[float(v) for a in x for v in (a.mean(),a.std(),np.sqrt(np.mean(a*a)),np.ptp(a))]
    hp=p*q*(100000/60000) # bar*l/min -> W; NOT a certified pump boundary
    diff=w-hp
    slope,res=_linear(p,q)
    lags=[]
    for lag in range(-10,11):
        a,b=(p[:-lag],q[lag:]) if lag>0 else ((p[-lag:],q[:lag]) if lag<0 else (p,q))
        lags.append((lag,_corr(a,b)))
    lag,peak=min(lags,key=lambda t:(-abs(t[1]),abs(t[0]),t[0]))
    _,power_res=_linear(hp,w)
    energy=float(hp.sum()/w.sum()) if abs(float(w.sum()))>1e-12 else 0.
    mechanism=[float(v) for v in (hp.mean(),hp.std(),diff.mean(),diff.std(),energy,
                    slope,res,_corr(p,q),peak,lag/10.,_corr(hp,w),power_res)]
    if len(generic)!=len(mechanism) or not np.isfinite(generic+mechanism).all():raise ValueError("invalid features")
    return {"generic":generic,"mechanism":mechanism}

def make_folds(profile,target,healthy):
    eligible=np.flatnonzero(profile[:,4]==0)
    groups=np.array(["|".join(str(int(profile[i,j])) for j in range(4) if j!=target) for i in eligible])
    y=(profile[eligible,target]!=healthy).astype(int)
    folds=[]
    for train,test in GroupKFold(n_splits=5).split(eligible,y,groups):
        fit=eligible[train];score=eligible[test]
        # Purge neighbors in original cycle order before model/preprocess fit.
        forbidden={int(i)+delta for i in score for delta in range(-2,3)}
        fit=np.array([i for i in fit if int(i) not in forbidden],dtype=int)
        if set(fit)&set(score) or len(fit)==0 or set((profile[fit,target]!=healthy).astype(int))!={0,1}:
            raise ValueError("fold lacks two training classes after purge")
        if set((profile[score,target]!=healthy).astype(int))!={0,1}:
            raise ValueError("fold lacks two test classes")
        tg={tuple(profile[i,j] for j in range(4) if j!=target) for i in fit}
        sg={tuple(profile[i,j] for j in range(4) if j!=target) for i in score}
        if tg&sg:raise ValueError("condition group leakage")
        folds.append((fit,score))
    return folds

def run(path,output):
    import torch_like as tl
    import sklearn
    x,profile,hashes=load_dataset(path)
    # Extract before target labels or group identities enter any model.
    features={arm:[] for arm in PROTOCOL["arms"]}
    for cycle in x:
        for arm,values in recipes(cycle).items():features[arm].append(values)
    features={k:np.asarray(v) for k,v in features.items()}
    results={}
    for task,policy in PROTOCOL["tasks"].items():
        target,healthy=policy["target"],policy["healthy"];y=(profile[:,target]!=healthy).astype(int)
        folds=make_folds(profile,target,healthy);report=[]
        for arm,cols in PROTOCOL["arms"].items():
            for algo,opts in PROTOCOL["estimators"].items():
                predictions=[];truth=[];per_fold=[]
                for i,(fit,score) in enumerate(folds):
                    scaler=fit_preprocessor("standard_scale",cols,features[arm][fit].tolist())
                    train=apply_preprocessor(scaler,features[arm][fit].tolist())
                    test=apply_preprocessor(scaler,features[arm][score].tolist())
                    descriptor=tl.get_estimator_info(algo)
                    if descriptor["kind"]!="classification":raise RuntimeError("wrong provider capability")
                    runtime=tl.as_runtime(tl.create_estimator(algo,**opts))
                    if not runtime.supports("fit") or not runtime.supports("predict"):raise RuntimeError("provider operation unavailable")
                    runtime.fit(train,y[fit].tolist())
                    pred=np.asarray(runtime.predict(test),dtype=int)
                    if pred.shape!=y[score].shape or not set(pred).issubset({0,1}):raise ValueError("bad provider predictions")
                    tn,fp,fn,tp=confusion_matrix(y[score],pred,labels=[0,1]).ravel()
                    per_fold.append({"fold":i+1,"fit_count":len(fit),"test_count":len(score),
                            "fit_ids_sha256":_digest(fit.tolist()),"score_ids_sha256":_digest(score.tolist()),
                            "preprocessor_sha256":scaler["state_sha256"],
                            "balanced_accuracy":float(balanced_accuracy_score(y[score],pred)),
                            "tn":int(tn),"fp":int(fp),"fn":int(fn),"tp":int(tp)})
                    predictions.extend(pred.tolist());truth.extend(y[score].tolist())
                tn,fp,fn,tp=confusion_matrix(truth,predictions,labels=[0,1]).ravel()
                report.append({"arm":arm,"algorithm":algo,"features":len(cols),"fit_calls":len(folds),
                    "scored_cycles":len(truth),"balanced_accuracy":float(balanced_accuracy_score(truth,predictions)),
                    "mean_fold_balanced_accuracy":float(np.mean([r["balanced_accuracy"] for r in per_fold])),
                    "macro_f1":float(f1_score(truth,predictions,average="macro")),
                    "miss_rate":float(fn/(fn+tp)),"false_alarm_rate":float(fp/(fp+tn)),
                    "confusion":[int(tn),int(fp),int(fn),int(tp)],"folds":per_fold})
        assert len({(r["fit_calls"],r["features"],r["scored_cycles"]) for r in report})==1
        results[task]=report
    report={"schema":SCHEMA,"protocol":PROTOCOL,"protocol_sha256":_digest(PROTOCOL),
            "archive_sha256":_hash(Path(path).read_bytes()),"member_sha256":hashes,
            "provider":"torch_like","provider_version":getattr(tl,"__version__","unknown"),
            "sklearn_version":sklearn.__version__,"cycles_total":ROWS,"stable_cycles":int((profile[:,4]==0).sum()),
            "results":results,"independent_devices":False,"production_qualified":False,
            "llm_calls":0,"llm_tokens":0,"execution_authorized":False}
    dest=Path(output);dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    print("R417_MEASURED",json.dumps({k:[{a:b for a,b in r.items() if a!="folds"} for r in v] for k,v in results.items()}),flush=True)
    return report

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--archive",required=True);p.add_argument("--output",required=True)
    a=p.parse_args();run(a.archive,a.output)
