"""R4.18 exploratory goal-aware feature fusion on the R4.17 measured rig.

Same observable channels, width, outer folds, model settings and fit count.
Keep the R4.17 baseline unchanged; a temporal-statistics comparator tests
whether gains come from ordinary signal dynamics rather than domain relations.
New unstable-flag evaluation uses only held-out condition groups and a purge
against BOTH stable and unstable test cycles. No selection on test metrics.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import balanced_accuracy_score,confusion_matrix,f1_score
from . import r417_hydraulic_feature_study as prior
from .pipeline_design import fit_preprocessor,apply_preprocessor

COMMON=tuple(f"{ch}_{s}" for ch in prior.CHANNELS for s in ("mean","std"))
TEMPORAL=tuple(f"{ch}_{s}" for ch in prior.CHANNELS for s in ("iqr_80","diff_rms"))
PUMP=("hydraulic_power_proxy_mean","power_difference_proxy_std","cycle_energy_ratio_proxy",
      "flow_pressure_slope","flow_pressure_residual_rms","input_power_fit_residual_rms")
VALVE=("pressure_flow_peak_corr","pressure_flow_peak_lag_s","pressure_flow_diff_peak_corr",
       "pressure_flow_diff_peak_lag_s","pressure_motor_diff_peak_corr","pressure_motor_diff_peak_lag_s")
TASKS={"pump_leakage":PUMP,"valve_switching":VALVE}
PROTOCOL={"schema":"phm.autogen.r418.goal-fusion-protocol.v1","data":prior.DATASET_DOI,
          "scope":"POSTHOC_EXPLORATION_ON_R417_RIG_NOT_CONFIRMATORY",
          "tasks":prior.PROTOCOL["tasks"],"sensors":list(prior.CHANNELS),
          "sample_rate_hz":10,"cycle_seconds":60,"alignment":prior.PROTOCOL["alignment"],
          "feature_width":12,"arms":{"generic":list(prior.GENERIC),
              "generic_temporal":list(COMMON+TEMPORAL),
              "goal_fusion":{task:list(COMMON+cols) for task,cols in TASKS.items()}},
          "mechanism_goal_basis":{"pump_leakage":"pressure-flow-power relationships; not measured internal leakage or calibrated efficiency",
              "valve_switching":"switching degradation is a lag-related target; cross-channel timing/derivative proxies, not measured valve-command delay"},
          "estimators":prior.PROTOCOL["estimators"],"folds":5,"purge_neighbor_cycles":2,
          "stable_comparison":"exact R417 stable-only group folds",
          "shift_comparison":"reuse R417 heldout group assignment; train stable only, purge around both stable and unstable score rows",
          "selection_policy":"all predeclared arms reported; no test-driven model/feature selection",
          "unstable_groups_without_stable_anchor":"report and exclude; no silent substitution",
          "independent_devices":False,"additional_llm_calls":0,"additional_llm_tokens":0}

def _cross_peak(a,b):
    candidates=[]
    for lag in range(-10,11):
        left,right=(a[:-lag],b[lag:]) if lag>0 else ((a[-lag:],b[:lag]) if lag<0 else (a,b))
        candidates.append((lag,prior._corr(left,right)))
    lag,score=min(candidates,key=lambda t:(-abs(t[1]),abs(t[0]),t[0]))
    return score,lag/10.

def feature_rows(cycle):
    x=np.asarray(cycle,dtype=float)
    original=prior.recipes(x)
    p,q,w=x
    common=[float(v) for a in x for v in (a.mean(),a.std())]
    temporal=[float(v) for a in x for v in (np.quantile(a,.9)-np.quantile(a,.1),
                                           np.sqrt(np.mean(np.diff(a)**2)))]
    mech=dict(zip(prior.MECHANISM,original["mechanism"]))
    # Signed, bounded lag descriptors. The waveform is the only input.
    v=list(_cross_peak(p,q))+list(_cross_peak(np.diff(p),np.diff(q)))+list(_cross_peak(np.diff(p),np.diff(w)))
    rows={"generic":original["generic"],"generic_temporal":common+temporal,
          "pump_leakage":common+[mech[k] for k in PUMP],
          "valve_switching":common+[float(z) for z in v]}
    if any(len(v)!=12 or not np.isfinite(v).all() for v in rows.values()):
        raise ValueError("feature width or finite-value contract violated")
    return rows

def _group(profile,i,target):
    return tuple(int(profile[i,k]) for k in range(4) if k!=target)

def split_domains(profile,target,healthy):
    stable=prior.make_folds(profile,target,healthy)
    unstable=np.flatnonzero(profile[:,4]==1)
    used=set()
    shifts=[]
    for fit,score in stable:
        held={_group(profile,int(i),target) for i in score}
        shifted=np.array([i for i in unstable if _group(profile,int(i),target) in held],dtype=int)
        if used&set(shifted):raise ValueError("unstable cycles assigned twice")
        used.update(shifted.tolist())
        purge={int(i)+d for i in shifted for d in range(-2,3)}
        shifted_fit=np.array([i for i in fit if int(i) not in purge],dtype=int)
        if not len(shifted_fit) or set((profile[shifted_fit,target]!=healthy).astype(int))!={0,1}:
            raise ValueError("shift fold training lacks both classes")
        if any(_group(profile,int(i),target) in held or profile[i,4]!=0 for i in shifted_fit):
            raise ValueError("shift fold leakage")
        shifts.append((shifted_fit,shifted))
    return {"stable":stable,"unstable":shifts},sorted(set(unstable.tolist())-used)

def _metrics(truth,pred):
    if not len(truth):return None
    tn,fp,fn,tp=map(int,confusion_matrix(truth,pred,labels=[0,1]).ravel())
    miss=fn/(fn+tp) if fn+tp else None
    far=fp/(tn+fp) if tn+fp else None
    return {"scored_cycles":len(truth),"balanced_accuracy":1-(miss+far)/2 if miss is not None and far is not None else None,
            "macro_f1":float(f1_score(truth,pred,labels=[0,1],average="macro",zero_division=0)),
            "miss_rate":miss,"false_alarm_rate":far,"confusion":[tn,fp,fn,tp]}

def run(path,output):
    import torch_like as tl
    import sklearn
    x,profile,hashes=prior.load_dataset(path)
    extracted=[feature_rows(cycle) for cycle in x]
    matrix={k:np.asarray([r[k] for r in extracted]) for k in extracted[0]}
    results={}
    all_predictions=[]
    for task,policy in PROTOCOL["tasks"].items():
        target,healthy=policy["target"],policy["healthy"];y=(profile[:,target]!=healthy).astype(int)
        domains,unassigned=split_domains(profile,target,healthy)
        task_report={"unassigned_unstable_indices":unassigned,"domains":{}}
        for domain,folds in domains.items():
            report=[]
            for arm,feature_key,cols in (("generic","generic",prior.GENERIC),
                                        ("generic_temporal","generic_temporal",COMMON+TEMPORAL),
                                        ("goal_fusion",task,COMMON+TASKS[task])):
                for algo,opts in PROTOCOL["estimators"].items():
                    predictions=[];truth=[];per_fold=[];groups={}
                    for i,(fit,score) in enumerate(folds):
                        if not len(score):
                            per_fold.append({"fold":i+1,"status":"NO_ELIGIBLE_SCORE_ROWS","fit_calls":0,"scored_cycles":0})
                            continue
                        scaler=fit_preprocessor("standard_scale",cols,matrix[feature_key][fit].tolist())
                        train=apply_preprocessor(scaler,matrix[feature_key][fit].tolist())
                        test=apply_preprocessor(scaler,matrix[feature_key][score].tolist())
                        if tl.get_estimator_info(algo)["kind"]!="classification":raise RuntimeError("wrong provider")
                        runtime=tl.as_runtime(tl.create_estimator(algo,**opts))
                        if not runtime.supports("fit") or not runtime.supports("predict"):raise RuntimeError("missing provider operations")
                        runtime.fit(train,y[fit].tolist())
                        pred=np.asarray(runtime.predict(test),dtype=int)
                        if pred.shape!=y[score].shape or not set(pred).issubset({0,1}):raise ValueError("invalid predictions")
                        per_fold.append({"fold":i+1,"fit_calls":1,"fit_count":len(fit),
                            "fit_ids_sha256":prior._digest(fit.tolist()),"score_ids_sha256":prior._digest(score.tolist()),
                            "preprocessor_sha256":scaler["state_sha256"],**_metrics(y[score],pred)})
                        predictions.extend(pred.tolist());truth.extend(y[score].tolist())
                        for idx,actual,estimate in zip(score,y[score],pred):
                            key="|".join(map(str,_group(profile,int(idx),target)))
                            group=groups.setdefault(key,([],[]));group[0].append(int(actual));group[1].append(int(estimate))
                            all_predictions.append({"task":task,"domain":domain,"arm":arm,"algorithm":algo,
                                "cycle_index":int(idx),"group":key,"truth":int(actual),"prediction":int(estimate)})
                    group_rows=[{"group":key,**_metrics(a,b)} for key,(a,b) in sorted(groups.items())]
                    valid=[g["balanced_accuracy"] for g in group_rows if g["balanced_accuracy"] is not None]
                    report.append({"arm":arm,"algorithm":algo,"features":len(cols),
                        "fit_calls":sum(r["fit_calls"] for r in per_fold),**(_metrics(truth,predictions) or {"scored_cycles":0}),
                        "group_macro_balanced_accuracy":float(np.mean(valid)) if valid else None,
                        "groups_with_both_classes":len(valid),"groups_total":len(group_rows),
                        "folds":per_fold,"groups":group_rows})
            if len({(r["features"],r["fit_calls"],r["scored_cycles"]) for r in report})!=1:
                raise ValueError("unmatched comparison budget")
            # Compare paired results, not just a selected winner. Keep every arm.
            for algo in PROTOCOL["estimators"]:
                pair=[r for r in report if r["algorithm"]==algo]
                hashes_per_arm=[[(f.get("fit_ids_sha256"),f.get("score_ids_sha256")) for f in r["folds"]] for r in pair]
                if len({prior._digest(h) for h in hashes_per_arm})!=1:raise ValueError("unpaired folds")
            task_report["domains"][domain]=report
        results[task]=task_report
    report={"schema":"phm.autogen.r418.goal-fusion-result.v1","protocol":PROTOCOL,
        "protocol_sha256":prior._digest(PROTOCOL),"archive_sha256":prior._hash(Path(path).read_bytes()),"member_sha256":hashes,
        "provider":"torch_like","provider_version":getattr(tl,"__version__","unknown"),"sklearn_version":sklearn.__version__,
        "cycles_total":len(profile),"stable_cycles":int((profile[:,4]==0).sum()),"unstable_cycles":int((profile[:,4]==1).sum()),
        "results":results,"predictions":all_predictions,
        "llm_calls":0,"llm_tokens":0,"independent_devices":False,"production_qualified":False,"execution_authorized":False}
    p=Path(output);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    print("R418_FUSION",json.dumps({t:{"unassigned":len(v["unassigned_unstable_indices"]),
        "domains":{d:[{k:x for k,x in r.items() if k not in ("folds","groups")} for r in rows] for d,rows in v["domains"].items()}} for t,v in results.items()}),flush=True)
    return report

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--archive",required=True);p.add_argument("--output",required=True)
    a=p.parse_args();run(a.archive,a.output)
