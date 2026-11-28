"""AAS P1 normal-only design provider, independent of R95 fault-label ranking.

Bounded real sklearn models, identical observations, exact-context TRAIN fit.
No CAL/VAL/FINAL ingestion at fit; no fault-performance ranking on normal-only
data; no physics compiled from prose; no production qualification.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

SCHEMA="AUTOGEN-NORMAL-ANOMALY/1"
MIN_TRAIN=20
MAX_CONTEXTS=8
MAX_ROWS=50000
MAX_FEATURES=64
SEED=17

def _digest(v):
    return hashlib.sha256(json.dumps(v,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False).encode("utf-8")).hexdigest()

def _parse(data,role,features=None):
    if not isinstance(data,dict) or set(data)!={"schema","role","features","rows"} or data["schema"]!=SCHEMA or data["role"]!=role:
        raise ValueError("AUTOGEN_ROLE_OR_SCHEMA_REJECTED")
    f=data["features"]
    if not isinstance(f,list) or not 1<=len(f)<=MAX_FEATURES or any(not isinstance(n,str) or not n or len(n)>128 for n in f) or len(set(f))!=len(f) or (features is not None and f!=features):
        raise ValueError("AUTOGEN_FEATURE_SCHEMA_REJECTED")
    if any(n.casefold() in {"label","fault_label","ground_truth","role","split","timestamp","time_s","future_label","true_rul"} for n in f):
        raise ValueError("AUTOGEN_TARGET_FEATURE_REJECTED")
    rows=data["rows"]
    if not isinstance(rows,list) or not 1<=len(rows)<=MAX_ROWS:
        raise ValueError("AUTOGEN_ROW_BUDGET_REJECTED")
    ids=[];contexts=[];values=[]
    for r in rows:
        if not isinstance(r,dict) or set(r)!={"id","context","values"} or type(r["id"]) is not int or r["id"]<=0:
            raise ValueError("AUTOGEN_OBSERVATION_ONLY_REQUIRED")
        ctx=r["context"]
        if not isinstance(ctx,str) or len(ctx)>2050:
            raise ValueError("AUTOGEN_CONTEXT_REJECTED")
        v=r["values"]
        if not isinstance(v,list) or len(v)!=len(f) or any(type(x) not in (int,float) or not math.isfinite(x) or abs(x)>1e12 for x in v):
            raise ValueError("AUTOGEN_NONFINITE_OR_OUT_OF_RANGE")
        ids.append(r["id"]);contexts.append(ctx);values.append(v)
    if len(set(ids))!=len(ids) or ids!=sorted(ids):
        raise ValueError("AUTOGEN_DUPLICATE_OR_UNORDERED_IDS")
    return list(f),ids,np.asarray(contexts,dtype=object),np.asarray(values,dtype=float)

def _families(d):
    f=["max_zscore"]
    if d>=2:f.append("pca_residual")
    return f+["isolation_forest"]

class NormalDesign:
    """Model handles remain in this process; caller can score CAL or DEV only."""
    def __init__(self,features,ids,models,receipt):
        self.features=features;self.ids=set(ids);self.models=models;self.receipt=receipt

    def score(self,data):
        role=data.get("role") if isinstance(data,dict) else None
        if role not in ("CALIBRATION","VALIDATION"):
            raise ValueError("AUTOGEN_SCORE_ROLE_REJECTED")
        _,ids,ctx,X=_parse(data,role,self.features)
        if self.ids.intersection(ids):
            raise ValueError("AUTOGEN_TRAIN_SCORE_OVERLAP")
        result={}
        for family,by_context in self.models.items():
            start=time.perf_counter()
            scores=[None]*len(ids)
            for key,(sc,model) in by_context.items():
                ix=np.flatnonzero(ctx==key)
                if not len(ix):continue
                z=sc.transform(X[ix])
                if family=="max_zscore":v=np.max(np.abs(z),axis=1)
                elif family=="pca_residual":v=np.mean((z-model.inverse_transform(model.transform(z)))**2,axis=1)
                else:v=-model.score_samples(z)
                if not np.isfinite(v).all():raise ValueError("AUTOGEN_NONFINITE_SCORE")
                for i,s in zip(ix,v):scores[int(i)]=float(s)
            result[family]={"scores":scores,"score_seconds":time.perf_counter()-start}
        return {"ids":ids,"context":ctx.tolist(),"role":role,"candidates":result}

def fit_normal_design(train,*,normal_confirmed):
    """Fit candidates only on trusted-normal TRAIN; no model quality assertion."""
    if normal_confirmed is not True:
        raise ValueError("AUTOGEN_OPERATOR_NORMAL_CONFIRMATION_REQUIRED")
    features,ids,ctx,X=_parse(train,"TRAIN")
    keys=sorted(set(ctx)-{""})
    if len(keys)>MAX_CONTEXTS:
        raise ValueError("AUTOGEN_TOO_MANY_CONTEXTS_MAX_8")
    candidates=_families(len(features))
    models={f:{} for f in candidates}; info=[]
    counts={k:int((ctx==k).sum()) for k in keys}
    for family in candidates:
        fitted=[];skipped=[];elapsed=0.
        for key,n in counts.items():
            if n<MIN_TRAIN:
                skipped.append({"context":key,"n_train":n,"reason":"TRAIN_LT_20"});continue
            start=time.perf_counter();a=X[ctx==key]
            sc=StandardScaler().fit(a);z=sc.transform(a)
            if family=="pca_residual":
                # Leave at least one residual dimension; omit a degenerate
                # source representation rather than invent residual evidence.
                if np.linalg.matrix_rank(z)<2:
                    skipped.append({"context":key,"n_train":n,"reason":"PCA_RANK_LT_2"});continue
                nc=min(len(features)-1,n-1,max(1,len(features)//2))
                model=PCA(n_components=nc,svd_solver="full").fit(z)
                params={"n_components":nc}
            elif family=="isolation_forest":
                model=IsolationForest(n_estimators=100,max_samples=min(n,256),random_state=SEED,n_jobs=1).fit(z)
                params={"n_estimators":100,"max_samples":min(n,256),"seed":SEED}
            else:
                model=None;params={"zero_variance_scale":"sklearn_unit_scale"}
            models[family][key]=(sc,model)
            elapsed+=time.perf_counter()-start
            fitted.append({"context":key,"n_train":n,"parameters":params})
        info.append({"candidate":family,"fit_seconds":elapsed,"fitted_contexts":fitted,"skipped_contexts":skipped})
    receipt={"schema":SCHEMA,"status":"NORMAL_PORTFOLIO_FITTED" if any(models.values()) else "INSUFFICIENT_TRAIN_CONTEXT",
        "train_sha256":_digest(train),"train_rows":len(ids),"features":features,"source_context_counts":counts,
        "missing_context_rows":int((ctx=="").sum()),"candidates":info,
        "fit_calls":sum(len(v) for v in models.values()),"candidate_limit":3,"context_limit":MAX_CONTEXTS,
        "calibration_validation_final_read_during_fit":False,"fault_performance_ranked":False,
        "mechanism_compiled":False,"production_qualified":False}
    return NormalDesign(features,ids,models,receipt)
