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

def _relation(relation,features):
    if relation is None:return None
    if not isinstance(relation,dict) or set(relation)!={"kind","response","driver","response_unit","driver_unit","confirmed"} or relation["confirmed"] is not True:
        raise ValueError("AUTOGEN_MECHANISM_CONFIRMATION_REQUIRED")
    kind=relation["kind"];y=relation["response"];x=relation["driver"]
    if kind not in ("tracking_difference","affine_response") or x==y or x not in features or y not in features:
        raise ValueError("AUTOGEN_MECHANISM_OBSERVABLE_RELATION_REQUIRED")
    units=[relation["response_unit"],relation["driver_unit"]]
    if any(not isinstance(u,str) or not u.strip() or u!=u.strip() or len(u)>40 or u.casefold() in ("未知","unknown","unverified","未确认") for u in units):
        raise ValueError("AUTOGEN_MECHANISM_UNITS_REQUIRED")
    if kind=="tracking_difference" and units[0]!=units[1]:
        raise ValueError("AUTOGEN_TRACKING_UNIT_MISMATCH")
    return dict(relation)

def _fit_residual(a,features,relation):
    """One confirmed response replaced by residual; same input and dimension.
    Affine fit is empirical TRAIN-only, not a certified physical equation.
    """
    yi=features.index(relation["response"]);xi=features.index(relation["driver"])
    x=a[:,xi];y=a[:,yi]
    kind=relation["kind"];params={"kind":kind,"response_index":yi,"driver_index":xi}
    if kind=="tracking_difference":
        params.update(slope=1.,intercept=0.,driver_min=None,driver_max=None,r2=None)
    else:
        x0=x-x.mean();y0=y-y.mean()
        xx=float(x0@x0);yy=float(y0@y0)
        if xx<=1e-16 or yy<=1e-16: return None,"AFFINE_SOURCE_EXCITATION_INSUFFICIENT"
        slope=float((x0@y0)/xx);intercept=float(y.mean()-slope*x.mean())
        e=y-(slope*x+intercept);r2=float(1-(e@e)/yy)
        if not np.isfinite([slope,intercept,r2]).all() or r2<.5:
            return None,"AFFINE_SOURCE_R2_LT_0_5"
        params.update(slope=slope,intercept=intercept,driver_min=float(x.min()),driver_max=float(x.max()),r2=r2)
    z,valid=_residual_view(a,params)
    if not valid.all() or not np.isfinite(z).all():return None,"RESIDUAL_SOURCE_INVALID"
    return (StandardScaler().fit(z),params),None

def _residual_view(a,p):
    z=a.copy();x=a[:,p["driver_index"]]
    z[:,p["response_index"]]=a[:,p["response_index"]]-(p["slope"]*x+p["intercept"])
    valid=np.ones(len(a),dtype=bool)
    if p["kind"]=="affine_response":
        valid=(x>=p["driver_min"])&(x<=p["driver_max"])
    return z,valid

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
                if family=="mechanism_residual":
                    transformed,valid=_residual_view(X[ix],model)
                    ix=ix[valid]
                    if not len(ix):continue
                    z=sc.transform(transformed[valid]);v=np.max(np.abs(z),axis=1)
                else:
                    z=sc.transform(X[ix])
                    if family=="max_zscore":v=np.max(np.abs(z),axis=1)
                    elif family=="pca_residual":v=np.mean((z-model.inverse_transform(model.transform(z)))**2,axis=1)
                    else:v=-model.score_samples(z)
                if not np.isfinite(v).all():raise ValueError("AUTOGEN_NONFINITE_SCORE")
                for i,s in zip(ix,v):scores[int(i)]=float(s)
            result[family]={"scores":scores,"score_seconds":time.perf_counter()-start}
        return {"ids":ids,"context":ctx.tolist(),"role":role,"candidates":result}

def fit_normal_design(train,*,normal_confirmed,relation=None):
    """Fit candidates only on trusted-normal TRAIN; no model quality assertion."""
    if normal_confirmed is not True:
        raise ValueError("AUTOGEN_OPERATOR_NORMAL_CONFIRMATION_REQUIRED")
    features,ids,ctx,X=_parse(train,"TRAIN")
    keys=sorted(set(ctx)-{""})
    if len(keys)>MAX_CONTEXTS:
        raise ValueError("AUTOGEN_TOO_MANY_CONTEXTS_MAX_8")
    relation=_relation(relation,features)
    candidates=_families(len(features))
    if relation:candidates.append("mechanism_residual")
    models={f:{} for f in candidates}; info=[]
    counts={k:int((ctx==k).sum()) for k in keys}
    for family in candidates:
        fitted=[];skipped=[];elapsed=0.
        for key,n in counts.items():
            if n<MIN_TRAIN:
                skipped.append({"context":key,"n_train":n,"reason":"TRAIN_LT_20"});continue
            start=time.perf_counter();a=X[ctx==key]
            if family=="mechanism_residual":
                pair,why=_fit_residual(a,features,relation)
                if pair is None:
                    skipped.append({"context":key,"n_train":n,"reason":why});continue
                sc,model=pair;params=dict(model)
            else:
                sc=StandardScaler().fit(a);z=sc.transform(a)
            if family=="mechanism_residual":pass
            elif family=="pca_residual":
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
        "fit_calls":sum(len(v) for v in models.values()),"candidate_limit":4 if relation else 3,"context_limit":MAX_CONTEXTS,
        "calibration_validation_final_read_during_fit":False,"fault_performance_ranked":False,
        "mechanism_compiled":bool(relation and models.get("mechanism_residual")),
        "relation":relation,"relation_sha256":_digest(relation) if relation else None,
        "production_qualified":False}
    return NormalDesign(features,ids,models,receipt)


# P2-A: declarative fitted state. No pickle, arbitrary class loading or refit.
FROZEN_SCHEMA="AUTOGEN-FROZEN-ANOMALY/1"

def freeze_candidate(design,family):
    """Extract only fitted numerical state of one candidate, no raw input rows."""
    if family not in design.models or not design.models[family]:
        raise ValueError("AUTOGEN_NO_FITTED_CANDIDATE")
    contexts={}
    for key,(sc,model) in design.models[family].items():
        state={"mean":sc.mean_.tolist(),"scale":sc.scale_.tolist()}
        if family=="pca_residual":
            state["pca"]={"mean":model.mean_.tolist(),"components":model.components_.tolist(),"explained_variance":model.explained_variance_.tolist()}
        elif family=="mechanism_residual":
            state["relation"]=dict(model)
        elif family=="isolation_forest":
            # sklearn 1.6.1 is pinned for this bridge. Store its fitted path
            # lengths and leaf corrections, not a pickled estimator.
            import sklearn
            from sklearn.ensemble._iforest import _average_path_length
            if sklearn.__version__!="1.6.1":
                raise ValueError("AUTOGEN_FROZEN_IF_VERSION_REQUIRED")
            trees=[]
            for t,features,depth,average in zip(model.estimators_,model.estimators_features_,
                    model._decision_path_lengths,model._average_path_length_per_tree):
                tr=t.tree_
                trees.append({"features":features.tolist(),"left":tr.children_left.tolist(),
                    "right":tr.children_right.tolist(),"feature":tr.feature.tolist(),
                    "threshold":tr.threshold.tolist(),"path":(depth+average-1).tolist()})
            state["forest"]={"trees":trees,"denominator":float(len(trees)*_average_path_length([model.max_samples_])[0])}
        contexts[key]=state
    return {"schema":FROZEN_SCHEMA,"family":family,"features":list(design.features),
        "train_last_id":max(design.ids),"train_sha256":design.receipt["train_sha256"],
        "contexts":contexts}

def _array(value,shape,dtype=float):
    a=np.asarray(value,dtype=dtype)
    if a.shape!=shape or not np.isfinite(a).all():
        raise ValueError("AUTOGEN_INVALID_FROZEN_ARRAY")
    return a

class _FrozenForest:
    """Numerical traversal of fitted isolation trees. Same pinned score rule."""
    def __init__(self,state,d):
        if not isinstance(state,dict) or set(state)!={"trees","denominator"}:
            raise ValueError("AUTOGEN_INVALID_FROZEN_FOREST")
        self.denominator=float(state["denominator"]);self.trees=[]
        if not math.isfinite(self.denominator) or self.denominator<=0 or len(state["trees"])!=100:
            raise ValueError("AUTOGEN_INVALID_FROZEN_FOREST")
        for t in state["trees"]:
            if set(t)!={"features","left","right","feature","threshold","path"}:
                raise ValueError("AUTOGEN_INVALID_TREE")
            f=_array(t["features"],(len(t["features"]),),int);n=len(t["left"])
            if not 1<=n<=511 or not 1<=len(f)<=d or len(set(f.tolist()))!=len(f) or (f<0).any() or (f>=d).any():
                raise ValueError("AUTOGEN_INVALID_TREE_SHAPE")
            l=_array(t["left"],(n,),int);r=_array(t["right"],(n,),int)
            ix=_array(t["feature"],(n,),int);th=_array(t["threshold"],(n,));depth=_array(t["path"],(n,))
            leaf=l==-1;nodes=np.arange(n)
            if not np.array_equal(leaf,r==-1) or ((~leaf)&((l<=nodes)|(r<=nodes)|(l>=n)|(r>=n)|(ix<0)|(ix>=len(f)))).any() or (depth<0).any():
                raise ValueError("AUTOGEN_INVALID_TREE_TOPOLOGY")
            self.trees.append((f,l,r,ix,th,depth))
    def score_samples(self,z):
        z=np.asarray(z,dtype=np.float32)
        depth=np.zeros(len(z),dtype=float)
        for f,l,r,ix,th,p in self.trees:
            node=np.zeros(len(z),dtype=int)
            for _ in range(64):
                active=np.flatnonzero(l[node]!=-1)
                if not len(active):break
                k=node[active];v=z[active,f[ix[k]]]
                node[active]=np.where(v<=th[k],l[k],r[k])
            else:raise ValueError("AUTOGEN_TREE_DEPTH_LIMIT")
            depth+=p[node]
        return -(2**(-depth/self.denominator))

def score_frozen_candidate(state,data):
    """Score a server-generated numerical state; never fit on FINAL or replay.
    The AAS caller owns the final-selection lock and replay identity checks.
    """
    required={"schema","family","features","train_last_id","train_sha256","contexts"}
    if not isinstance(state,dict) or set(state)!=required or state["schema"]!=FROZEN_SCHEMA:
        raise ValueError("AUTOGEN_FROZEN_SCHEMA_REJECTED")
    family=state["family"];features=state["features"]
    role=data.get("role") if isinstance(data,dict) else None
    if role not in ("CALIBRATION","VALIDATION","FINAL","REPLAY"):
        raise ValueError("AUTOGEN_FROZEN_SCORE_ROLE_REJECTED")
    if family not in ("max_zscore","pca_residual","isolation_forest","mechanism_residual") or not isinstance(features,list) or not 1<=len(features)<=MAX_FEATURES:
        raise ValueError("AUTOGEN_FROZEN_FAMILY_REJECTED")
    _,ids,_,_=_parse(data,role,features)
    if type(state["train_last_id"]) is not int or state["train_last_id"]<1 or (role!="REPLAY" and min(ids)<=state["train_last_id"]):
        raise ValueError("AUTOGEN_FROZEN_TRAIN_OVERLAP")
    if not isinstance(state["contexts"],dict) or not 1<=len(state["contexts"])<=MAX_CONTEXTS:
        raise ValueError("AUTOGEN_FROZEN_CONTEXT_REJECTED")
    d=len(features);models={}
    for k,s in state["contexts"].items():
        expected={"mean","scale"}|({"pca"} if family=="pca_residual" else {"forest"} if family=="isolation_forest" else {"relation"} if family=="mechanism_residual" else set())
        if not isinstance(k,str) or not k or len(k)>2050 or not isinstance(s,dict) or set(s)!=expected:
            raise ValueError("AUTOGEN_INVALID_FROZEN_CONTEXT")
        sc=StandardScaler();sc.mean_=_array(s["mean"],(d,));sc.scale_=_array(s["scale"],(d,));sc.n_features_in_=d
        if (sc.scale_<=0).any():raise ValueError("AUTOGEN_INVALID_FROZEN_SCALE")
        if family=="pca_residual":
            p=s["pca"];c=p["components"];n=len(c)
            if set(p)!={"mean","components","explained_variance"} or not 1<=n<d:raise ValueError("AUTOGEN_INVALID_PCA")
            model=PCA(n_components=n,svd_solver="full");model.mean_=_array(p["mean"],(d,))
            model.components_=_array(c,(n,d));model.n_features_in_=d;model.n_components_=n
            model.explained_variance_=_array(p["explained_variance"],(n,))
            if (model.explained_variance_<0).any():raise ValueError("AUTOGEN_INVALID_PCA_VARIANCE")
        elif family=="isolation_forest":
            model=_FrozenForest(s["forest"],d)
        elif family=="mechanism_residual":
            model=s["relation"]
            if set(model)!={"kind","response_index","driver_index","slope","intercept","driver_min","driver_max","r2"}:
                raise ValueError("AUTOGEN_INVALID_FROZEN_RELATION")
            ix=[model["response_index"],model["driver_index"]]
            if any(type(i) is not int or not 0<=i<d for i in ix) or ix[0]==ix[1] or model["kind"] not in ("tracking_difference","affine_response") or not np.isfinite([model["slope"],model["intercept"]]).all():
                raise ValueError("AUTOGEN_INVALID_FROZEN_RELATION")
            if model["kind"]=="affine_response" and (not np.isfinite([model["driver_min"],model["driver_max"],model["r2"]]).all() or model["driver_min"]>=model["driver_max"] or model["r2"]<.5):
                raise ValueError("AUTOGEN_INVALID_FROZEN_AFFINE")
        else:model=None
        models[k]=(sc,model)
    result=NormalDesign(features,[],{family:models},{}).score({**data,"role":"VALIDATION"})
    result["role"]=role
    return result
