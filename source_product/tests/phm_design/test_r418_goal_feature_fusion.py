import numpy as np
import pytest
from phm_design.industrial_contracts import r418_goal_feature_fusion as f
from phm_design.industrial_contracts import r417_hydraulic_feature_study as prior

def test_width_legacy_baseline_and_no_metadata():
    t=np.linspace(0,60,600);cycle=np.vstack([100+np.sin(t),15+np.sin(t-.2),1000+np.cos(t)])
    rows=f.feature_rows(cycle)
    assert set(rows)=={"generic","generic_temporal","pump_leakage","valve_switching"}
    assert rows["generic"]==prior.recipes(cycle)["generic"]
    assert all(len(r)==12 and np.isfinite(r).all() for r in rows.values())
    assert rows["pump_leakage"][:6]==rows["valve_switching"][:6]==rows["generic_temporal"][:6]
    with pytest.raises(ValueError):f.feature_rows(np.vstack([cycle,np.ones(600)]))

def test_lag_signed_and_constant():
    a=np.sin(np.linspace(0,4,600));b=np.roll(a,3)
    b[:3]=a[0]
    corr,lag=f._cross_peak(a,b)
    assert corr>.99 and lag==pytest.approx(.3)
    assert f._cross_peak(np.zeros(30),np.zeros(30))==(0.,0.)
    assert all(np.isfinite(v).all() for v in f.feature_rows(np.zeros((3,600))).values())

def test_shift_groups_and_temporal_purge():
    # Four stable healthy, four stable fault and two shifted cycles per group.
    profile=np.array([[100,g,0 if i<4 or i==8 else 1,130,int(i>=8)]
                      for g in range(10) for i in range(10)])
    # One group has no stable anchor; all of it must be explicitly unassigned.
    profile=np.vstack([profile,[[100,99,0,130,1],[100,99,1,130,1]]])
    folds,unassigned=f.split_domains(profile,2,0)
    assert unassigned==[100,101]
    all_shift=[]
    for (stable_fit,stable_score),(fit,score) in zip(folds["stable"],folds["unstable"]):
        assert set(fit).issubset(stable_fit)
        assert all(profile[i,4]==0 for i in fit)
        assert all(profile[i,4]==1 for i in score)
        assert not set(profile[fit,1])&set(profile[score,1])
        assert not any(abs(int(i)-int(j))<=2 for i in fit for j in list(score)+list(stable_score))
        all_shift.extend(score.tolist())
    assert sorted(all_shift)==list(np.flatnonzero(profile[:100,4]==1))

def test_single_class_group_metrics_does_not_fake_balanced_accuracy():
    assert f._metrics([1,1],[1,0])["balanced_accuracy"] is None
    assert f._metrics([0,1],[0,1])["balanced_accuracy"]==1.
