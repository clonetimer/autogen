import numpy as np
import pytest
from phm_design.industrial_contracts.r417_hydraulic_feature_study import recipes,make_folds,GENERIC,MECHANISM

def test_equal_feature_count_and_no_truth_or_extra_columns():
    t=np.linspace(0,10,600)
    cycle=np.vstack([100+10*np.sin(t),15+3*np.sin(t+.2),1000+100*np.sin(t)])
    f=recipes(cycle)
    assert len(f["generic"])==len(f["mechanism"])==len(GENERIC)==len(MECHANISM)==12
    assert np.isfinite(f["generic"]+f["mechanism"]).all()
    with pytest.raises(ValueError):recipes(np.vstack([cycle,np.zeros(600)]))
    cycle[0,0]=np.nan
    with pytest.raises(ValueError):recipes(cycle)

def test_constant_inputs_are_finite():
    assert np.isfinite(recipes(np.zeros((3,600)))["mechanism"]).all()

def test_condition_holdout_and_purge():
    # 10 disjoint other-condition combinations; each group has both labels.
    profile=np.array([[100,g,0 if j<5 else 1,130,0] for g in range(10) for j in range(10)])
    folds=make_folds(profile,2,0)
    scored=[]
    for fit,test in folds:
        assert not set(profile[fit,1])&set(profile[test,1])
        assert not any(abs(int(i)-int(j))<=2 for i in fit for j in test)
        scored.extend(test.tolist())
    assert sorted(scored)==list(range(len(profile)))
