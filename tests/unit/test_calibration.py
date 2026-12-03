import pytest
from eval.calibration.splits import assert_subject_disjoint, LeakageError, leave_one_subject_out

def test_subject_leakage_detected():
    with pytest.raises(LeakageError):
        assert_subject_disjoint([{"subject_id": "a"}], [{"subject_id": "a"}])

def test_loso_disjoint():
    rows = [{"subject_id": "a"}, {"subject_id": "b"}, {"subject_id": "c"}]
    folds = list(leave_one_subject_out(rows))
    assert len(folds) == 3
