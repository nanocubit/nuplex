from __future__ import annotations
from collections import defaultdict
from typing import Iterable, Mapping, Any

class LeakageError(ValueError):
    pass

def assert_subject_disjoint(train: Iterable[Mapping[str, Any]],
                            test: Iterable[Mapping[str, Any]]) -> None:
    train_subjects = {str(x["subject_id"]) for x in train}
    test_subjects = {str(x["subject_id"]) for x in test}
    overlap = train_subjects & test_subjects
    if overlap:
        raise LeakageError(f"subject leakage: {sorted(overlap)}")

def leave_one_subject_out(records: list[dict]):
    subjects = sorted({str(r["subject_id"]) for r in records})
    if len(subjects) < 2:
        raise ValueError("at least two distinct subjects are required")
    for held_out in subjects:
        train = [r for r in records if str(r["subject_id"]) != held_out]
        test = [r for r in records if str(r["subject_id"]) == held_out]
        assert_subject_disjoint(train, test)
        yield held_out, train, test

def bootstrap_subjects(records: list[dict], rng, n_bootstrap: int):
    if n_bootstrap <= 0:
        raise ValueError("n_bootstrap must be positive")
    by_subject = defaultdict(list)
    for record in records:
        by_subject[str(record["subject_id"])].append(record)
    subjects = sorted(by_subject)
    if not subjects:
        raise ValueError("no records")
    for _ in range(n_bootstrap):
        sampled = rng.choice(subjects, size=len(subjects), replace=True)
        # Keep cluster identity explicit; repeated draws are distinct bootstrap clusters.
        yield [[dict(row, _bootstrap_cluster=i) for row in by_subject[s]]
               for i, s in enumerate(sampled)]
