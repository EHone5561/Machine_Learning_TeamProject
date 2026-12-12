
"""Episode-level splits. Identical joint logs stay together."""

import numpy as np
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit


def groups_and_strata(audit):
    unique = audit.drop_duplicates("digest")
    strata = unique["domain"] + ":" + unique["y"].astype(str)
    return unique, strata


def positions_for(audit, unique, group_test):
    test = audit["digest"].isin(unique.iloc[group_test]["digest"]).to_numpy()
    return np.flatnonzero(~test), np.flatnonzero(test)


def holdout_split(audit, fraction=.25, seed=42):
    unique, strata = groups_and_strata(audit)
    folds = StratifiedShuffleSplit(n_splits=1, test_size=fraction, random_state=seed)
    _, test = next(folds.split(unique, strata))
    return positions_for(audit, unique, test)


def stratified_splits(audit, seed, folds=5):
    unique, strata = groups_and_strata(audit)
    count = min(folds, int(strata.value_counts().min()))
    if count < 2:
        raise ValueError("교차검증에는 각 환경·정답 조합에 로그 그룹이 2개 이상 필요합니다.")
    split = StratifiedKFold(count, shuffle=True, random_state=seed)
    return [positions_for(audit, unique, test) for _, test in split.split(unique, strata)]


def acquisition_splits(audit, folds=4):
    unique, _ = groups_and_strata(audit)
    by_domain = [np.array_split(np.flatnonzero(unique["domain"].to_numpy() == domain)[
                         np.argsort(unique.loc[unique["domain"].eq(domain), "file"].to_numpy())], folds)
                 for domain in ("real", "sim")]
    return [positions_for(audit, unique, np.concatenate([group[i] for group in by_domain]))
            for i in range(folds)]