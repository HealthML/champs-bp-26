"""One shared patient split per target and cohort, scored at slide level."""

import hashlib

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold

from bp26.specialize.probe import fit_linear, standardise


def matched_sample(pool, restricted, target, seed):
    """Match slides per class per patient. Prefer keeping all of a patient's slides."""
    rng = np.random.default_rng(seed)

    def profiles(frame):
        return frame.groupby("patient")[target].agg(lambda labels: tuple(sorted(labels)))

    available = profiles(pool)
    required = profiles(restricted).value_counts()
    selected = []
    for profile, n in required.items():
        candidates = available.index[available.isin([profile])]
        if len(candidates) < n:
            return subsample_patients(pool, target, required, seed)
        selected.extend(rng.choice(candidates, size=n, replace=False))
    result = pool[pool.patient.isin(selected)]
    return None if result.index.equals(restricted.index) else result


def subsample_patients(pool, target, required, seed):
    """For patient-level labels, a scanner restriction can leave partial slide sets."""
    groups = pool.groupby("patient")[target]
    if groups.nunique().max() > 1:
        return None
    labels, sizes = groups.first(), groups.size()
    rng = np.random.default_rng(seed)
    chosen = []
    # Allocate the largest sets first, then draw the requested number of slides per patient.
    for profile, count in sorted(required.items(), key=lambda item: -len(item[0])):
        n = len(profile)
        candidates = sizes.index[(labels == profile[0]) & (sizes >= n)]
        if len(candidates) < count:
            return None
        patients = rng.choice(candidates, size=count, replace=False)
        sizes.loc[patients] = 0
        for patient in patients:
            chosen.extend(rng.choice(groups.groups[patient], size=n, replace=False))
    return pool.loc[pool.index.isin(chosen)]


def cohorts(frame, target, cfg, skipped):
    labelled = frame.dropna(subset=[target])
    yield "global", labelled
    for control in cfg.get("within", []):
        if control == target:
            continue
        pool = labelled.dropna(subset=[control])
        for value, group in pool.groupby(control):
            name = f"{control}={value}"
            yield f"within {name}", group
            if group[target].nunique() < 2:
                continue
            sample = matched_sample(pool, group, target, cfg["seed"])
            if sample is None or sample[control].nunique() < 2:
                skipped.append(
                    dict(
                        target=target,
                        scope=f"matched {name}",
                        reason="no exact mixed-group match drawn",
                    )
                )
            else:
                yield f"matched {name}", sample


def patient_folds(frame, target, folds, seed):
    """Every class must occur in every test fold for comparable balanced accuracy."""
    y = frame[target]
    if y.nunique() < 2 or frame.groupby(target).patient.nunique().min() < folds:
        return None
    splitter = StratifiedGroupKFold(folds, shuffle=True, random_state=seed)
    assignment = np.empty(len(frame), dtype=int)
    for k, (_, test) in enumerate(splitter.split(frame, y, groups=frame.patient)):
        if y.iloc[test].nunique() != y.nunique():
            return None
        assignment[test] = k
    return assignment


def counts(frame):
    return dict(slides=len(frame), cases=frame.case_id.nunique(), patients=frame.patient.nunique())


def score(x, y, assignment, cfg):
    """Fixed L2 chosen before CV. Fit scaling, class weights and majority on train only."""
    guesses = np.empty_like(y)
    rows = []
    for k in range(cfg["folds"]):
        test = assignment == k
        train = ~test
        x_train, x_test = standardise(x[train], x[test])
        w, b = fit_linear(
            x_train,
            y[train],
            None,
            cfg["l2"],
            multiclass=True,
            iters=cfg["iterations"],
            balanced=True,
        )
        logits = x_test @ w + b
        if not np.isfinite(logits).all():
            raise ValueError("Nonfinite probe outputs")
        guesses[test] = logits.argmax(axis=1)
        majority = np.bincount(y[train]).argmax()
        rows.append(
            dict(
                fold=k,
                train_slides=int(train.sum()),
                test_slides=int(test.sum()),
                balanced_accuracy=balanced_accuracy_score(y[test], guesses[test]),
                majority_ba=balanced_accuracy_score(y[test], np.full_like(y[test], majority)),
                majority_accuracy=float((y[test] == majority).mean()),
            )
        )
    values = pd.DataFrame(rows)
    summary = dict(
        balanced_accuracy=values.balanced_accuracy.mean(),
        fold_sd=values.balanced_accuracy.std(),
        pooled_ba=balanced_accuracy_score(y, guesses),
        majority_ba=values.majority_ba.mean(),
        majority_accuracy=values.majority_accuracy.mean(),
    )
    return summary, rows


def evaluate(cfg, frame, vectors, *, check_only=False):
    summaries, folds, classes, skipped = [], [], [], []
    for target in cfg["targets"]:
        for scope, cohort in cohorts(frame, target, cfg, skipped):
            key = dict(target=target, column=cfg["columns"][target], scope=scope)
            assignment = patient_folds(cohort, target, cfg["folds"], cfg["seed"])
            for label, group in cohort.groupby(target):
                classes.append(
                    key | dict(label=label, evaluable=assignment is not None) | counts(group)
                )
            if assignment is None:
                skipped.append(
                    key
                    | counts(cohort)
                    | dict(reason="need >=2 classes with support in every fold")
                )
                continue
            if check_only:
                continue
            y, labels = pd.factorize(cohort[target], sort=True)
            split = cohort[["slide_id", "case_id", "patient", target]].assign(fold=assignment)
            digest = hashlib.sha256(
                split.to_csv(index=False, lineterminator="\n").encode()
            ).hexdigest()
            for (encoder, pool, provenance), x in vectors.items():
                model = key | dict(
                    encoder=encoder, pooling=pool, provenance=provenance, split_sha256=digest
                )
                result, rows = score(x[cohort.index], y, assignment, cfg)
                summaries.append(
                    model
                    | counts(cohort)
                    | dict(classes=len(labels), chance=1 / len(labels), folds=cfg["folds"])
                    | result
                )
                folds.extend(model | row for row in rows)
    return pd.DataFrame(summaries), pd.DataFrame(folds), pd.DataFrame(classes), skipped
