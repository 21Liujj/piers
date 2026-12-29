"""Check the finite support-crossing criterion and audit frozen R37/R38 ledgers."""
from itertools import product

import numpy as np

from round38_guard import MIN_SUPPORT, PUBLIC, guard, oof
from round11_active import digest, read, require


def check_bound(size=5):
    masks = range(1 << size)
    cases = 0
    for original, proposed, threshold in product(masks, masks, range(1, size + 1)):
        required = min((hidden.bit_count() for hidden in masks
                        if (original & ~hidden).bit_count() < threshold <= (proposed & ~hidden).bit_count()),
                       default=size + 1)
        for budget in range(size + 1):
            safe = (proposed.bit_count() < threshold or (proposed & ~original) == 0
                    or original.bit_count() >= threshold + budget)
            require(safe == (required > budget), "Incorrect support bound")
            cases += 1
    print("PASS finite support cases", cases)


def check_guard():
    threshold = MIN_SUPPORT
    raw = np.zeros((400, 2048), dtype=np.uint8)
    raw[0, :threshold] = 1
    raw[1, :threshold - 1] = 2
    proposed = raw.copy()
    proposed[0, threshold] = 1
    proposed[1, threshold] = 2
    after = guard(raw, proposed)
    require(after[1, threshold] == 0 and after[0, threshold] == 1, "Guard threshold changed")
    valid = np.ones_like(raw, bool)
    valid[0, 0] = False
    require((raw[valid] == 1).sum() < threshold <= (after[valid] == 1).sum(), "Expected void counterexample")
    print("PASS actual guard: canonical threshold respected, one hidden pixel permits native crossing")


def audit():
    roots = (oof.PUBLIC, PUBLIC)
    ledgers = []
    for root in roots:
        path = root / "paired.npz"
        require(digest(path) == read(root / "metrics.json")["counts"], "Changed ledger")
        with np.load(path, allow_pickle=False) as source:
            ledgers.append(dict(source))
    first, second = ledgers
    for key in ("ids", "head", "area", "arms"):
        require(np.array_equal(first[key], second[key]), "Unpaired " + key)
    require(first["arms"][:2].tolist() == ["raw", "joint"] and
            np.array_equal(first["hist"][:, 0], second["hist"][:, 0]), "Different reference")
    protocol = read(oof.prior.REFERENCE / "protocol.json")
    require([row["key"] for row in protocol["rows"]] == first["ids"].tolist(), "Cohort order")
    parts = np.asarray([row["part"] for row in protocol["rows"]])
    for part in ("dense", "syn", "replica"):
        subset = parts == part
        areas = first["area"][subset, :11]
        low = areas < MIN_SUPPORT
        baseline = first["hist"][subset, 0]
        truth = baseline.sum(2)[:, :11]
        positive = truth > 0
        def outcomes(matrix):
            require(np.array_equal(matrix.sum(2)[:, :11], truth), "Label support changed")
            hits = matrix.diagonal(axis1=1, axis2=2)[:, :11]
            predicted = matrix.sum(1)[:, :11]
            alarms = (~positive) & (predicted >= MIN_SUPPORT)
            return hits, predicted, alarms
        base_hits, base_area, base_alarm = outcomes(baseline)
        print(part, "positive / negative / low-positive", int(positive.sum()), int((~positive).sum()),
              int((positive & low).sum()))
        for label, data in zip(("R37", "R38"), ledgers):
            hits, predicted, alarm = outcomes(data["hist"][subset, 1])
            if label == "R38":
                require(np.all(predicted[low] <= base_area[low]) and np.all(hits[low] <= base_hits[low]),
                        "Low-support recipient gained pixels")
            gained = 100 * (hits - base_hits) / truth.clip(1)
            print(label, "new / withdrawn / total", int((alarm & ~base_alarm).sum()),
                  int((base_alarm & ~alarm).sum()), int(alarm.sum()), "unseen recovered", int(((areas == 0) & (hits > 0)).sum()),
                  "recall contribution pp low / supported", *(round(float(gained[mask].sum() / positive.sum()), 6)
                  for mask in (low, ~low)))


if __name__ == "__main__":
    check_bound()
    check_guard()
    audit()