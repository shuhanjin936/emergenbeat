"""
A more careful evaluation of the EmergenBeat matcher than evaluate.py.

What evaluate.py reports (one seed, 30 patients, 150 genuine scans, 30 strangers):
    92.7% identified (139/150), 7.3% "no match" (11/150), 0 wrong-person matches, 0/30 strangers accepted.

What this script adds, and why each matters:
  1. Confidence intervals (exact Clopper-Pearson). 0/30 false accepts does NOT mean a 0% rate;
     the 95% upper bound is about 9.5%. More trials shrink that bound.
  2. Verification metrics (1:1), separately from identification (1:N): every genuine scan is also an
     impostor attempt against the other 29 patients, giving thousands of impostor comparisons.
  3. A threshold sweep: FAR vs FRR for every margin, the Equal Error Rate (EER), and ROC AUC.
  4. No tuning on the test set: the margin is chosen on CALIBRATION seeds and reported on separate TEST seeds.
  5. Several seeds (independent simulated populations) to show run-to-run variation.
  6. Held-out reference scores (holdout_fraction) vs the original in-sample ones.

    python evaluate_v2.py                       # ~1-2 minutes
    python evaluate_v2.py --seeds 3 --far-target 0.001
"""

from __future__ import annotations

import argparse

import numpy as np
from scipy.stats import beta
from sklearn.metrics import roc_auc_score

from emergenbeat import HeartbeatDatabase, random_heart_signature, record_ecg


def clopper_pearson(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Exact binomial confidence interval for k successes out of n."""
    a = (1 - level) / 2
    lo = 0.0 if k == 0 else beta.ppf(a, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a, k + 1, n - k)
    return float(lo), float(hi)


def run_population(seed: int, n_patients: int, scans_per: int, n_strangers: int, holdout: float) -> dict:
    """Simulate one population; return relative scores (score - patient's reference score) for every comparison."""
    rng = np.random.default_rng(seed)
    db = HeartbeatDatabase(holdout_fraction=holdout)
    hearts = {f"P-{i:03d}": random_heart_signature(rng) for i in range(n_patients)}
    for pid, h in hearts.items():
        db.enroll(pid, record_ecg(h, 60, rng))

    genuine_rel, impostor_rel, ident = [], [], []          # ident: (true_pid, best_pid, best_rel)
    for pid, h in hearts.items():
        for _ in range(scans_per):
            res = db.identify(record_ecg(h, 10, rng))
            rel = {p: db.relative_score(p, s) for p, s in res.all_scores.items()}
            genuine_rel.append(rel[pid])
            impostor_rel += [r for p, r in rel.items() if p != pid]
            best = max(res.all_scores, key=res.all_scores.get)
            ident.append((pid, best, rel[best]))
    stranger_best = []
    for _ in range(n_strangers):
        res = db.identify(record_ecg(random_heart_signature(rng), 10, rng))
        best = max(res.all_scores, key=res.all_scores.get)
        stranger_best.append(db.relative_score(best, res.all_scores[best]))
    return {"genuine": np.array(genuine_rel), "impostor": np.array(impostor_rel),
            "ident": ident, "stranger": np.array(stranger_best)}


def metrics_at(pop: dict, margin: float) -> dict:
    thr = -margin
    g, imp, st = pop["genuine"], pop["impostor"], pop["stranger"]
    correct = sum(best == true and r >= thr for true, best, r in pop["ident"])
    wrong = sum(best != true and r >= thr for true, best, r in pop["ident"])
    n = len(pop["ident"])
    return {
        "ident_correct": correct, "ident_wrong": wrong, "ident_reject": n - correct - wrong, "n_genuine": n,
        "open_set_false_accept": int((st >= thr).sum()), "n_stranger": len(st),
        "verify_FRR_k": int((g < thr).sum()), "verify_FAR_k": int((imp >= thr).sum()),
        "n_genuine_claims": len(g), "n_impostor_claims": len(imp),
    }


def pool(pops: list[dict]) -> dict:
    return {"genuine": np.concatenate([p["genuine"] for p in pops]),
            "impostor": np.concatenate([p["impostor"] for p in pops]),
            "stranger": np.concatenate([p["stranger"] for p in pops]),
            "ident": [x for p in pops for x in p["ident"]]}


def eer(genuine: np.ndarray, impostor: np.ndarray) -> tuple[float, float]:
    """Equal Error Rate: the threshold where FAR = FRR. Lower is better. Returns (eer, threshold)."""
    best_gap, best = np.inf, (1.0, 0.0)
    for t in np.unique(np.concatenate([genuine, impostor])):
        far, frr = (impostor >= t).mean(), (genuine < t).mean()
        if abs(far - frr) < best_gap:
            best_gap, best = abs(far - frr), ((far + frr) / 2, t)
    return float(best[0]), float(best[1])


def pct(k, n):
    lo, hi = clopper_pearson(k, n)
    return f"{k:>5}/{n:<6} {k / n:7.2%}  [95% CI {lo:6.2%} - {hi:6.2%}]"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--patients", type=int, default=30)
    ap.add_argument("--scans", type=int, default=5)
    ap.add_argument("--strangers", type=int, default=100)
    ap.add_argument("--seeds", type=int, default=3, help="test populations (calibration uses as many, different seeds)")
    ap.add_argument("--far-target", type=float, default=0.001, help="max verification false-accept rate when choosing the margin")
    args = ap.parse_args()

    for holdout in (0.0, 0.3):
        label = "in-sample reference (original)" if holdout == 0 else "held-out reference (30% of enrollment beats)"
        print(f"\n=================== {label} ===================")
        calib = pool([run_population(1000 + s, args.patients, args.scans, args.strangers, holdout) for s in range(args.seeds)])
        test_pops = [run_population(s, args.patients, args.scans, args.strangers, holdout) for s in range(args.seeds)]
        test = pool(test_pops)

        # choose the most lenient margin whose CALIBRATION false-accept rate stays under the target
        margins = np.round(np.arange(0.5, 40.01, 0.5), 2)
        chosen = margins[0]
        for m in margins:
            mm = metrics_at(calib, m)
            if mm["verify_FAR_k"] / mm["n_impostor_claims"] <= args.far_target and mm["open_set_false_accept"] == 0:
                chosen = m
        print(f"margin chosen on calibration seeds (FAR <= {args.far_target:.2%}, no stranger accepted): {chosen}"
              f"   (original code uses 5.0)")

        for m, name in ((5.0, "original margin 5.0"), (chosen, f"calibrated margin {chosen}")):
            r = metrics_at(test, m)
            print(f"\n  TEST seeds 0..{args.seeds - 1}, {name}")
            print(f"    identification correct      {pct(r['ident_correct'], r['n_genuine'])}")
            print(f"    identification wrong person {pct(r['ident_wrong'], r['n_genuine'])}")
            print(f"    identification no-match     {pct(r['ident_reject'], r['n_genuine'])}")
            print(f"    strangers accepted (open set){pct(r['open_set_false_accept'], r['n_stranger'])}")
            print(f"    verification FRR (1:1)      {pct(r['verify_FRR_k'], r['n_genuine_claims'])}")
            print(f"    verification FAR (1:1)      {pct(r['verify_FAR_k'], r['n_impostor_claims'])}")

        e, t = eer(test["genuine"], test["impostor"])
        labels = np.r_[np.ones(len(test["genuine"])), np.zeros(len(test["impostor"]))]
        auc = roc_auc_score(labels, np.r_[test["genuine"], test["impostor"]])
        print(f"\n    verification EER {e:.2%} at margin {-t:.1f};  ROC AUC {auc:.4f}")
        per_seed = [metrics_at(p, 5.0)["ident_correct"] / metrics_at(p, 5.0)["n_genuine"] for p in test_pops]
        print(f"    identification accuracy per test seed at margin 5.0: {', '.join(f'{x:.1%}' for x in per_seed)}")

    print("\nReminder: all data is synthetic. Real ECGs (motion, electrode placement, arrhythmias, months between "
          "scans) would be harder; validate on PhysioNet ECG-ID before claiming real-world accuracy.")


if __name__ == "__main__":
    main()
