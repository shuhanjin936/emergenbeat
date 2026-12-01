"""
Measure how accurate the prototype is on simulated patients.

Run it with:
    python evaluate.py

We enroll a group of simulated patients, then run many test scans:
  * Genuine scans - new scans of enrolled patients. Did we pick the right person?
  * Stranger scans - scans of people who never enrolled. Did we correctly say "no match"?

Key numbers reported:
  Identification accuracy  % of genuine scans matched to the correct patient
  False reject rate        % of genuine scans where we said "no match" (safe, but slower care)
  False match rate         % of stranger scans matched to someone (the dangerous mistake)

Note: these results are on *synthetic* data and are only a sanity check of the
pipeline. Real-world accuracy would need testing on real ECG datasets.
"""

import argparse

import numpy as np

from emergenbeat import HeartbeatDatabase, random_heart_signature, record_ecg


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate EmergenBeat on simulated data.")
    parser.add_argument("--patients", type=int, default=30, help="number of enrolled patients")
    parser.add_argument("--strangers", type=int, default=30, help="number of never-enrolled people")
    parser.add_argument("--scans", type=int, default=5, help="test scans per enrolled patient")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    database = HeartbeatDatabase()

    hearts = {f"P-{i:03d}": random_heart_signature(rng) for i in range(args.patients)}
    for patient_id, heart in hearts.items():
        database.enroll(patient_id, record_ecg(heart, 60, rng))

    correct = wrong = rejected = 0
    for patient_id, heart in hearts.items():
        for _ in range(args.scans):
            result = database.identify(record_ecg(heart, 10, rng))
            if result.patient_id is None:
                rejected += 1
            elif result.patient_id == patient_id:
                correct += 1
            else:
                wrong += 1

    false_matches = sum(
        database.identify(record_ecg(random_heart_signature(rng), 10, rng)).patient_id is not None
        for _ in range(args.strangers)
    )

    total = args.patients * args.scans
    print(f"Enrolled patients: {args.patients}   Genuine scans: {total}   Stranger scans: {args.strangers}")
    print(f"Identification accuracy: {correct / total:6.1%}")
    print(f"Wrong-person matches:    {wrong / total:6.1%}")
    print(f"False reject rate:       {rejected / total:6.1%}")
    print(f"False match rate:        {false_matches / args.strangers:6.1%}")


if __name__ == "__main__":
    main()
