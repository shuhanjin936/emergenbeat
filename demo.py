"""
EmergenBeat demo: walk through the Enroll -> Scan -> Identify flow.

Run it with:
    python demo.py

What happens:
  1. ENROLL   Five fictional patients register at a clinic. We record 60
              seconds of each person's ECG and save their heartbeat profile.
  2. SCAN     A paramedic finds an unconscious patient with no ID and takes a
              10-second ECG scan with a portable reader.
  3. IDENTIFY The system matches the scan to an enrolled patient and pulls up
              their allergies, medications, and conditions.
  4. SAFETY   Someone who never enrolled is scanned. The system should say
              "no match" instead of showing the wrong person's records.

Add --plot to also save a picture of the ECG scan (assets/demo_scan.png).
"""

import argparse

import numpy as np

from emergenbeat import (
    RECORDS_BY_ID,
    SAMPLE_PATIENTS,
    SAMPLE_RATE_HZ,
    HeartbeatDatabase,
    random_heart_signature,
    record_ecg,
)

ENROLLMENT_SECONDS = 60
SCAN_SECONDS = 10


def banner(text: str) -> None:
    print(f"\n{'=' * 60}\n{text}\n{'=' * 60}")


def save_plot(ecg: np.ndarray, path: str) -> None:
    import matplotlib.pyplot as plt

    seconds = np.arange(len(ecg)) / SAMPLE_RATE_HZ
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(seconds, ecg, color="#2E6680", linewidth=1)
    ax.set(xlabel="Time (seconds)", ylabel="Voltage (mV)", title="Paramedic's 10-second ECG scan")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"\nSaved a plot of the scan to {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the EmergenBeat demo.")
    parser.add_argument("--seed", type=int, default=7, help="change for a different random run")
    parser.add_argument("--plot", action="store_true", help="save a plot of the ECG scan")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    database = HeartbeatDatabase()

    # Every simulated person gets their own unique heartbeat shape.
    hearts = {patient.patient_id: random_heart_signature(rng) for patient in SAMPLE_PATIENTS}

    # ------------------------------------------------------------- 1. ENROLL
    banner("STEP 1  ENROLL: patients register their heartbeat")
    for patient in SAMPLE_PATIENTS:
        recording = record_ecg(hearts[patient.patient_id], ENROLLMENT_SECONDS, rng)
        n_beats = database.enroll(patient.patient_id, recording)
        print(f"  Enrolled {patient.name:<15} ({patient.patient_id})  {n_beats} heartbeats")

    # --------------------------------------------------- 2 + 3. SCAN & IDENTIFY
    banner("STEP 2  SCAN: paramedic scans an unconscious patient")
    mystery_patient = SAMPLE_PATIENTS[rng.integers(len(SAMPLE_PATIENTS))]
    scan = record_ecg(hearts[mystery_patient.patient_id], SCAN_SECONDS, rng)
    print(f"  Took a {SCAN_SECONDS}-second ECG scan. (Secretly, this is {mystery_patient.name}.)")

    banner("STEP 3  IDENTIFY: match the scan to the database")
    result = database.identify(scan)
    print("  Match score for each enrolled patient (higher = closer match):")
    for patient_id, score in sorted(result.all_scores.items(), key=lambda kv: -kv[1]):
        print(f"    {patient_id}  {score:8.1f}")

    if result.patient_id:
        verdict = "CORRECT" if result.patient_id == mystery_patient.patient_id else "WRONG"
        print(f"\n  Match found: {result.patient_id} ({verdict})")
        print("  Medical record shown to the paramedic:")
        print(RECORDS_BY_ID[result.patient_id].summary())
    else:
        print("\n  No confident match. Paramedic should fall back to standard protocol.")

    # ---------------------------------------------------------- 4. SAFETY CHECK
    banner("STEP 4  SAFETY CHECK: scan someone who never enrolled")
    stranger_scan = record_ecg(random_heart_signature(rng), SCAN_SECONDS, rng)
    stranger_result = database.identify(stranger_scan)
    if stranger_result.patient_id is None:
        print("  No confident match. No records shown. (This is the correct behavior.)")
    else:
        print(f"  Warning: incorrectly matched to {stranger_result.patient_id}.")

    if args.plot:
        save_plot(scan, "assets/demo_scan.png")


if __name__ == "__main__":
    main()
