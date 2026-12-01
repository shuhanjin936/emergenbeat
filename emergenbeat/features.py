"""
Feature extraction: turning a raw ECG recording into numbers a model can use.

Steps
-----
1. Clean the signal   - remove slow drift (breathing) and high-frequency noise.
2. Find heartbeats    - locate each tall R spike.
3. Measure each beat  - find the P, Q, S, and T waves around every R spike and
                        record their heights and timings.

The output is a table with one row per heartbeat and one column per feature.

NASA's HeartBeatID patent describes 192+ features per person. This prototype
uses a simplified set of 12 so the code stays easy to read, but the idea is
the same: describe the *shape* of the heartbeat with numbers.
"""

import numpy as np
from scipy.signal import butter, filtfilt, find_peaks

from .synthetic_ecg import SAMPLE_RATE_HZ

FEATURE_NAMES = [
    # Wave heights, divided by the R height. Using ratios means the features
    # don't change if one scanner's electrodes read a bit "louder" than another's.
    "P_height_ratio",
    "Q_height_ratio",
    "S_height_ratio",
    "T_height_ratio",
    # Timings: how many milliseconds each wave sits before or after the R peak.
    "P_to_R_ms",
    "Q_to_R_ms",
    "R_to_S_ms",
    "R_to_T_ms",
    # Wave widths in milliseconds (measured at half of the wave's height).
    "P_width_ms",
    "R_width_ms",
    "T_width_ms",
    # Overall size of the QRS spike (from the bottom of Q to the bottom of S).
    "QRS_duration_ms",
]


def clean_signal(raw_ecg: np.ndarray) -> np.ndarray:
    """Keep only the 0.5-40 Hz frequencies, where heartbeat shape lives.

    Below 0.5 Hz is mostly breathing drift; above 40 Hz is mostly noise.
    """
    nyquist = SAMPLE_RATE_HZ / 2
    b, a = butter(N=3, Wn=[0.5 / nyquist, 40 / nyquist], btype="band")
    return filtfilt(b, a, raw_ecg)


def find_r_peaks(ecg: np.ndarray) -> np.ndarray:
    """Return the sample index of every R peak (the tall spike of each beat)."""
    min_gap_between_beats = int(0.4 * SAMPLE_RATE_HZ)  # max ~150 bpm
    height_threshold = 0.5 * np.percentile(ecg, 99)
    peaks, _ = find_peaks(ecg, height=height_threshold, distance=min_gap_between_beats)
    return peaks


def _ms(samples: float) -> float:
    """Convert a number of samples into milliseconds."""
    return 1000.0 * samples / SAMPLE_RATE_HZ


def _width_at_half_height(ecg: np.ndarray, peak: int, baseline: float) -> float:
    """How many samples wide a bump is, measured halfway up from the baseline."""
    half = baseline + (ecg[peak] - baseline) / 2
    left = peak
    while left > 0 and ecg[left] > half:
        left -= 1
    right = peak
    while right < len(ecg) - 1 and ecg[right] > half:
        right += 1
    return float(right - left)


def measure_beat(ecg: np.ndarray, r: int) -> list[float] | None:
    """Measure the 12 features for the single heartbeat whose R peak is at index r.

    Returns None if the beat is too close to the edge of the recording to measure.
    """
    s = SAMPLE_RATE_HZ  # shorthand: samples per second
    if r - int(0.30 * s) < 0 or r + int(0.45 * s) >= len(ecg):
        return None

    # Search windows for each wave, relative to the R peak. The P window stops
    # 250 ms before R so it never picks up the *previous* beat's T wave.
    q = r - int(0.06 * s) + np.argmin(ecg[r - int(0.06 * s): r])
    s_wave = r + 1 + np.argmin(ecg[r + 1: r + int(0.06 * s)])
    p = r - int(0.25 * s) + np.argmax(ecg[r - int(0.25 * s): r - int(0.08 * s)])
    t = r + int(0.15 * s) + np.argmax(ecg[r + int(0.15 * s): r + int(0.42 * s)])

    # Use the flat stretch just before the P wave as "zero volts".
    baseline = float(np.median(ecg[max(0, p - int(0.08 * s)): p]))
    r_height = ecg[r] - baseline
    if r_height <= 0:
        return None

    return [
        (ecg[p] - baseline) / r_height,
        (ecg[q] - baseline) / r_height,
        (ecg[s_wave] - baseline) / r_height,
        (ecg[t] - baseline) / r_height,
        _ms(r - p),
        _ms(r - q),
        _ms(s_wave - r),
        _ms(t - r),
        _ms(_width_at_half_height(ecg, p, baseline)),
        _ms(_width_at_half_height(ecg, r, baseline)),
        _ms(_width_at_half_height(ecg, t, baseline)),
        _ms(s_wave - q),
    ]


def extract_features(raw_ecg: np.ndarray) -> np.ndarray:
    """Full pipeline: raw recording in, feature table out.

    Returns an array of shape (number_of_beats, 12).
    """
    ecg = clean_signal(raw_ecg)
    rows = [measure_beat(ecg, r) for r in find_r_peaks(ecg)]
    rows = [row for row in rows if row is not None]
    if not rows:
        raise ValueError("No usable heartbeats found. Is the recording too short or too noisy?")
    return np.array(rows)
