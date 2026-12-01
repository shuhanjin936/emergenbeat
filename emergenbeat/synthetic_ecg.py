"""
Synthetic ECG generator.

We don't have real patient data (and shouldn't put any on GitHub), so this
module creates realistic-looking fake heartbeats instead.

How it works
------------
A single heartbeat on an ECG has five named bumps, called the PQRST waves:

    P  - small bump before the main spike (the upper heart chambers firing)
    Q  - small dip right before the spike
    R  - the tall spike (the main pumping chambers firing)
    S  - dip right after the spike
    T  - rounded bump at the end (the heart muscle resetting)

We draw each wave as a Gaussian "hill" (or "valley" if its height is
negative) and add them together. Every simulated person gets their own fixed
heights, widths, and timings for these waves. That is what makes their
heartbeat unique, which is the core idea behind ECG biometrics.

Each new scan of the same person also adds realistic variation:
a different heart rate, electrode gain, baseline drift, and sensor noise.
"""

from dataclasses import dataclass

import numpy as np

SAMPLE_RATE_HZ = 500  # samples per second; typical for clinical ECG devices

WAVE_NAMES = ("P", "Q", "R", "S", "T")


@dataclass
class HeartSignature:
    """The fixed, person-specific shape of one person's heartbeat.

    All three arrays have one entry per wave, in P, Q, R, S, T order.
    """

    amplitudes_mv: np.ndarray  # wave height in millivolts (negative = dip)
    widths_s: np.ndarray       # how wide each wave is, in seconds
    offsets_s: np.ndarray      # when each wave happens, relative to the R peak


# Typical values for a healthy adult, used as the "average person".
_TYPICAL_AMPLITUDES = np.array([0.15, -0.12, 1.20, -0.25, 0.30])
_TYPICAL_WIDTHS = np.array([0.025, 0.010, 0.012, 0.012, 0.045])
_TYPICAL_OFFSETS = np.array([-0.17, -0.030, 0.0, 0.030, 0.28])


def random_heart_signature(rng: np.random.Generator) -> HeartSignature:
    """Create a new, random (but realistic) person-specific heartbeat shape."""
    amplitudes = _TYPICAL_AMPLITUDES * rng.uniform(0.6, 1.4, size=5)
    widths = _TYPICAL_WIDTHS * rng.uniform(0.75, 1.3, size=5)
    offsets = _TYPICAL_OFFSETS * rng.uniform(0.85, 1.15, size=5)
    offsets[2] = 0.0  # the R peak is our reference point, so it stays at 0
    return HeartSignature(amplitudes, widths, offsets)


def record_ecg(
    signature: HeartSignature,
    duration_s: float,
    rng: np.random.Generator,
    noise_mv: float = 0.02,
) -> np.ndarray:
    """Simulate one ECG recording (one "scan") of a person.

    Parameters
    ----------
    signature : the person's HeartSignature
    duration_s : length of the recording in seconds
    rng : random number generator (pass one in so results are reproducible)
    noise_mv : how much random sensor noise to add, in millivolts

    Returns
    -------
    A 1-D numpy array of voltages sampled at SAMPLE_RATE_HZ.
    """
    n_samples = int(duration_s * SAMPLE_RATE_HZ)
    t = np.arange(n_samples) / SAMPLE_RATE_HZ
    signal = np.zeros(n_samples)

    # Things that change from scan to scan, even for the same person.
    heart_rate_bpm = rng.uniform(60, 100)
    electrode_gain = rng.uniform(0.85, 1.15)
    seconds_per_beat = 60.0 / heart_rate_bpm

    # Place one heartbeat after another, with slight natural timing jitter.
    beat_time = 0.4
    while beat_time < duration_s - 0.5:
        for amp, width, offset in zip(
            signature.amplitudes_mv, signature.widths_s, signature.offsets_s
        ):
            # Each beat is slightly different from the last (natural variability).
            amp_this_beat = amp * rng.normal(1.0, 0.03)
            center = beat_time + offset
            signal += amp_this_beat * np.exp(-((t - center) ** 2) / (2 * width**2))
        beat_time += seconds_per_beat * rng.normal(1.0, 0.02)

    signal *= electrode_gain

    # Slow "baseline wander" caused by breathing, plus random sensor noise.
    breathing_hz = rng.uniform(0.15, 0.35)
    signal += 0.05 * np.sin(2 * np.pi * breathing_hz * t + rng.uniform(0, 2 * np.pi))
    signal += rng.normal(0, noise_mv, n_samples)

    return signal
