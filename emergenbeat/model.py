"""
The matching model: the "Enroll -> Scan -> Identify" part of EmergenBeat.

Big picture
-----------
* Enroll:   When a patient registers, we record their ECG, measure every
            heartbeat, and train a small statistical model that learns what
            *their* heartbeats look like.
* Identify: When a paramedic scans an unknown patient, we ask every enrolled
            patient's model "how likely is it that these heartbeats came from
            you?" The best-scoring patient wins, as long as the score is high
            enough. If nobody scores well, we say "no match" instead of guessing.
* Verify:   If someone *claims* to be a specific patient (e.g. at hospital
            check-in), we only check that one model.

Why a Gaussian mixture model (GMM)?
-----------------------------------
NASA's HeartBeatID patent uses a Gaussian mixture model. A GMM describes a
cloud of data points as a few overlapping bell curves. A person's heartbeats
are never exactly identical, so instead of storing a single "template" beat,
the GMM learns the normal *range* of each person's heartbeat shape.
"""

from dataclasses import dataclass, field

import numpy as np
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from .features import extract_features

# How far below a patient's own enrollment score a new scan may fall and still
# count as a match. Lower = stricter (fewer false matches, more "no match").
MATCH_MARGIN = 5.0


@dataclass
class MatchResult:
    """What the system tells the paramedic after a scan."""

    patient_id: str | None  # None means "no confident match"
    score: float            # higher = more confident
    all_scores: dict[str, float] = field(default_factory=dict)


class HeartbeatDatabase:
    """Stores enrolled patients and matches new ECG scans against them."""

    def __init__(self, n_components: int = 2, random_state: int = 0, holdout_fraction: float = 0.0,
                 match_margin: float = MATCH_MARGIN):
        """holdout_fraction > 0: fit each patient's GMM on part of their enrollment beats and compute their
        reference ("own") score on the held-out rest. Scoring the same beats the model was trained on is
        optimistic (in-sample), which makes the threshold too strict; held-out beats look like a real new scan.
        match_margin: how far below the reference score a scan may fall and still match (lower = stricter)."""
        self.n_components = n_components
        self.random_state = random_state
        self.holdout_fraction = holdout_fraction
        self.match_margin = match_margin
        self._beats: dict[str, np.ndarray] = {}      # patient_id -> feature table
        self._models: dict[str, GaussianMixture] = {}
        self._own_scores: dict[str, float] = {}       # each patient's score on their own enrollment
        self._scaler = StandardScaler()
        self._needs_training = True

    # ------------------------------------------------------------------ enroll
    def enroll(self, patient_id: str, raw_ecg: np.ndarray) -> int:
        """Register a patient from an ECG recording. Returns the number of beats used."""
        beats = extract_features(raw_ecg)
        if len(beats) < 10:
            raise ValueError("Need at least 10 heartbeats to enroll. Record a little longer.")
        self._beats[patient_id] = beats
        self._needs_training = True
        return len(beats)

    @property
    def patient_ids(self) -> list[str]:
        return list(self._beats)

    def _train(self) -> None:
        """(Re)train every patient's model. Runs automatically when needed."""
        # Put all features on the same scale (e.g. ratios ~0.2 vs timings ~200 ms).
        self._scaler.fit(np.vstack(list(self._beats.values())))

        for patient_id, beats in self._beats.items():
            scaled = self._scaler.transform(beats)
            fit_beats, ref_beats = scaled, scaled
            if self.holdout_fraction > 0:
                n_ref = max(3, int(len(scaled) * self.holdout_fraction))
                fit_beats, ref_beats = scaled[:-n_ref], scaled[-n_ref:]   # later beats = held-out reference
            gmm = GaussianMixture(
                n_components=self.n_components,
                covariance_type="diag",
                reg_covar=0.05,          # keeps the model from being over-confident
                random_state=self.random_state,
            )
            gmm.fit(fit_beats)
            self._models[patient_id] = gmm
            self._own_scores[patient_id] = self._score(patient_id, ref_beats)
        self._needs_training = False

    # ---------------------------------------------------------------- matching
    def _score(self, patient_id: str, scaled_beats: np.ndarray) -> float:
        """How well do these beats fit one patient's model? Higher = better fit.

        We score every beat separately and take the median, so one glitchy beat
        (e.g. the patient moved) can't ruin the whole scan.
        """
        per_beat = self._models[patient_id].score_samples(scaled_beats)
        return float(np.median(per_beat))

    def _score_all(self, raw_ecg: np.ndarray) -> dict[str, float]:
        """Score a scan against every enrolled patient."""
        if not self._beats:
            raise RuntimeError("No patients enrolled yet.")
        if self._needs_training:
            self._train()
        scaled = self._scaler.transform(extract_features(raw_ecg))
        return {pid: self._score(pid, scaled) for pid in self._models}

    def _is_confident(self, patient_id: str, score: float) -> bool:
        return score >= self._own_scores[patient_id] - self.match_margin

    def relative_score(self, patient_id: str, score: float) -> float:
        """score minus that patient's reference score; a scan matches if this is >= -match_margin."""
        if self._needs_training:
            self._train()
        return score - self._own_scores[patient_id]

    def identify(self, raw_ecg: np.ndarray) -> MatchResult:
        """Who is this? Compare a scan against everyone in the database."""
        scores = self._score_all(raw_ecg)
        best_id = max(scores, key=scores.get)
        best_score = scores[best_id]
        matched = best_id if self._is_confident(best_id, best_score) else None
        return MatchResult(matched, best_score, scores)

    def verify(self, claimed_patient_id: str, raw_ecg: np.ndarray) -> bool:
        """Is this person who they say they are? Checks just one patient."""
        if claimed_patient_id not in self._beats:
            return False
        score = self._score_all(raw_ecg)[claimed_patient_id]
        return self._is_confident(claimed_patient_id, score)
