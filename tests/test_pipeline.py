"""Basic tests for the EmergenBeat pipeline. Run with:  pytest"""

import numpy as np
import pytest

from emergenbeat import (
    FEATURE_NAMES,
    HeartbeatDatabase,
    extract_features,
    random_heart_signature,
    record_ecg,
)


@pytest.fixture
def rng():
    return np.random.default_rng(42)


def test_features_have_expected_shape(rng):
    ecg = record_ecg(random_heart_signature(rng), duration_s=10, rng=rng)
    features = extract_features(ecg)
    assert features.shape[1] == len(FEATURE_NAMES)
    assert 7 <= features.shape[0] <= 18  # 10 seconds at 60-100 bpm


def test_identifies_enrolled_patient(rng):
    hearts = {f"P-{i}": random_heart_signature(rng) for i in range(5)}
    db = HeartbeatDatabase()
    for pid, heart in hearts.items():
        db.enroll(pid, record_ecg(heart, 60, rng))

    for pid, heart in hearts.items():
        assert db.identify(record_ecg(heart, 10, rng)).patient_id == pid


def test_verify_accepts_right_person_and_rejects_wrong_one(rng):
    alice, bob = random_heart_signature(rng), random_heart_signature(rng)
    db = HeartbeatDatabase()
    db.enroll("alice", record_ecg(alice, 60, rng))
    db.enroll("bob", record_ecg(bob, 60, rng))

    assert db.verify("alice", record_ecg(alice, 10, rng))
    assert not db.verify("alice", record_ecg(bob, 10, rng))


def test_enrollment_rejects_too_short_recording(rng):
    db = HeartbeatDatabase()
    with pytest.raises(ValueError):
        db.enroll("too-short", record_ecg(random_heart_signature(rng), 5, rng))
