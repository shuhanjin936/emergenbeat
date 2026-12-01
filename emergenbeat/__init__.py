"""EmergenBeat: a prototype of heartbeat-based patient identification.

Built at HackATL (Emory University) by team Nailong & Friends.
"""

from .features import FEATURE_NAMES, extract_features
from .model import HeartbeatDatabase, MatchResult
from .records import RECORDS_BY_ID, SAMPLE_PATIENTS, PatientRecord
from .synthetic_ecg import SAMPLE_RATE_HZ, HeartSignature, random_heart_signature, record_ecg

__all__ = [
    "FEATURE_NAMES",
    "extract_features",
    "HeartbeatDatabase",
    "MatchResult",
    "RECORDS_BY_ID",
    "SAMPLE_PATIENTS",
    "PatientRecord",
    "SAMPLE_RATE_HZ",
    "HeartSignature",
    "random_heart_signature",
    "record_ecg",
]
