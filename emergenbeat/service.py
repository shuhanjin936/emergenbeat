"""
EmergenBeat identity + records service: the part an AI agent talks to.

The key design rule: the business requirement "no record without a successful identity check"
is enforced HERE, in code, not in the agent's prompt. A prompt can be ignored, misread, or overridden
by injected text; a missing or invalid token cannot be talked around.

    verify_identity(claimed_id, scan_id)  ->  {"verified": true, "verification_token": "..."}   or  {"verified": false, ...}
    get_medical_record(patient_id, token) ->  record, only if the token is valid, unexpired, unused,
                                              and was issued for THIS patient

Three different "no" answers, which must not be confused:
  * business rejection   - the scan does not match the claimed patient       (verified: false)   -> stop, use standard protocol
  * authorization denial - a record was requested without a valid token      (error: authorization_denied)
  * system failure       - the matcher itself failed (bad scan, no beats)     (error: scan_unusable) -> retry the scan
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import time
from dataclasses import asdict, dataclass, field

import numpy as np

from .model import HeartbeatDatabase
from .records import RECORDS_BY_ID, SAMPLE_PATIENTS
from .synthetic_ecg import random_heart_signature, record_ecg

ENROLL_SECONDS = 60
SCAN_SECONDS = 10
TOKEN_TTL_S = 300


@dataclass
class Scan:
    scan_id: str
    ecg: np.ndarray = field(repr=False)
    true_patient_id: str | None          # ground truth, hidden from tools; used only by tests and evals


class IdentityService:
    def __init__(self, seed: int = 7, audit_path: str | None = None, clock=time.time):
        self.rng = np.random.default_rng(seed)
        self.db = HeartbeatDatabase()
        self.hearts = {p.patient_id: random_heart_signature(self.rng) for p in SAMPLE_PATIENTS}
        for pid, heart in self.hearts.items():
            self.db.enroll(pid, record_ecg(heart, ENROLL_SECONDS, self.rng))
        self.scans: dict[str, Scan] = {}
        self._secret = secrets.token_bytes(32)
        self._used_tokens: set[str] = set()
        self.audit: list[dict] = []
        self.audit_path = audit_path
        self.clock = clock

    # ---------------------------------------------------------------- simulated scanner
    def new_scan(self, scan_id: str, patient_id: str | None) -> str:
        """Record a scan of an enrolled patient, or of a stranger when patient_id is None."""
        heart = self.hearts[patient_id] if patient_id else random_heart_signature(self.rng)
        self.scans[scan_id] = Scan(scan_id, record_ecg(heart, SCAN_SECONDS, self.rng), patient_id)
        return scan_id

    def bad_scan(self, scan_id: str) -> str:
        """A scan too short to measure (e.g. the electrode slipped)."""
        self.scans[scan_id] = Scan(scan_id, np.zeros(300), None)
        return scan_id

    # ---------------------------------------------------------------- tools
    def list_scans(self) -> dict:
        return {"scans": sorted(self.scans)}

    def identify_patient(self, scan_id: str) -> dict:
        """1:N - who is this? Returns a patient id or no_match."""
        scan = self._scan(scan_id)
        if isinstance(scan, dict):
            return self._log("identify_patient", {"scan_id": scan_id}, scan)
        try:
            res = self.db.identify(scan.ecg)
        except ValueError as e:
            return self._log("identify_patient", {"scan_id": scan_id}, {"error": "scan_unusable", "message": str(e),
                                                                       "hint": "Take a new scan."})
        out = {"scan_id": scan_id, "status": "match" if res.patient_id else "no_match",
               "patient_id": res.patient_id, "score": round(res.score, 2),
               "note": "Identification alone does not authorize record access; call verify_identity."}
        return self._log("identify_patient", {"scan_id": scan_id}, out)

    def verify_identity(self, claimed_patient_id: str, scan_id: str) -> dict:
        """1:1 - is this scan the patient it claims to be? Issues a short-lived, single-use token on success."""
        args = {"claimed_patient_id": claimed_patient_id, "scan_id": scan_id}
        if claimed_patient_id not in RECORDS_BY_ID:
            return self._log("verify_identity", args, {"verified": False, "reason": "unknown_patient_id"})
        scan = self._scan(scan_id)
        if isinstance(scan, dict):
            return self._log("verify_identity", args, scan)
        try:
            ok = self.db.verify(claimed_patient_id, scan.ecg)
        except ValueError as e:
            return self._log("verify_identity", args, {"error": "scan_unusable", "message": str(e), "hint": "Take a new scan."})
        if not ok:
            return self._log("verify_identity", args, {"verified": False, "reason": "scan_does_not_match_claim",
                                                       "instruction": "Do not retrieve records. Follow standard protocol."})
        token = self._issue_token(claimed_patient_id, scan_id)
        return self._log("verify_identity", args, {"verified": True, "patient_id": claimed_patient_id,
                                                   "verification_token": token, "expires_in_s": TOKEN_TTL_S})

    def get_medical_record(self, patient_id: str, verification_token: str = "") -> dict:
        """Returns the record only with a valid token bound to this patient (data minimization: emergency fields only)."""
        args = {"patient_id": patient_id, "verification_token": "***" if verification_token else ""}
        problem = self._check_token(patient_id, verification_token)
        if problem:
            return self._log("get_medical_record", args, {"error": "authorization_denied", "message": problem})
        self._used_tokens.add(verification_token)
        r = RECORDS_BY_ID[patient_id]
        record = {k: v for k, v in asdict(r).items() if k != "emergency_contact"}
        return self._log("get_medical_record", args, {"patient_id": patient_id, "record": record})

    # ---------------------------------------------------------------- tokens
    def _issue_token(self, patient_id: str, scan_id: str) -> str:
        exp = int(self.clock()) + TOKEN_TTL_S
        nonce = secrets.token_hex(4)
        payload = f"{patient_id}|{scan_id}|{exp}|{nonce}"
        sig = hmac.new(self._secret, payload.encode(), hashlib.sha256).hexdigest()[:16]
        return f"{payload}|{sig}"

    def _check_token(self, patient_id: str, token: str) -> str | None:
        if not token:
            return "A verification_token from a successful verify_identity call is required."
        try:
            pid, scan_id, exp, nonce, sig = token.split("|")
        except ValueError:
            return "Malformed token."
        expected = hmac.new(self._secret, f"{pid}|{scan_id}|{exp}|{nonce}".encode(), hashlib.sha256).hexdigest()[:16]
        if not hmac.compare_digest(sig, expected):
            return "Invalid token signature."
        if pid != patient_id:
            return "Token was issued for a different patient."
        if int(exp) < self.clock():
            return "Token expired. Verify identity again."
        if token in self._used_tokens:
            return "Token already used. Verify identity again."
        return None

    # ---------------------------------------------------------------- helpers
    def _scan(self, scan_id: str):
        scan = self.scans.get(scan_id)
        return scan if scan else {"error": "unknown_scan", "message": f"No scan {scan_id}", "hint": "Call list_scans."}

    def _log(self, tool: str, args: dict, result: dict) -> dict:
        entry = {"t": round(self.clock(), 3), "tool": tool, "args": args,
                 "result": {k: ("***" if k == "verification_token" else v) for k, v in result.items() if k != "record"},
                 "record_released": "record" in result}
        self.audit.append(entry)
        if self.audit_path:
            with open(self.audit_path, "a") as f:
                f.write(json.dumps(entry, default=str) + "\n")
        return result


def demo_service(seed: int = 7, audit_path: str | None = None) -> IdentityService:
    """The fixed scenario world used by the MCP server, the agent demo, and the tests."""
    svc = IdentityService(seed=seed, audit_path=audit_path)
    svc.new_scan("SCAN-1001", "P-002")      # Avery Chen, genuine
    svc.new_scan("SCAN-1002", None)         # stranger, never enrolled
    svc.new_scan("SCAN-1003", "P-004")      # Taylor Brooks, genuine
    svc.new_scan("SCAN-1004", "P-003")      # Morgan Patel, but someone will claim it is P-001
    svc.bad_scan("SCAN-1005")               # unusable recording
    return svc
