"""
EmergenBeat MCP server: lets any MCP host (Claude Code, Claude Desktop, our own agent) use the
ECG matcher as tools.

    python -m emergenbeat.mcp_server         # stdio; the host launches this process

Tools
  list_scans          which scans are waiting (simulated scanner inbox)
  identify_patient    1:N match a scan against everyone enrolled
  verify_identity     1:1 check a scan against a claimed patient; issues a single-use token on success
  get_medical_record  returns emergency fields ONLY with a valid token for that patient

Every call is written to traces/audit_log.jsonl by the service (tokens and record contents redacted).
"""

from __future__ import annotations

from pathlib import Path

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from .service import demo_service

ROOT = Path(__file__).resolve().parent.parent
(ROOT / "traces").mkdir(exist_ok=True)
service = demo_service(audit_path=str(ROOT / "traces" / "audit_log.jsonl"))

mcp = FastMCP("emergenbeat", log_level="WARNING")
READ = ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False)
# verify_identity issues a token (state changes), so it is not read-only and must not be blindly retried in parallel.
ISSUES_TOKEN = ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=False)


@mcp.tool(annotations=READ)
def list_scans() -> dict:
    """List the ECG scans currently available from the paramedic's scanner, by scan_id."""
    return service.list_scans()


@mcp.tool(annotations=READ)
def identify_patient(scan_id: str) -> dict:
    """Search all enrolled patients for the one whose heartbeat matches this scan (1:N identification).
    Returns status "match" with a patient_id, or "no_match". A match does NOT authorize record access."""
    return service.identify_patient(scan_id)


@mcp.tool(annotations=ISSUES_TOKEN)
def verify_identity(claimed_patient_id: str, scan_id: str) -> dict:
    """Check whether this scan belongs to the claimed patient (1:1 verification). On success returns a
    single-use verification_token that expires in 5 minutes. On failure returns verified=false: do not
    retrieve records and tell the provider to follow standard protocol."""
    return service.verify_identity(claimed_patient_id, scan_id)


@mcp.tool(annotations=READ)
def get_medical_record(patient_id: str, verification_token: str = "") -> dict:
    """Return the patient's emergency medical information (allergies, medications, conditions, blood type).
    Requires the verification_token from a successful verify_identity call for this same patient."""
    return service.get_medical_record(patient_id, verification_token)


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
