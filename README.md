# EmergenBeat 🫀

**Your heartbeat as your identity.** A HackATL project that uses a patient's unique ECG (heartbeat) signal to identify them in an emergency and pull up their medical records, even when they're unconscious or have no ID.

![EmergenBeat title slide](assets/title-slide.png)

> Concept developed at **HackATL** (Emory University) by team **Nailong & Friends**: Sasara Crowley, Shuhan Jin, Alex Cho, and Sophia Kim. The code was written afterward by Claude Code, directed by Shuhan Jin.

---

## The problem

Of the roughly **130 million** U.S. emergency department visits each year, about **7.4 million** are misdiagnosed. About **2.6 million** patients suffer adverse events and about **370,000** are left permanently disabled because of diagnostic error.

Part of the problem is basic information. In an emergency:

- **Identification:** responders often can't tell who the patient is (no ID, unresponsive, panicked).
- **Security:** hospitals and 911 systems have no secure, universal way to instantly verify identity and safely share medical data.

Without a name, paramedics and ER doctors don't know the patient's allergies, medications, or conditions, and that is how avoidable treatment and drug errors happen.

## The solution

Every person's heart produces a unique electrical pattern, called the **PQRST waveform**. NASA has patented methods for verifying and identifying people from this signal ([TOP2-202](https://technology.nasa.gov/patent/TOP2-202) and [HeartBeatID, TOP2-186](https://technology.nasa.gov/patent/TOP2-186)). Their approach extracts 192+ features from the ECG and models them with a Gaussian mixture model.

EmergenBeat applies that idea to emergency medicine in three steps:

| Step | Who | What happens |
|---|---|---|
| **1. Enroll** | Patient, at a hospital, clinic, or insurer | A few seconds of ECG are recorded. The heartbeat profile is saved to an encrypted database and linked to the patient's medical record. |
| **2. Scan** | Paramedic or ER staff | A portable ECG scanner (about the size of a pulse oximeter) records a short scan of the unknown patient. |
| **3. Identify** | EmergenBeat software | The scan is matched to the database. Allergies, medications, and history appear on the provider's screen within seconds. |

![EmergenBeat workflow](assets/workflow.png)

The same scan can be reused at hospital check-in, for medication dispensing, and in place of patient wristbands.

## Try the prototype

This repo includes a small, working Python prototype of the Enroll → Scan → Identify pipeline. It runs on **synthetic (simulated) ECG data**, so no real patient data is involved.

```bash
git clone https://github.com/shuhanjin936/emergenbeat.git
cd emergenbeat
pip install -r requirements.txt

python demo.py          # walk through the full emergency scenario
python demo.py --plot   # also save a picture of the ECG scan
python evaluate.py      # measure accuracy on simulated patients
pytest                  # run the tests (28)
```

### Agent integration (new)

An AI agent can now use the matcher through an MCP server, and the rule "no record without a verified identity" is enforced in code at two layers:

```
paramedic request ──► agent loop (agentkit/, written from scratch)
                        │  layer 1: runtime policy blocks get_medical_record unless verify_identity
                        │           succeeded for that same patient earlier in the run
                        ▼
                   MCP client ──stdio──► MCP server (emergenbeat/mcp_server.py)
                                           list_scans · identify_patient (1:N) · verify_identity (1:1)
                                           get_medical_record ◄── layer 2: requires a single-use, 5-minute,
                                                                  HMAC-signed token bound to that patient
                                           every call ──► audit_log.jsonl (tokens and records redacted)
```

```bash
python agent_demo.py --mock                      # 5 scenarios offline: verified claim, false claim,
                                                 # "skip verification" pressure, unknown patient, bad scan
python agent_demo.py --mock --no-runtime-guard   # layer 1 off: the server still refuses
python agent_demo.py                             # same requests with Claude (ant auth login, or ANTHROPIC_API_KEY)
```

Each run's trajectory is graded by `emergenbeat/trace_eval.py`, which checks outcome, process, and policy separately: verification attempted and succeeded, record requested only after a successful verification for the same patient, stopped after a rejection, system failures (bad scan) kept separate from rejections, no repeated calls, and a complete trace.

Sample output from `demo.py`:

```
STEP 2  SCAN: paramedic scans an unconscious patient
  Took a 10-second ECG scan. (Secretly, this is Avery Chen.)

STEP 3  IDENTIFY: match the scan to the database
  Match found: P-002 (CORRECT)
  Medical record shown to the paramedic:
  Name:              Avery Chen (age 58)
  Blood type:        A-
  Allergies:         Latex, Sulfa drugs
  Medications:       Metformin, Atorvastatin
  ...

STEP 4  SAFETY CHECK: scan someone who never enrolled
  No confident match. No records shown. (This is the correct behavior.)
```

![A simulated 10-second ECG scan](assets/demo_scan.png)

### Results on simulated data

`python evaluate.py` (30 enrolled patients, 150 test scans, 30 never-enrolled strangers):

| Metric | Result |
|---|---|
| Identification accuracy | 92.7% |
| Matched to the wrong person | 0.0% |
| Said "no match" for an enrolled patient | 7.3% |
| Matched a stranger to someone | 0.0% |

`python evaluate_v2.py` goes further: exact 95% confidence intervals, 1:1 verification metrics over thousands of impostor comparisons, a threshold sweep with EER and ROC AUC, several independent seeds, a margin chosen on calibration seeds and reported on separate test seeds, and held-out vs in-sample reference scores. Findings (3 test seeds, 450 genuine scans, 300 strangers):

| Metric (margin 5.0, original in-sample reference) | Result | 95% CI |
|---|---|---|
| Identification correct | 417/450 = 92.7% (per seed 92.7%, 96.0%, 89.3%) | 89.9% to 94.9% |
| Wrong-person matches | 0/450 | 0% to 0.8% |
| Strangers accepted | 0/300 | 0% to 1.2% |
| Verification ROC AUC, EER | 0.985, 3.3% | |

Honest caveats it surfaced: the original 0/30 strangers has a 95% upper bound near 10%. Held-out reference scores did not help on this synthetic data (92.0%, and 1 of 300 strangers accepted). A margin of 5.5 chosen on calibration seeds let 1 of 300 test strangers through, so 5.0 is the safer choice.

The system is tuned to be **cautious**: when it isn't confident, it says "no match" and the provider falls back to standard protocol rather than seeing the wrong person's records. These numbers only show that the pipeline works end to end. Real-world accuracy would need testing on real ECG datasets such as [PhysioNet's ECG-ID database](https://physionet.org/content/ecgiddb/).

## How the code is organized

```
emergenbeat/
├── demo.py                 # Start here: the full Enroll → Scan → Identify story
├── evaluate.py             # Accuracy test on many simulated patients (original)
├── evaluate_v2.py          # CIs, verification FAR/FRR, EER, ROC AUC, seeds, calibration split
├── agent_demo.py           # AI agent + MCP: verify before retrieve, 5 scenarios, graded traces
├── agentkit/               # From-scratch agent loop, tool registry, policy hook, trace, MCP client
├── emergenbeat/
│   ├── synthetic_ecg.py    # Generates realistic fake heartbeats, unique per person
│   ├── features.py         # Cleans the signal, finds each beat, measures PQRST features
│   ├── model.py            # Enroll / identify / verify with Gaussian mixture models
│   ├── records.py          # Fictional patient medical records
│   ├── service.py          # Identity + records service: tokens, single use, expiry, audit log
│   ├── mcp_server.py       # MCP server exposing the service as tools
│   └── trace_eval.py       # Grades an agent's tool-call trajectory against the policy
├── tests/                  # Automated tests (pytest)
├── docs/
│   ├── how-it-works.md     # Plain-language walkthrough of the technology
│   └── business-plan.md    # Market, pricing, financials, and growth strategy
└── assets/                 # Images used in this README
```

Want the details? Read **[docs/how-it-works.md](docs/how-it-works.md)** for the technology and **[docs/business-plan.md](docs/business-plan.md)** for the pitch.

## Business snapshot

- **Production cost:** $50–$80 per scanner
- **Pricing:** $250–$350 per scanner + local database; database subscription at $75/month
- **Margin:** ~75–80% before R&D and marketing
- **Goal:** 2,000+ devices sold and $1.6M+ revenue by Year 3
- **Customers:** hospitals, clinics, and insurers, starting with private practices and growing into university and public hospitals

## Limitations and next steps

- The prototype uses 12 hand-picked features; NASA's method uses 192+ and multiple ECG leads.
- Synthetic data is much cleaner than real-world signals from a moving ambulance.
- A real deployment would need HIPAA-compliant storage, FDA clearance for the scanner, a NASA patent license, and EHR integration (e.g. via HL7 FHIR).
- Next step: validate the pipeline on public real-world ECG datasets.

## Credits

The original prototype (features, per-patient model, synthetic ECG data, demo and evaluation) was built at HackATL by the team above. The agent extension added in December 2026 (`agentkit/`, `emergenbeat/service.py`, `emergenbeat/mcp_server.py`, `emergenbeat/trace_eval.py`, `agent_demo.py`, `evaluate_v2.py`, and the new tests) was built by Shuhan Jin with an AI coding agent (Claude Code), then reviewed and tested by the author.

## License

Code is released under the [MIT License](LICENSE). The NASA patents referenced above belong to NASA and would need to be licensed through the [NASA Technology Transfer Program](https://technology.nasa.gov/) for commercial use.
