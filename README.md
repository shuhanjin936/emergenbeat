# EmergenBeat 🫀

**Your heartbeat as your identity.** A HackATL project that uses a patient's unique ECG (heartbeat) signal to identify them in an emergency and pull up their medical records, even when they're unconscious or have no ID.

![EmergenBeat title slide](assets/title-slide.png)

> Built at **HackATL** (Emory University) by team **Nailong & Friends**: Sasara Crowley, Shuhan Jin, Alex Cho, and Sophia Kim.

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
git clone https://github.com/<your-username>/emergenbeat.git
cd emergenbeat
pip install -r requirements.txt

python demo.py          # walk through the full emergency scenario
python demo.py --plot   # also save a picture of the ECG scan
python evaluate.py      # measure accuracy on simulated patients
pytest                  # run the tests
```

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

The system is tuned to be **cautious**: when it isn't confident, it says "no match" and the provider falls back to standard protocol rather than seeing the wrong person's records. These numbers only show that the pipeline works end to end. Real-world accuracy would need testing on real ECG datasets such as [PhysioNet's ECG-ID database](https://physionet.org/content/ecgiddb/).

## How the code is organized

```
emergenbeat/
├── demo.py                 # Start here: the full Enroll → Scan → Identify story
├── evaluate.py             # Accuracy test on many simulated patients
├── emergenbeat/
│   ├── synthetic_ecg.py    # Generates realistic fake heartbeats, unique per person
│   ├── features.py         # Cleans the signal, finds each beat, measures PQRST features
│   ├── model.py            # Enroll / identify / verify with Gaussian mixture models
│   └── records.py          # Fictional patient medical records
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

## License

Code is released under the [MIT License](LICENSE). The NASA patents referenced above belong to NASA and would need to be licensed through the [NASA Technology Transfer Program](https://technology.nasa.gov/) for commercial use.
