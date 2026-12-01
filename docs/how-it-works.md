# How EmergenBeat Works

A plain-language walkthrough of the technology, from the heartbeat to the medical record.

## 1. Why a heartbeat can identify you

An electrocardiogram (ECG) records the electrical activity of your heart. Each heartbeat makes the same five-part shape, named after the letters **P, Q, R, S, T**:

| Wave | What it looks like | What the heart is doing |
|---|---|---|
| **P** | Small bump | Upper chambers (atria) contract |
| **Q** | Small dip | Electrical signal starts spreading through the lower chambers |
| **R** | Tall spike | Lower chambers (ventricles) contract: the main "pump" |
| **S** | Dip after the spike | Signal finishes spreading |
| **T** | Rounded bump | Ventricles reset for the next beat |

The exact heights, widths, and spacing of these waves depend on the size, shape, and position of your heart and how its electrical pathways are wired. That makes the pattern unique to each person. Compared with other biometrics:

- **Fingerprints and face scans** can be faked, worn down, or blocked by injuries.
- **A heartbeat** is internal, always present, and proves the person is alive, so it is very hard to forge.

## 2. The NASA patents

NASA Ames Research Center developed and patented ECG-based identification:

- **[TOP2-202](https://technology.nasa.gov/patent/TOP2-202), Method and Device for Biometric Verification and Identification:** verifies identity from the heartbeat ECG signal, using multiple ECG leads for better accuracy.
- **[TOP2-186, HeartBeatID](https://technology.nasa.gov/patent/TOP2-186):** processes the raw ECG into statistical parameters (peak amplitudes, time intervals, wave angles) that are saved and later compared.

NASA's method works in three modes:

1. **Enrollment:** record a person's ECG and save their unique parameters.
2. **Verification:** check whether a live ECG matches a *claimed* identity.
3. **Identification:** search the whole database to find *who* a live ECG belongs to.

It extracts **192+ features** and models them with a **Gaussian mixture model**, a statistical method that learns each person's normal *range* of heartbeat shapes instead of relying on one perfect template.

## 3. The EmergenBeat workflow

### Step 1: Enroll (before any emergency)
- The patient registers at a hospital, clinic, or insurance partner.
- Electrodes on the wrist or fingers capture a few seconds of ECG.
- The heartbeat features are extracted and stored in an **encrypted cloud database**, linked to the patient's medical history, allergies, medications, and insurance.

### Step 2: Scan (during the emergency)
- A paramedic finds an unconscious patient with no ID.
- A **portable ECG scanner** records a short signal and sends it over Bluetooth to the EmergenBeat app.

### Step 3: Identify
- The app compares the live scan to stored profiles, on the device or through a cloud API.
- Within seconds it either **identifies the patient** and shows their key medical information, or reports **no confident match** so staff follow standard protocol.

### Step 4: Hospital integration
- At check-in, the hospital's scanner re-verifies the patient with the same model.
- The hospital's electronic health record (EHR) is matched automatically, with no wristbands or forms.
- ECG verification can also protect medication dispensing, device access, and room assignments.

## 4. How the prototype code maps to this

| Real-world piece | Prototype file | What it does |
|---|---|---|
| Patient / ECG scanner | `emergenbeat/synthetic_ecg.py` | Simulates realistic ECG recordings, each person with a unique heartbeat shape |
| Feature extraction | `emergenbeat/features.py` | Filters noise, finds each R spike, and measures 12 PQRST features per beat |
| Matching engine | `emergenbeat/model.py` | Trains one Gaussian mixture model per patient. `identify()` and `verify()` score new scans |
| Medical record database | `emergenbeat/records.py` | Fictional patient records shown after a match |

### Safety by design

The worst outcome is showing a provider the **wrong** person's records. So the model only reports a match when the scan scores close to how well that patient matched their own enrollment data. Otherwise it says "no match." In testing on simulated data this produced **zero wrong-person matches**, at the cost of occasionally saying "no match" for an enrolled patient.

## 5. What a production version would need

- **More features and leads:** move from 12 features to NASA's full 192+ parameter method.
- **Real-world validation:** test on public datasets (e.g. PhysioNet ECG-ID) and in field conditions with motion and noise.
- **Privacy and compliance:** HIPAA-compliant encrypted storage and access controls so only authorized providers can unlock records.
- **Regulation:** FDA clearance for the scanner as a medical device.
- **Licensing:** a commercial license for the NASA patents.
- **Interoperability:** EHR integration through standards like HL7 FHIR.
