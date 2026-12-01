"""
Mock medical records.

In the real product these would live in an encrypted cloud database (or the
hospital's electronic health record system) and only authorized providers
could unlock them. For the prototype, a few fictional patients are stored in
a plain dictionary. Every name and detail here is made up.
"""

from dataclasses import dataclass


@dataclass
class PatientRecord:
    patient_id: str
    name: str
    age: int
    blood_type: str
    allergies: list[str]
    medications: list[str]
    conditions: list[str]
    emergency_contact: str

    def summary(self) -> str:
        """A short, paramedic-friendly view of the record."""
        none = "None on file"
        return "\n".join([
            f"  Name:              {self.name} (age {self.age})",
            f"  Blood type:        {self.blood_type}",
            f"  Allergies:         {', '.join(self.allergies) or none}",
            f"  Medications:       {', '.join(self.medications) or none}",
            f"  Conditions:        {', '.join(self.conditions) or none}",
            f"  Emergency contact: {self.emergency_contact}",
        ])


SAMPLE_PATIENTS = [
    PatientRecord("P-001", "Jordan Rivera", 34, "O+", ["Penicillin"], ["Lisinopril"],
                  ["Hypertension"], "Sam Rivera (spouse)"),
    PatientRecord("P-002", "Avery Chen", 58, "A-", ["Latex", "Sulfa drugs"], ["Metformin", "Atorvastatin"],
                  ["Type 2 diabetes"], "Lee Chen (son)"),
    PatientRecord("P-003", "Morgan Patel", 22, "B+", [], ["Albuterol inhaler"],
                  ["Asthma"], "Priya Patel (mother)"),
    PatientRecord("P-004", "Taylor Brooks", 71, "AB+", ["Aspirin"], ["Warfarin"],
                  ["Atrial fibrillation"], "Casey Brooks (daughter)"),
    PatientRecord("P-005", "Riley Okafor", 45, "O-", ["Peanuts"], [],
                  [], "Dana Okafor (partner)"),
]

RECORDS_BY_ID = {record.patient_id: record for record in SAMPLE_PATIENTS}
