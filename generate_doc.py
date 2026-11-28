
from pathlib import Path

clinical_dir = Path("data/clinical_notes")
policy_dir = Path("data/policies")

clinical_dir.mkdir(parents=True, exist_ok=True)
policy_dir.mkdir(parents=True, exist_ok=True)

clinical_notes = [
    """
Patient ID: P001
Encounter Date: 2026-10-01

Chief Complaint:
Routine diabetes follow-up.

Medical History:
Type 2 diabetes mellitus.

Medication:
Metformin 500 mg twice daily.

Laboratory Results:
HbA1c: 7.2%

Assessment:
Type 2 diabetes mellitus without complications.
No confirmed diabetic neuropathy.
""",
    """
Patient ID: P002
Encounter Date: 2026-10-02

Chief Complaint:
Elevated blood pressure.

Vitals:
Blood pressure: 150/95 mmHg.

Assessment:
Confirmed essential hypertension.

Medication:
Amlodipine.
""",
    """
Patient ID: P003
Encounter Date: 2026-10-03

Laboratory Results:
eGFR: 38 mL/min/1.73m2.

Assessment:
Physician-documented chronic kidney disease
stage 3b.

Plan:
Regular renal function monitoring.
""",
    """
Patient ID: P004
Encounter Date: 2026-10-04

Chief Complaint:
Persistent cough and shortness of breath.

Assessment:
Suspected asthma.
Diagnosis has not been confirmed.

Plan:
Further pulmonary investigations pending.
""",
    """
Patient ID: P001
Encounter Date: 2026-10-20

Encounter Type:
Follow-up visit.

Assessment:
Type 2 diabetes mellitus without complications.
Newly documented essential hypertension.
""",
    """
Patient ID: P005
Encounter Date: 2026-10-06

Document Type:
Discharge summary.

Assessment:
Confirmed chronic obstructive pulmonary disease.

Medical History:
Previous tobacco use.

No confirmed diagnosis of pneumonia.
""",
    """
Patient ID: P006
Encounter Date: 2026-10-07

Medical History:
Previous episode of pneumonia in 2024.

Current Assessment:
Pneumonia resolved.
No active respiratory infection documented.
""",
    """
Patient ID: P003
Encounter Date: 2026-10-03

Document Type:
Secondary clinical note.

Assessment:
Chronic kidney disease stage 3a.

Documentation Status:
The recorded stage conflicts with another
clinical note from the same encounter.
Clinical clarification is required.
"""
]

policies = [
    """
Synthetic Policy: Diagnosis Verification

For this demonstration, confirmed diagnoses
must be supported by explicit physician
documentation.

Suspected diagnoses must be flagged for review.
Symptoms alone do not establish a confirmed
diagnosis.
""",
    """
Synthetic Policy: Medical Coding Review

Every suggested medical code must have
supporting clinical evidence.

Missing or conflicting information must be
flagged for human review.

AI-generated coding suggestions must be
reviewed before submission.
"""
]

for i, note in enumerate(clinical_notes, start=1):
    path = clinical_dir / f"clinical_note_{i:02d}.txt"
    path.write_text(note.strip(), encoding="utf-8")

for i, policy in enumerate(policies, start=1):
    path = policy_dir / f"policy_{i:02d}.txt"
    path.write_text(policy.strip(), encoding="utf-8")

print("Successfully created 10 synthetic documents.")
