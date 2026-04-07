from dataclasses import dataclass, field
from typing import List

@dataclass
class PatientState:
    id: int
    heart_rate: int
    blood_pressure_systolic: int
    blood_pressure_diastolic: int
    oxygen_level: int
    activity_level: int
    medication_adherence: float
    critical_flag: bool = False
    death_flag: bool = False
    history_indices: List[int] = field(default_factory=list)