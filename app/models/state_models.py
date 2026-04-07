from pydantic import BaseModel
from typing import List, Optional
from enum import Enum

class Action(str, Enum):
    DO_NOTHING = "do_nothing"
    SEND_REMINDER = "send_reminder"
    RECOMMEND_REST = "recommend_rest"
    ALERT_CAREGIVER = "alert_caregiver"
    ALLOCATE_DOCTOR = "allocate_doctor"
    ASSIGN_ICU_BED = "assign_icu_bed"

class PatientStateModel(BaseModel):
    id: int
    heart_rate: int
    blood_pressure_systolic: int
    blood_pressure_diastolic: int
    oxygen_level: int
    activity_level: int
    medication_adherence: float
    critical_flag: bool = False
    death_flag: bool = False

class GlobalStateModel(BaseModel):
    available_doctors: int
    icu_beds: int
    emergency_level: int

class EnvironmentState(BaseModel):
    patients: List[PatientStateModel]
    global_state: GlobalStateModel
    step: int