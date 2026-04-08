import random
import uuid
from typing import Dict, List, Tuple, Any
from .patient import PatientState
from .resource_manager import ResourceManager
from ..models.state_models import Action
from ..models.patient_history import PatientHistory
from ..storage.event_store import EventStore

class HealthcareEnvironment:
    def __init__(self, num_patients: int = 4, total_doctors: int = 3, total_icu_beds: int = 2,
                 task_level: str = "hard", event_store: EventStore = None):
        self.num_patients = num_patients
        self.task_level = task_level
        self.current_step = 0
        self.max_steps = 100
        self.episode_id = str(uuid.uuid4())
        self.event_store = event_store or EventStore()
        
        self.resource_manager = ResourceManager(total_doctors, total_icu_beds)
        self.patients = []
        self.histories = []
        for i in range(num_patients):
            patient = PatientState(
                id=i,
                heart_rate=random.randint(70, 90),
                blood_pressure_systolic=random.randint(110, 130),
                blood_pressure_diastolic=random.randint(70, 85),
                oxygen_level=random.randint(95, 99),
                activity_level=random.randint(1, 5),
                medication_adherence=round(random.uniform(0.7, 1.0), 2)
            )
            self.patients.append(patient)
            self.histories.append(PatientHistory(i, maxlen=15))
        
        self.last_state = None
    
    def reset(self) -> Dict[str, Any]:
        self.current_step = 0
        self.episode_id = str(uuid.uuid4())
        for i, p in enumerate(self.patients):
            p.heart_rate = random.randint(70, 90)
            p.blood_pressure_systolic = random.randint(110, 130)
            p.blood_pressure_diastolic = random.randint(70, 85)
            p.oxygen_level = random.randint(95, 99)
            p.activity_level = random.randint(1, 5)
            p.medication_adherence = round(random.uniform(0.7, 1.0), 2)
            p.critical_flag = False
            p.death_flag = False
            self.histories[i] = PatientHistory(i, maxlen=15)
        
        if self.task_level == "easy":
            self.resource_manager = ResourceManager(5, 10)
        elif self.task_level == "medium":
            self.resource_manager = ResourceManager(3, 5)
        else:
            self.resource_manager = ResourceManager(0, 2)
        
        self.last_state = self._get_state()
        return self.last_state
    
    def _get_state(self) -> Dict[str, Any]:
        patients_with_trends = []
        for p, hist in zip(self.patients, self.histories):
            patient_dict = p.__dict__.copy()
            patient_dict['trends'] = hist.get_all_trends()
            patient_dict['alert_trigger'] = hist.get_alert_trigger()
            patients_with_trends.append(patient_dict)
        
        return {
            "patients": patients_with_trends,
            "global": {
                "available_doctors": self.resource_manager.available_doctors,
                "icu_beds": self.resource_manager.available_icu_beds,
                "emergency_level": sum(p.critical_flag for p in self.patients),
                "total_doctors": self.resource_manager.total_doctors,
                "total_icu_beds": self.resource_manager.total_icu_beds
            },
            "step": self.current_step,
            "episode_id": self.episode_id,
            "task_level": self.task_level   # Added for agent to adapt behavior
        }
    
    def step(self, action: Dict[str, Any]) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        action_type = Action(action["action"])
        patient_id = action.get("patient_id", 0)
        if self.task_level == "easy":
            patient_id = 0
        
        patient = self.patients[patient_id]
        history = self.histories[patient_id]
        state_before = self._get_state()
        
        pre_hr = patient.heart_rate
        pre_bp_sys = patient.blood_pressure_systolic
        pre_o2 = patient.oxygen_level
        
        # Apply action
        if action_type == Action.SEND_REMINDER:
            patient.medication_adherence = min(1.0, patient.medication_adherence + 0.2)
        elif action_type == Action.RECOMMEND_REST:
            patient.activity_level = max(1, patient.activity_level - 2)
            patient.heart_rate = max(60, patient.heart_rate - 5)
        elif action_type == Action.ALLOCATE_DOCTOR:
            if self.resource_manager.allocate_doctor(patient_id, priority=1 if patient.critical_flag else 0):
                patient.heart_rate = max(60, patient.heart_rate - 10)
                patient.oxygen_level = min(100, patient.oxygen_level + 5)
                patient.critical_flag = False
        elif action_type == Action.ASSIGN_ICU_BED:
            if self.resource_manager.allocate_icu(patient_id):
                patient.oxygen_level = min(100, patient.oxygen_level + 10)
                patient.critical_flag = False
        # ALERT_CAREGIVER and DO_NOTHING have no direct effect
        
        # Natural drift
        patient.heart_rate += random.randint(-3, 3)
        patient.blood_pressure_systolic += random.randint(-5, 5)
        patient.blood_pressure_diastolic += random.randint(-3, 3)
        patient.oxygen_level += random.randint(-1, 1)
        
        # Clamp
        patient.heart_rate = max(50, min(140, patient.heart_rate))
        patient.blood_pressure_systolic = max(90, min(180, patient.blood_pressure_systolic))
        patient.blood_pressure_diastolic = max(60, min(110, patient.blood_pressure_diastolic))
        patient.oxygen_level = max(70, min(100, patient.oxygen_level))
        
        # Random events
        if random.random() < 0.1:
            if random.random() < 0.5:
                patient.heart_rate += 20
                patient.critical_flag = True
            else:
                patient.medication_adherence = max(0.0, patient.medication_adherence - 0.3)
        
        # Critical condition
        if (patient.heart_rate > 130 or patient.heart_rate < 55 or
            patient.blood_pressure_systolic > 170 or patient.oxygen_level < 85):
            patient.critical_flag = True
        
        # Add to history
        history.add(patient.heart_rate, patient.blood_pressure_systolic,
                    patient.blood_pressure_diastolic, patient.oxygen_level,
                    patient.medication_adherence, self.current_step)
        
        # Reward calculation (optimized)
        reward = self._compute_reward(patient, pre_hr, pre_bp_sys, pre_o2)
        done = self.current_step >= self.max_steps or patient.death_flag
        
        trigger = history.get_alert_trigger()
        if patient.critical_flag and not trigger:
            trigger = "vitals entered critical zone"
        explanation = f"{action_type.value.replace('_',' ')} for patient {patient_id}: {trigger if trigger else 'routine monitoring'}"
        
        state_after = self._get_state()
        self.event_store.log_event(
            step=self.current_step,
            patient_id=patient_id,
            action=action_type.value,
            explanation=explanation,
            state_before=state_before,
            state_after=state_after,
            reward=reward,
            episode_id=self.episode_id
        )
        
        self.current_step += 1
        self.last_state = state_after
        info = {"explanation": explanation, "action": action_type.value, "patient_id": patient_id}
        return state_after, reward, done, info
    
    def _compute_reward(self, patient, pre_hr, pre_bp_sys, pre_o2) -> float:
        if patient.death_flag:
            return -2.0
        reward = 0.0
        if patient.critical_flag:
            reward -= 1.0
        
        # Stabilization bonus
        if (60 <= patient.heart_rate <= 100 and
            100 <= patient.blood_pressure_systolic <= 140 and
            patient.oxygen_level >= 95):
            reward += 1.0
        
        # Correct prioritization (critical and acted upon)
        if patient.critical_flag and reward < 0:
            reward += 0.5
        
        # Early detection / prevention bonus
        if pre_hr < 100 and patient.heart_rate > 120:
            reward += 0.3
        
        # Prevention bonus: kept stable when was trending bad (simplified)
        if not patient.critical_flag and pre_o2 < 90 and patient.oxygen_level >= 90:
            reward += 0.4
        
        # Normalize to [0,1]
        reward = max(0.0, min(1.0, (reward + 1) / 2))
        return reward