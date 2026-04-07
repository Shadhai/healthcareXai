import os
import joblib
import numpy as np
from typing import Dict, Any

class HybridAgent:
    def __init__(self, model_path: str = "models_saved/rf_model.pkl"):
        self.model_path = model_path
        self.model = None
        if os.path.exists(model_path):
            self.model = joblib.load(model_path)
    
    def get_action(self, state: Dict[str, Any]) -> Dict[str, Any]:
        task_level = state.get("task_level", "hard")
        
        # ========== EASY TASK ==========
        if task_level == "easy":
            patient = state["patients"][0]
            if patient["medication_adherence"] < 0.6:
                return {"action": "send_reminder", "patient_id": 0, "explanation": f"Low adherence ({patient['medication_adherence']:.2f})"}
            if patient["activity_level"] > 3 and patient["heart_rate"] > 95:
                return {"action": "recommend_rest", "patient_id": 0, "explanation": "Over-exertion"}
            if patient["critical_flag"]:
                if state["global"]["available_doctors"] > 0:
                    return {"action": "allocate_doctor", "patient_id": 0, "explanation": "Critical patient"}
            return {"action": "do_nothing", "patient_id": 0, "explanation": "Stable"}
        
        # ========== HARD TASK: CONSERVATIVE PREVENTION ==========
        if task_level == "hard":
            # Keep at least 1 doctor for real emergencies
            if state["global"]["available_doctors"] > 1:
                for p in state["patients"]:
                    if p.get("critical_flag", False):
                        continue
                    trends = p.get("trends", {})
                    # Severe oxygen drop AND already low
                    if trends.get("oxygen_trend", 0) < -2.0 and p["oxygen_level"] < 90:
                        return {"action": "allocate_doctor", "patient_id": p["id"],
                                "explanation": f"Preventive: severe oxygen drop ({trends['oxygen_trend']:.1f}%/step)"}
                    # BP surge AND hypertensive
                    if trends.get("bp_sys_trend", 0) > 6 and p["blood_pressure_systolic"] > 150:
                        return {"action": "allocate_doctor", "patient_id": p["id"],
                                "explanation": f"Preventive: BP surge ({trends['bp_sys_trend']:.1f} mmHg/step)"}
                    # Very low oxygen – use ICU if available
                    if p["oxygen_level"] < 88 and state["global"]["icu_beds"] > 0:
                        return {"action": "assign_icu_bed", "patient_id": p["id"],
                                "explanation": f"Low oxygen ({p['oxygen_level']}%) – ICU needed"}
        
        # ========== CRITICAL PATIENTS (all tasks) ==========
        critical_patients = [p for p in state["patients"] if p.get("critical_flag", False)]
        if critical_patients:
            urgent = sorted(critical_patients, key=lambda p: (p["oxygen_level"], -p["blood_pressure_systolic"]))
            patient = urgent[0]
            if state["global"]["available_doctors"] > 0:
                return {"action": "allocate_doctor", "patient_id": patient["id"], 
                        "explanation": f"Critical patient {patient['id']} (O2={patient['oxygen_level']}%)"}
            elif state["global"]["icu_beds"] > 0:
                return {"action": "assign_icu_bed", "patient_id": patient["id"],
                        "explanation": f"ICU for critical patient {patient['id']}"}
            else:
                return {"action": "alert_caregiver", "patient_id": patient["id"],
                        "explanation": "Emergency, no resources"}
        
        # ========== MEDIUM TASK BORDERLINE ==========
        if task_level == "medium":
            for p in state["patients"]:
                if p["heart_rate"] > 110 or p["oxygen_level"] < 92:
                    if state["global"]["available_doctors"] > 0:
                        return {"action": "allocate_doctor", "patient_id": p["id"], 
                                "explanation": "Borderline vitals"}
        
        # ========== LOW ADHERENCE & OVER-EXERTION ==========
        for p in state["patients"]:
            if p["medication_adherence"] < 0.5:
                return {"action": "send_reminder", "patient_id": p["id"], 
                        "explanation": f"Low adherence ({p['medication_adherence']:.2f})"}
            if p["activity_level"] > 4 and p["heart_rate"] > 100:
                return {"action": "recommend_rest", "patient_id": p["id"], 
                        "explanation": "Over-exertion"}
        
        # ========== ML MODEL ==========
        if self.model:
            features = self._extract_features(state)
            pred = self.model.predict([features])[0]
            action_map = ["do_nothing", "send_reminder", "recommend_rest", "alert_caregiver", "allocate_doctor", "assign_icu_bed"]
            return {"action": action_map[pred], "patient_id": 0, "explanation": "ML recommendation"}
        
        return {"action": "do_nothing", "patient_id": 0, "explanation": "All vitals stable"}
    
    def _extract_features(self, state):
        task_level = state.get("task_level", "hard")
        target_patients = 4
        features = []
        patients = state["patients"]
        for i in range(target_patients):
            if i < len(patients):
                p = patients[i]
                features.extend([
                    p["heart_rate"], p["blood_pressure_systolic"], p["blood_pressure_diastolic"],
                    p["oxygen_level"], p["activity_level"], p["medication_adherence"],
                    1 if p["critical_flag"] else 0
                ])
            else:
                if task_level == "easy":
                    features.extend([72, 110, 70, 99, 2, 0.95, 0])
                else:
                    features.extend([78, 118, 78, 98, 2, 0.9, 0])
        features.append(state["global"]["available_doctors"])
        features.append(state["global"]["icu_beds"])
        return np.array(features)