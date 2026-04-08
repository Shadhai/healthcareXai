import os
import joblib
import numpy as np
from typing import Dict, Any

class HybridAgent:
    def __init__(self, model_path: str = "models_saved/rf_model.pkl"):
        self.model_path = model_path
        self.model = None
        if os.path.exists(model_path):
            try:
                self.model = joblib.load(model_path)
            except Exception:
                self.model = None
    
    def get_action(self, state: Dict[str, Any]) -> Dict[str, Any]:
        task_level = state.get("task_level", "hard")
        
        # ========== 1. CRITICAL PATIENTS – HIGHEST PRIORITY ==========
        critical_patients = [p for p in state["patients"] if p.get("critical_flag", False)]
        if critical_patients:
            # Sort by urgency: lowest oxygen, then highest heart rate
            urgent = sorted(critical_patients, key=lambda p: (p["oxygen_level"], -p["heart_rate"]))
            patient = urgent[0]
            if state["global"]["available_doctors"] > 0:
                return {
                    "action": "allocate_doctor",
                    "patient_id": patient["id"],
                    "explanation": f"🚨 CRITICAL: Patient {patient['id']} – O₂={patient['oxygen_level']}%, HR={patient['heart_rate']}. Doctor allocated."
                }
            elif state["global"]["icu_beds"] > 0:
                return {
                    "action": "assign_icu_bed",
                    "patient_id": patient["id"],
                    "explanation": f"🚨 CRITICAL: Patient {patient['id']} – No doctors, ICU bed assigned."
                }
            else:
                return {
                    "action": "alert_caregiver",
                    "patient_id": patient["id"],
                    "explanation": f"🚨 CRITICAL: Patient {patient['id']} – No resources. Emergency alert."
                }
        
        # ========== 2. EASY TASK (single patient, no critical) ==========
        if task_level == "easy":
            patient = state["patients"][0]
            if patient["medication_adherence"] < 0.6:
                return {"action": "send_reminder", "patient_id": 0, "explanation": f"Low adherence ({patient['medication_adherence']:.2f})"}
            if patient["activity_level"] > 3 and patient["heart_rate"] > 95:
                return {"action": "recommend_rest", "patient_id": 0, "explanation": "Over-exertion"}
            return {"action": "do_nothing", "patient_id": 0, "explanation": "All vitals stable"}
        
        # ========== 3. MEDIUM TASK: Borderline vitals ==========
        if task_level == "medium":
            for p in state["patients"]:
                if p["heart_rate"] > 110 or p["oxygen_level"] < 92:
                    if state["global"]["available_doctors"] > 0:
                        return {
                            "action": "allocate_doctor",
                            "patient_id": p["id"],
                            "explanation": f"Borderline: HR={p['heart_rate']}, O₂={p['oxygen_level']}% – preventive care"
                        }
        
        # ========== 4. HARD TASK: Preventive trends (only if at least 1 doctor free) ==========
        if task_level == "hard" and state["global"]["available_doctors"] > 1:
            for p in state["patients"]:
                trends = p.get("trends", {})
                if trends.get("oxygen_trend", 0) < -2.0 and p["oxygen_level"] < 91:
                    return {
                        "action": "allocate_doctor",
                        "patient_id": p["id"],
                        "explanation": f"Preventive: O₂ dropping ({trends['oxygen_trend']:.1f}%/step) – doctor allocated"
                    }
                if trends.get("bp_sys_trend", 0) > 6 and p["blood_pressure_systolic"] > 150:
                    return {
                        "action": "allocate_doctor",
                        "patient_id": p["id"],
                        "explanation": f"Preventive: BP surging ({trends['bp_sys_trend']:.1f} mmHg/step) – doctor allocated"
                    }
        
        # ========== 5. NON‑CRITICAL MAINTENANCE ==========
        for p in state["patients"]:
            if p["medication_adherence"] < 0.5:
                return {"action": "send_reminder", "patient_id": p["id"], "explanation": f"Low adherence ({p['medication_adherence']:.2f})"}
            if p["activity_level"] > 4 and p["heart_rate"] > 100:
                return {"action": "recommend_rest", "patient_id": p["id"], "explanation": "Over-exertion"}
        
        # ========== 6. ML FALLBACK ==========
        if self.model:
            features = self._extract_features(state)
            pred = self.model.predict([features])[0]
            action_map = ["do_nothing", "send_reminder", "recommend_rest", "alert_caregiver", "allocate_doctor", "assign_icu_bed"]
            return {"action": action_map[pred], "patient_id": 0, "explanation": "ML recommendation"}
        
        # ========== 7. DEFAULT ==========
        return {"action": "do_nothing", "patient_id": 0, "explanation": "All vitals stable. No action needed."}
    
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