from collections import deque
import numpy as np
from typing import Dict

class PatientHistory:
    def __init__(self, patient_id: int, maxlen: int = 20):
        self.patient_id = patient_id
        self.maxlen = maxlen
        self.heart_rate = deque(maxlen=maxlen)
        self.bp_systolic = deque(maxlen=maxlen)
        self.bp_diastolic = deque(maxlen=maxlen)
        self.oxygen = deque(maxlen=maxlen)
        self.adherence = deque(maxlen=maxlen)
        self.steps = deque(maxlen=maxlen)
    
    def add(self, hr: int, bp_sys: int, bp_dia: int, o2: int, adh: float, step: int):
        self.heart_rate.append(hr)
        self.bp_systolic.append(bp_sys)
        self.bp_diastolic.append(bp_dia)
        self.oxygen.append(o2)
        self.adherence.append(adh)
        self.steps.append(step)
    
    def get_trend(self, metric: str) -> float:
        values = getattr(self, metric)
        if len(values) < 2:
            return 0.0
        x = np.arange(len(values))
        slope = np.polyfit(x, list(values), 1)[0]
        return slope
    
    def get_all_trends(self) -> Dict[str, float]:
        return {
            'hr_trend': self.get_trend('heart_rate'),
            'bp_sys_trend': self.get_trend('bp_systolic'),
            'bp_dia_trend': self.get_trend('bp_diastolic'),
            'oxygen_trend': self.get_trend('oxygen'),
            'adherence_trend': self.get_trend('adherence'),
        }
    
    def get_alert_trigger(self) -> str:
        trends = self.get_all_trends()
        alerts = []
        if trends['hr_trend'] > 3:
            alerts.append(f"heart rate increasing rapidly ({trends['hr_trend']:.1f} bpm/step)")
        if trends['bp_sys_trend'] > 5:
            alerts.append(f"systolic BP rising ({trends['bp_sys_trend']:.1f} mmHg/step)")
        if trends['oxygen_trend'] < -2:
            alerts.append(f"oxygen dropping ({trends['oxygen_trend']:.1f}%/step)")
        if trends['adherence_trend'] < -0.1:
            alerts.append(f"medication adherence declining")
        return "; ".join(alerts) if alerts else "stable trends"