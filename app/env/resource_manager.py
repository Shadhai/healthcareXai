import heapq
from typing import Dict

class ResourceManager:
    def __init__(self, total_doctors: int, total_icu_beds: int):
        self.total_doctors = total_doctors
        self.total_icu_beds = total_icu_beds
        self.allocated_doctors: Dict[int, int] = {}
        self.allocated_icu: set = set()
        self.waiting_queue: list = []
    
    def allocate_doctor(self, patient_id: int, priority: int = 0) -> bool:
        if len(self.allocated_doctors) < self.total_doctors:
            doctor_id = len(self.allocated_doctors)
            self.allocated_doctors[patient_id] = doctor_id
            return True
        heapq.heappush(self.waiting_queue, (-priority, patient_id))
        return False
    
    def release_doctor(self, patient_id: int) -> bool:
        if patient_id in self.allocated_doctors:
            del self.allocated_doctors[patient_id]
            if self.waiting_queue:
                neg_priority, next_patient = heapq.heappop(self.waiting_queue)
                self.allocate_doctor(next_patient, -neg_priority)
            return True
        return False
    
    def allocate_icu(self, patient_id: int) -> bool:
        if len(self.allocated_icu) < self.total_icu_beds:
            self.allocated_icu.add(patient_id)
            return True
        return False
    
    def release_icu(self, patient_id: int) -> bool:
        if patient_id in self.allocated_icu:
            self.allocated_icu.remove(patient_id)
            return True
        return False
    
    @property
    def available_doctors(self) -> int:
        return self.total_doctors - len(self.allocated_doctors)
    
    @property
    def available_icu_beds(self) -> int:
        return self.total_icu_beds - len(self.allocated_icu)