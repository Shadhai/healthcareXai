from ..env.healthcare_env import HealthcareEnvironment
from ..storage.event_store import EventStore

class MediumTask:
    def __init__(self, event_store=None):
        self.event_store = event_store or EventStore()
        self.env = HealthcareEnvironment(num_patients=2, task_level="medium", event_store=self.event_store)
        self.max_steps = 75
    
    def evaluate(self, agent_fn):
        state = self.env.reset()
        total_reward = 0.0
        correct_actions = 0
        steps = 0
        for step in range(self.max_steps):
            action = agent_fn(state)
            next_state, reward, done, _ = self.env.step(action)
            total_reward += reward
            steps += 1
            patient_id = action.get("patient_id", 0)
            if patient_id < len(self.env.patients):
                patient = self.env.patients[patient_id]
                if patient.critical_flag and action["action"] in ["allocate_doctor", "assign_icu_bed"]:
                    correct_actions += 1
                elif not patient.critical_flag and action["action"] in ["do_nothing", "send_reminder", "recommend_rest"]:
                    correct_actions += 1
            state = next_state
            if done:
                break
        
        survival_rate = sum(1 for p in self.env.patients if not p.death_flag) / len(self.env.patients)
        action_score = correct_actions / steps if steps > 0 else 0.5
        reward_score = max(0.0, min(1.0, total_reward / self.max_steps))
        score = survival_rate * 0.4 + reward_score * 0.3 + action_score * 0.3
        return {"score": score, "survival_rate": survival_rate, "correct_actions": action_score}