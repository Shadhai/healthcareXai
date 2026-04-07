from ..env.healthcare_env import HealthcareEnvironment
from ..storage.event_store import EventStore

class HardTask:
    def __init__(self, event_store=None, num_patients=4):
        self.event_store = event_store or EventStore()
        self.env = HealthcareEnvironment(num_patients=num_patients, task_level="hard", event_store=self.event_store)
        self.max_steps = 150  # increased from 100
    
    def evaluate(self, agent_fn):
        state = self.env.reset()
        total_reward = 0.0
        critical_start_step = {}
        resolution_times = []
        
        for step in range(self.max_steps):
            action = agent_fn(state)
            next_state, reward, done, _ = self.env.step(action)
            total_reward += reward
            
            # Track when patients become critical and when they resolve
            for p in self.env.patients:
                if p.critical_flag and p.id not in critical_start_step:
                    critical_start_step[p.id] = step
                elif not p.critical_flag and p.id in critical_start_step:
                    resolution_times.append(step - critical_start_step[p.id])
                    del critical_start_step[p.id]
            
            state = next_state
            if done:
                break
        
        survival_rate = sum(1 for p in self.env.patients if not p.death_flag) / self.env.num_patients
        avg_resolution = sum(resolution_times) / len(resolution_times) if resolution_times else 5
        response_score = max(0, 1 - avg_resolution / 20)  # 20 steps = 0
        reward_score = max(0.0, min(1.0, total_reward / self.max_steps))
        score = survival_rate * 0.5 + reward_score * 0.3 + response_score * 0.2
        return {"score": score, "survival_rate": survival_rate, "response_time_score": response_score}