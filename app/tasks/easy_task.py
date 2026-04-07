from ..env.healthcare_env import HealthcareEnvironment
from ..storage.event_store import EventStore

class EasyTask:
    def __init__(self, event_store=None):
        self.event_store = event_store or EventStore()
        self.env = HealthcareEnvironment(num_patients=1, task_level="easy", event_store=self.event_store)
        self.max_steps = 50
    
    def evaluate(self, agent_fn):
        state = self.env.reset()
        total_reward = 0.0
        for step in range(self.max_steps):
            action = agent_fn(state)
            next_state, reward, done, _ = self.env.step(action)
            total_reward += reward
            state = next_state
            if done:
                break
        survival = 1.0 if not self.env.patients[0].death_flag else 0.0
        reward_score = max(0.0, min(1.0, total_reward / self.max_steps))
        score = survival * 0.5 + reward_score * 0.5
        return {"score": score, "survival_rate": survival}