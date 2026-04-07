
#### `inference.py` (with multiple episodes & averaging)

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app.agent.hybrid_agent import HybridAgent
from app.tasks.easy_task import EasyTask
from app.tasks.medium_task import MediumTask
from app.tasks.hard_task import HardTask
from app.storage.event_store import EventStore

def run_multiple(task, agent_fn, num_episodes=5):
    scores = []
    for ep in range(num_episodes):
        res = task.evaluate(agent_fn)
        scores.append(res["score"])
    return sum(scores) / len(scores)

def main():
    print("[START] Healthcare Monitor - Optimized Evaluation")
    agent = HybridAgent()
    event_store = EventStore("data/eval.db")
    
    def agent_fn(state):
        return agent.get_action(state)
    
    tasks = {
        "easy": EasyTask(event_store=event_store),
        "medium": MediumTask(event_store=event_store),
        "hard": HardTask(event_store=event_store, num_patients=4)
    }
    weights = {"easy": 0.2, "medium": 0.3, "hard": 0.5}
    results = {}
    
    for name, task in tasks.items():
        print(f"\n[STEP] Evaluating {name.upper()} task (5 episodes)...")
        avg_score = run_multiple(task, agent_fn, num_episodes=5)
        results[name] = {"score": avg_score}
        print(f"✅ {name} average score: {avg_score:.3f}")
    
    final_score = sum(weights[n] * results[n]["score"] for n in weights)
    print(f"\n{'='*50}")
    print(f"🏆 FINAL SCORE: {final_score:.3f}")
    grade = "A+" if final_score >= 0.9 else "A" if final_score >= 0.8 else "B" if final_score >= 0.7 else "C"
    print(f"📈 GRADE: {grade}")
    print(f"{'='*50}")
    print("[END] Evaluation complete")
    event_store.close()

if __name__ == "__main__":
    main()