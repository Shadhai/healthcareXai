from ..tasks.easy_task import EasyTask
from ..tasks.medium_task import MediumTask
from ..tasks.hard_task import HardTask

class HealthcareGrader:
    def __init__(self):
        self.tasks = {
            "easy": EasyTask(),
            "medium": MediumTask(),
            "hard": HardTask(num_patients=4)
        }
        self.weights = {"easy": 0.2, "medium": 0.3, "hard": 0.5}
    
    def evaluate(self, agent_fn):
        results = {}
        for name, task in self.tasks.items():
            print(f"\n📊 Evaluating {name.upper()} task...")
            res = task.evaluate(agent_fn)
            results[name] = res
            print(f"✅ {name} score: {res['score']:.3f}")
        final_score = sum(self.weights[name] * results[name]["score"] for name in results)
        grade = self._get_grade(final_score)
        return {"final_score": final_score, "task_results": results, "grade": grade}
    
    def _get_grade(self, score):
        if score >= 0.9: return "A+ (Excellent)"
        if score >= 0.8: return "A (Great)"
        if score >= 0.7: return "B (Good)"
        if score >= 0.6: return "C (Satisfactory)"
        return "D (Needs Improvement)"