from .base import BaseAgent

class SizeAgent(BaseAgent):
    def prioritize(self, task):
        if task.size <= 0:
            return float("inf")
        return 1.0 / task.size * 1_000_000
