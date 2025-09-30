from .base import BaseAgent

class UrgencyAgent(BaseAgent):
    def prioritize(self, task):
        if task.size <= 0:
            return float("inf")
        return 2.0 / task.size * 1_000_000
