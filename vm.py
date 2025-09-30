class VM:
    def __init__(self, id):
        self.id = id
        self.cpu_usage = 0
        self.memory_usage = 0
        self.bandwidth_usage = 0
        self.task_queue = []

    def execute_task(self, task):
        self.cpu_usage += task.size
        self.memory_usage += task.size
        self.bandwidth_usage += task.size
        self.task_queue.append(task)

    def get_state(self):
        return [self.cpu_usage, self.memory_usage, self.bandwidth_usage]
