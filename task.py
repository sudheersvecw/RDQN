class Task:
    def __init__(self, id, size):
        self.id = id
        self.size = size
        self.priority = None

    def __repr__(self):
        return f"Task(id={self.id}, size={self.size}, priority={self.priority})"
