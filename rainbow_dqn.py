import random
from collections import deque
import torch
import torch.nn as nn
import torch.optim as optim

class RainbowDQNAgent:
    """
    A simple DQN agent consistent with your original script.
    """
    def __init__(self, state_size, action_size, epsilon_decay=0.995):
        self.state_size = state_size
        self.action_size = action_size
        self.model = self._build_model()
        self.optimizer = optim.Adam(self.model.parameters())
        self.memory = deque(maxlen=2000)
        self.gamma = 0.95
        self.epsilon = 1.0
        self.epsilon_min = 0.01
        self.epsilon_decay = epsilon_decay

    def _build_model(self):
        return nn.Sequential(
            nn.Linear(self.state_size, 24),
            nn.ReLU(),
            nn.Linear(24, 24),
            nn.ReLU(),
            nn.Linear(24, self.action_size)
        )

    def act(self, state):
        if random.random() < self.epsilon:
            return random.randint(0, self.action_size - 1)
        with torch.no_grad():
            q_values = self.model(torch.tensor(state, dtype=torch.float32).unsqueeze(0))
            _, act = q_values.max(dim=1)
            return act.item()

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def replay(self, batch_size=32):
        if len(self.memory) < batch_size:
            return
        minibatch = random.sample(self.memory, batch_size)
        criterion = nn.MSELoss()
        for state, action, reward, next_state, done in minibatch:
            state_t = torch.tensor(state, dtype=torch.float32)
            next_t = torch.tensor(next_state, dtype=torch.float32)
            target = reward
            if not done:
                with torch.no_grad():
                    target = reward + self.gamma * torch.max(self.model(next_t))
            q_vals = self.model(state_t)
            target_f = q_vals.clone().detach()
            target_f[action] = target
            loss = criterion(q_vals, target_f)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
