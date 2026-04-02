import copy

import torch
import torch.nn as nn
import torch.optim as optim


class MultiEnvRLAgent:
    def __init__(
        self,
        input_size,
        output_size,
        num_envs,
        lr=0.001,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_end=0.01,
        epsilon_decay=0.9999,
        memory_size=20000,
        batch_size=64,
        target_update_freq=1000,
        train_interval=256,
        gradient_updates=1,
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.input_size = input_size
        self.output_size = output_size
        self.num_envs = num_envs
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.train_interval = train_interval
        self.gradient_updates = gradient_updates
        self.learn_step = 0
        self.env_steps_since_train = 0

        self.model = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, output_size),
        ).to(self.device)

        self.target_model = copy.deepcopy(self.model).to(self.device)

        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.loss_fn = nn.MSELoss()

        self.memory_size = memory_size
        self.memory_pos = 0
        self.memory_count = 0
        self.memory_states = torch.empty(
            (memory_size, input_size), dtype=torch.float32, device=self.device
        )
        self.memory_actions = torch.empty(memory_size, dtype=torch.long, device=self.device)
        self.memory_rewards = torch.empty(memory_size, dtype=torch.float32, device=self.device)
        self.memory_next_states = torch.empty(
            (memory_size, input_size), dtype=torch.float32, device=self.device
        )
        self.memory_dones = torch.empty(memory_size, dtype=torch.float32, device=self.device)

        self.last_states = torch.zeros(
            (num_envs, input_size), dtype=torch.float32, device=self.device
        )
        self.last_actions = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.last_valid = torch.zeros(num_envs, dtype=torch.bool, device=self.device)

        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay

    # ---------------- ACTION ----------------
    def act_batch(self, states, epsilon=None, forced_actions=None):
        states_t = torch.as_tensor(states, dtype=torch.float32, device=self.device)
        eps = self.epsilon if epsilon is None else epsilon

        with torch.no_grad():
            greedy_actions = torch.argmax(self.model(states_t), dim=1)

        random_actions = torch.randint(
            self.output_size, (states_t.shape[0],), device=self.device
        )
        explore_mask = torch.rand(states_t.shape[0], device=self.device) < eps
        actions = torch.where(explore_mask, random_actions, greedy_actions)

        if forced_actions is not None:
            forced_mask = torch.tensor(
                [action is not None for action in forced_actions],
                dtype=torch.bool,
                device=self.device,
            )
            if forced_mask.any():
                forced_values = torch.tensor(
                    [0 if action is None else action for action in forced_actions],
                    dtype=torch.long,
                    device=self.device,
                )
                actions = torch.where(forced_mask, forced_values, actions)

        return actions.tolist()

    # ---------------- MEMORY ----------------
    def remember_batch(self, states, actions, rewards, next_states, dones):
        count = states.shape[0]
        if count == 0:
            return

        if count >= self.memory_size:
            states = states[-self.memory_size :]
            actions = actions[-self.memory_size :]
            rewards = rewards[-self.memory_size :]
            next_states = next_states[-self.memory_size :]
            dones = dones[-self.memory_size :]
            count = self.memory_size

        start = self.memory_pos
        end = start + count

        if end <= self.memory_size:
            self.memory_states[start:end] = states
            self.memory_actions[start:end] = actions
            self.memory_rewards[start:end] = rewards
            self.memory_next_states[start:end] = next_states
            self.memory_dones[start:end] = dones
        else:
            first_chunk = self.memory_size - start
            second_chunk = count - first_chunk

            self.memory_states[start:] = states[:first_chunk]
            self.memory_actions[start:] = actions[:first_chunk]
            self.memory_rewards[start:] = rewards[:first_chunk]
            self.memory_next_states[start:] = next_states[:first_chunk]
            self.memory_dones[start:] = dones[:first_chunk]

            self.memory_states[:second_chunk] = states[first_chunk:]
            self.memory_actions[:second_chunk] = actions[first_chunk:]
            self.memory_rewards[:second_chunk] = rewards[first_chunk:]
            self.memory_next_states[:second_chunk] = next_states[first_chunk:]
            self.memory_dones[:second_chunk] = dones[first_chunk:]

        self.memory_pos = (self.memory_pos + count) % self.memory_size
        self.memory_count = min(self.memory_count + count, self.memory_size)

    # ---------------- TRAIN ----------------
    def replay(self):
        if self.memory_count < self.batch_size:
            return

        indices = torch.randint(self.memory_count, (self.batch_size,), device=self.device)
        states_t = self.memory_states[indices]
        next_states_t = self.memory_next_states[indices]
        actions_t = self.memory_actions[indices].unsqueeze(1)
        rewards_t = self.memory_rewards[indices].unsqueeze(1)
        dones_t = self.memory_dones[indices].unsqueeze(1)

        current_q = self.model(states_t).gather(1, actions_t)

        with torch.no_grad():
            next_q = self.target_model(next_states_t).max(dim=1, keepdim=True)[0]
            target_q = rewards_t + self.gamma * next_q * (1 - dones_t)

        loss = self.loss_fn(current_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.learn_step += 1
        if self.learn_step % self.target_update_freq == 0:
            self.target_model.load_state_dict(self.model.state_dict())

    # ---------------- STEP ----------------
    def step(self, states, rewards, terminateds, truncateds, epsilon=None, forced_actions=None):
        states_t = torch.as_tensor(states, dtype=torch.float32, device=self.device)
        rewards_t = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)
        terminateds_t = torch.as_tensor(terminateds, dtype=torch.bool, device=self.device)
        truncateds_t = torch.as_tensor(truncateds, dtype=torch.bool, device=self.device)
        dones_t = terminateds_t | truncateds_t

        if self.last_valid.any():
            valid_idx = self.last_valid.nonzero(as_tuple=True)[0]
            self.remember_batch(
                self.last_states[valid_idx],
                self.last_actions[valid_idx],
                rewards_t[valid_idx],
                states_t[valid_idx],
                dones_t[valid_idx].float(),
            )
            self.env_steps_since_train += int(valid_idx.numel())

        if self.env_steps_since_train >= self.train_interval:
            for _ in range(self.gradient_updates):
                self.replay()
            self.env_steps_since_train = 0

        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

        actions = self.act_batch(states_t, epsilon, forced_actions)
        actions_t = torch.as_tensor(actions, dtype=torch.long, device=self.device)

        self.last_states.copy_(states_t)
        self.last_actions.copy_(actions_t)
        self.last_valid.copy_(~dones_t)

        return actions
