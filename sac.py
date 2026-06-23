"""
sac.py
======
SAC agent : reproduction of https://github.com/denisyarats/pytorch_sac

Uses target networks and the clipped double-Q trick.
Hyperparameters match the paper defaults (Table 1 in the CrossQ paper for the
SAC column): hidden_dim=256, critic_tau=0.005, adam_beta1=0.9, UTD=1,
policy_delay=1.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import (
    mlp,
    weight_init,
    soft_update_params,
    DiagGaussianActor,
)


# SAC Critic

class DoubleQCritic(nn.Module):
    def __init__(self, obs_dim, action_dim, hidden_dim, hidden_depth):
        super().__init__()
        self.Q1 = mlp(obs_dim + action_dim, hidden_dim, 1, hidden_depth)
        self.Q2 = mlp(obs_dim + action_dim, hidden_dim, 1, hidden_depth)
        self.apply(weight_init)

    def forward(self, obs, action):
        assert obs.size(0) == action.size(0)
        obs_action = torch.cat([obs, action], dim=-1)
        q1 = self.Q1(obs_action)
        q2 = self.Q2(obs_action)
        return q1, q2


# SAC Agent

class SACAgent:
    """
    Hyperparameters (SAC column, Table 1):
        - Discount Factor (discount): 0.99
        - Learning Rate (lr): 1e-3
        - Batch Size (batch_size): 256
        - Critic Width (hidden_dim): 256
        - Target Update Rate (critic_tau): 0.005
        - Adam Betas (betas): (0.9, 0.999)
        - Policy Delay (actor_update_frequency): 1
    """

    ALGO_NAME = "SAC"

    def __init__(
            self,
            obs_dim,
            action_dim,
            action_range,
            device,
            hidden_dim=256,
            hidden_depth=2,
            log_std_bounds=(-5, 2),
            discount=0.99,
            init_temperature=0.1,
            alpha_lr=1e-3,
            alpha_betas=(0.9, 0.999),
            actor_lr=1e-3,
            actor_betas=(0.9, 0.999),
            actor_update_frequency=1,
            critic_lr=1e-3,
            critic_betas=(0.9, 0.999),
            critic_tau=0.005,
            critic_target_update_frequency=1,
            batch_size=256,
            learnable_temperature=True,
    ):
        self.action_range = action_range
        self.device = device
        self.discount = discount
        self.critic_tau = critic_tau
        self.actor_update_frequency = actor_update_frequency
        self.critic_target_update_frequency = critic_target_update_frequency
        self.batch_size = batch_size
        self.learnable_temperature = learnable_temperature

        self.actor = DiagGaussianActor(
            obs_dim, action_dim, hidden_dim, hidden_depth, log_std_bounds
        ).to(device)

        self.critic = DoubleQCritic(
            obs_dim, action_dim, hidden_dim, hidden_depth
        ).to(device)

        self.critic_target = DoubleQCritic(
            obs_dim, action_dim, hidden_dim, hidden_depth
        ).to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())

        self.log_alpha = torch.tensor(np.log(init_temperature),
                                      dtype=torch.float32, device=device)
        self.log_alpha.requires_grad = True
        self.target_entropy = -action_dim

        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=actor_lr, betas=actor_betas
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(), lr=critic_lr, betas=critic_betas
        )
        self.log_alpha_optimizer = torch.optim.Adam(
            [self.log_alpha], lr=alpha_lr, betas=alpha_betas
        )

        self.train()
        self.critic_target.train()

    def train(self, training=True):
        self.training = training
        self.actor.train(training)
        self.critic.train(training)

    @property
    def alpha(self):
        return self.log_alpha.exp()

    def act(self, obs, sample=False):
        obs = torch.FloatTensor(obs).to(self.device)
        obs = obs.unsqueeze(0)
        dist = self.actor(obs)
        action = dist.sample() if sample else dist.mean
        action = action.clamp(*self.action_range)
        assert action.ndim == 2 and action.shape[0] == 1
        return action[0].detach().cpu().numpy()

    def update_critic(self, obs, action, reward, next_obs, not_done, step):
        with torch.no_grad():
            dist = self.actor(next_obs)
            next_action = dist.rsample()
            log_prob = dist.log_prob(next_action).sum(-1, keepdim=True)
            target_Q1, target_Q2 = self.critic_target(next_obs, next_action)
            target_V = torch.min(target_Q1, target_Q2) - self.alpha.detach() * log_prob
            target_Q = reward + (not_done * self.discount * target_V)

        current_Q1, current_Q2 = self.critic(obs, action)
        critic_loss = F.mse_loss(current_Q1, target_Q) + F.mse_loss(current_Q2, target_Q)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        return critic_loss.item()

    def update_actor_and_alpha(self, obs, step):
        dist = self.actor(obs)
        action = dist.rsample()
        log_prob = dist.log_prob(action).sum(-1, keepdim=True)
        actor_Q1, actor_Q2 = self.critic(obs, action)
        actor_Q = torch.min(actor_Q1, actor_Q2)

        actor_loss = (self.alpha.detach() * log_prob - actor_Q).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        if self.learnable_temperature:
            self.log_alpha_optimizer.zero_grad()
            alpha_loss = (self.alpha * (-log_prob - self.target_entropy).detach()).mean()
            alpha_loss.backward()
            self.log_alpha_optimizer.step()

        return actor_loss.item(), self.alpha.item()

    def update(self, replay_buffer, step):
        obs, action, reward, next_obs, not_done, not_done_no_max = replay_buffer.sample(
            self.batch_size
        )

        critic_loss = self.update_critic(
            obs, action, reward, next_obs, not_done_no_max, step
        )

        actor_loss, alpha_val = None, self.alpha.item()
        if step % self.actor_update_frequency == 0:
            actor_loss, alpha_val = self.update_actor_and_alpha(obs, step)

        if step % self.critic_target_update_frequency == 0:
            soft_update_params(self.critic, self.critic_target, self.critic_tau)

        return {
            "critic_loss": critic_loss,
            "actor_loss": actor_loss,
            "alpha": alpha_val,
        }
