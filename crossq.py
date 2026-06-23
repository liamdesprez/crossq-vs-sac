"""
crossq.py
=========
CrossQ agent (Bhatt et al., ICLR 2024).

Key differences from SAC:
  1. Target networks removed entirely (Section 3.1).
  2. Critic uses BatchNorm1d with a cross-batch forward pass so that
     normalization statistics cover both current and next-state batches
     (Section 3.2, Figures 2 & 3).
     PyTorch momentum 0.01 (= paper momentum 0.99).
  3. Wider critic networks: critic_hidden_dim=2048 (Section 3.3, Table 1).
     The actor stays at 256 like SAC's (Table 1 widens only the critic).
  4. Adam beta1=0.5, policy delay=3 (Table 1).
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import (
    weight_init,
    DiagGaussianActor,
)


# CrossQ Critic MLP with BatchNorm

def crossq_critic_mlp(input_dim, hidden_dim, output_dim, hidden_depth):
    """Linear -> BatchNorm1d -> ReLU per hidden layer.

    Momentum is 0.01 in the PyTorch convention (= 1 - paper_momentum, so
    paper momentum 0.99 -> PyTorch momentum 0.01).
    """
    norm = lambda dim: nn.BatchNorm1d(dim, momentum=0.01)

    if hidden_depth == 0:
        mods = [nn.Linear(input_dim, output_dim)]
    else:
        mods = [
            nn.Linear(input_dim, hidden_dim),
            norm(hidden_dim),
            nn.ReLU(inplace=True),
        ]
        for i in range(hidden_depth - 1):
            mods += [
                nn.Linear(hidden_dim, hidden_dim),
                norm(hidden_dim),
                nn.ReLU(inplace=True),
            ]
        mods.append(nn.Linear(hidden_dim, output_dim))
    return nn.Sequential(*mods)


class DoubleQCritic(nn.Module):
    """Double-Q critic with normalization layers (CrossQ, Section 3.2)."""
    def __init__(self, obs_dim, action_dim, hidden_dim, hidden_depth):
        super().__init__()
        self.Q1 = crossq_critic_mlp(obs_dim + action_dim, hidden_dim, 1,
                                    hidden_depth)
        self.Q2 = crossq_critic_mlp(obs_dim + action_dim, hidden_dim, 1,
                                    hidden_depth)
        self.apply(weight_init)

    def forward(self, obs, action):
        assert obs.size(0) == action.size(0)
        obs_action = torch.cat([obs, action], dim=-1)
        q1 = self.Q1(obs_action)
        q2 = self.Q2(obs_action)
        return q1, q2


# CrossQ Agent

class CrossQAgent:
    """
    Hyperparameters (CrossQ column, Table 1):
        - Discount Factor (discount): 0.99
        - Learning Rate (lr): 1e-3
        - Batch Size (batch_size): 256
        - Critic Width (critic_hidden_dim): 2048
        - Actor Width (actor_hidden_dim): 256
        - Target Update Rate: N/A (no target networks)
        - Adam beta1: 0.5
        - Policy Delay (actor_update_frequency): 3
    """

    ALGO_NAME = "CrossQ"

    def __init__(
            self,
            obs_dim,
            action_dim,
            action_range,
            device,
            actor_hidden_dim=256,
            critic_hidden_dim=2048,
            hidden_depth=2,
            log_std_bounds=(-5, 2),
            discount=0.99,
            init_temperature=0.1,
            alpha_lr=1e-3,
            alpha_betas=(0.5, 0.999),
            actor_lr=1e-3,
            actor_betas=(0.5, 0.999),
            actor_update_frequency=3,
            critic_lr=1e-3,
            critic_betas=(0.5, 0.999),
            batch_size=256,
            learnable_temperature=True,
    ):
        self.action_range = action_range
        self.device = device
        self.discount = discount
        self.actor_update_frequency = actor_update_frequency
        self.batch_size = batch_size
        self.learnable_temperature = learnable_temperature

        self.actor = DiagGaussianActor(
            obs_dim, action_dim, actor_hidden_dim, hidden_depth, log_std_bounds
        ).to(device)

        self.critic = DoubleQCritic(
            obs_dim, action_dim, critic_hidden_dim, hidden_depth
        ).to(device)

        # No target critic network (Section 3.1).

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
        """Cross-batch critic update (Section 3.2, Figures 2 & 3).

        Concatenates (obs, action) and (next_obs, next_action) along the batch
        dimension for a single forward pass so that normalization statistics
        are computed over the union of both distributions.  TD targets use
        stop-gradient instead of a target network.
        """
        with torch.no_grad():
            dist = self.actor(next_obs)
            next_action = dist.rsample()
            log_prob = dist.log_prob(next_action).sum(-1, keepdim=True)

        # Concatenate current and next batches (2*B)
        obs_combined = torch.cat([obs, next_obs], dim=0)
        action_combined = torch.cat([action, next_action], dim=0)

        # Single forward pass — the norm layers see the full 2*batch_size
        q1_combined, q2_combined = self.critic(obs_combined, action_combined)

        # Split back
        current_Q1, next_Q1 = torch.chunk(q1_combined, 2, dim=0)
        current_Q2, next_Q2 = torch.chunk(q2_combined, 2, dim=0)

        # TD target with stop-gradient (|q_{t+1}|_sg in Figure 3)
        next_Q = torch.min(next_Q1, next_Q2)
        target_Q = reward + not_done * self.discount * (next_Q.detach() - self.alpha.detach() * log_prob)

        critic_loss = F.mse_loss(current_Q1, target_Q) + F.mse_loss(current_Q2, target_Q)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        return critic_loss.item()

    def update_actor_and_alpha(self, obs, step):
        dist = self.actor(obs)
        action = dist.rsample()
        log_prob = dist.log_prob(action).sum(-1, keepdim=True)

        # Switch the critic to eval mode so the norm layers use running stats
        # and critically do not update running_mean/running_var.
        # Running stats should only be updated during the cross-batch critic
        # forward pass (update_critic), which sees the correct 50/50 mixture
        # of (obs, action) and (next_obs, next_action).  Without this, every
        # actor update corrupts the running stats with single-distribution
        # statistics, causing training collapse.
        self.critic.eval()
        actor_Q1, actor_Q2 = self.critic(obs, action)
        self.critic.train()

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

        # No target network update (Section 3.1).

        return {
            "critic_loss": critic_loss,
            "actor_loss": actor_loss,
            "alpha": alpha_val,
        }
