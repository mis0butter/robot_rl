# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Actor-Critic module with Categorical distribution for discrete action spaces."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import Categorical

from robot_rl.networks import MLP, EmpiricalNormalization

# ====================================================================== 
# Categorical / Discrete Actor-Critic 
# ====================================================================== 

class ActorCriticCategorical(nn.Module):
    """Actor-Critic module for discrete action spaces using Categorical distribution.
    
    This module is designed for hierarchical RL where the meta-controller selects
    between discrete sub-policies (e.g., action=0 for do nothing, action=1 for reorient, action=2 for thrust).
    
    Key differences from ActorCritic (continuous):
    - Uses Categorical distribution instead of Normal
    - Actor outputs logits for each discrete action
    - Samples discrete action indices during training
    - Returns argmax during inference
    """

    is_recurrent = False

    def __init__(
        self,
        obs,
        obs_groups,
        num_actions: int,
        actor_obs_normalization: bool = False,
        critic_obs_normalization: bool = False,
        actor_hidden_dims: list[int] = [256, 256, 256],
        critic_hidden_dims: list[int] = [256, 256, 256],
        activation: str = "elu",
        **kwargs,
    ):
        """Initialize the ActorCriticCategorical module.
        
        Args:
            obs: Observation tensor dict for determining observation dimensions.
            obs_groups: Dictionary mapping observation groups (policy/critic) to obs keys.
            num_actions: Number of discrete actions (e.g., 3 for [do nothing, reorient, thrust]).
            actor_obs_normalization: Whether to normalize actor observations.
            critic_obs_normalization: Whether to normalize critic observations.
            actor_hidden_dims: Hidden layer dimensions for actor network.
            critic_hidden_dims: Hidden layer dimensions for critic network.
            activation: Activation function name.
        """

        if kwargs:
            print(
                "ActorCriticCategorical.__init__ got unexpected arguments, which will be ignored: "
                + str([key for key in kwargs.keys()])
            )
        super().__init__()

        # Store number of discrete actions
        self.num_actions = num_actions

        # ---------------------------------- 
        # Get the observation dimensions
        # ---------------------------------- 
        
        self.obs_groups = obs_groups
        self.num_actor_obs: int = 0

        for obs_group in obs_groups["policy"]:
            assert len(obs[obs_group].shape) == 2, "The ActorCriticCategorical module only supports 1D observations."
            self.num_actor_obs += obs[obs_group].shape[-1]
        self.num_critic_obs: int = 0

        for obs_group in obs_groups["critic"]:
            assert len(obs[obs_group].shape) == 2, "The ActorCriticCategorical module only supports 1D observations."
            self.num_critic_obs += obs[obs_group].shape[-1]

        # ---------------------------------- 
        # actor 
        # ---------------------------------- 
        
        self.actor = MLP(self.num_actor_obs, num_actions, actor_hidden_dims, activation)

        # Actor observation normalization
        self.actor_obs_normalization = actor_obs_normalization
        if actor_obs_normalization:
            self.actor_obs_normalizer = EmpiricalNormalization(self.num_actor_obs)
        else:
            self.actor_obs_normalizer = torch.nn.Identity()
        print(f"Actor MLP (Categorical, {num_actions} actions): {self.actor}")

        # ---------------------------------- 
        # critic 
        # ---------------------------------- 
        
        self.critic = MLP(self.num_critic_obs, 1, critic_hidden_dims, activation)

        # Critic observation normalization
        self.critic_obs_normalization = critic_obs_normalization
        if critic_obs_normalization:
            self.critic_obs_normalizer = EmpiricalNormalization(self.num_critic_obs)
        else:
            self.critic_obs_normalizer = torch.nn.Identity()
        print(f"Critic MLP: {self.critic}")

        # ---------------------------------- 
        # Action distribution (populated in update_distribution)
        # ---------------------------------- 
        
        self.distribution: Categorical = None  # type: ignore

        # Store logits for action_mean property
        self._logits: torch.Tensor = None  # type: ignore

    # -------------------------------------------------------------------- 

    def reset(self, dones=None):
        """Reset hidden states (no-op for non-recurrent)."""
        pass

    # -------------------------------------------------------------------- 

    def forward(self):
        raise NotImplementedError

    # -------------------------------------------------------------------- 

    @property
    def action_mean(self) -> torch.Tensor:
        """Return logits as 'mean' for compatibility with PPO storage.
        
        Note: For categorical distributions, there's no true 'mean' like for Gaussian.
        We return logits (unnormalized log probabilities) for storage purposes.
        """

        return self._logits

    # -------------------------------------------------------------------- 

    @property
    def action_std(self) -> torch.Tensor:
        """Return ones as placeholder for compatibility with PPO storage.
        
        Note: Categorical distributions don't have a std. We return ones
        to avoid division by zero in PPO's KL computation (when using fixed schedule).
        """

        return torch.ones_like(self._logits)

    # -------------------------------------------------------------------- 

    @property
    def entropy(self) -> torch.Tensor:
        """Return entropy of the categorical distribution."""

        return self.distribution.entropy()

    # -------------------------------------------------------------------- 

    def update_distribution(self, obs: torch.Tensor) -> None:
        """Compute logits and update the categorical distribution.
        
        Args:
            obs: Observation tensor of shape (N, obs_dim).
        """

        # Compute logits from actor network
        self._logits = self.actor(obs)

        # Create categorical distribution from logits
        self.distribution = Categorical(logits=self._logits)

    # -------------------------------------------------------------------- 

    def act(self, obs, **kwargs) -> torch.Tensor:
        """Sample discrete actions from the categorical distribution.
        
        Args:
            obs: Observation dict.
            
        Returns:
            Tensor of discrete action indices, shape (N, 1).
        """

        obs = self.get_actor_obs(obs)
        obs = self.actor_obs_normalizer(obs)
        self.update_distribution(obs)

        # Sample discrete action indices
        return self.distribution.sample().unsqueeze(-1)

    # -------------------------------------------------------------------- 

    def act_inference(self, obs) -> torch.Tensor:
        """Return deterministic actions (argmax of logits) for inference.
        
        Args:
            obs: Observation dict.
            
        Returns:
            Tensor of discrete action indices, shape (N, 1).
        """

        obs = self.get_actor_obs(obs)
        obs = self.actor_obs_normalizer(obs)
        logits = self.actor(obs)

        # Return argmax for deterministic inference
        return torch.argmax(logits, dim=-1).unsqueeze(-1)

    # -------------------------------------------------------------------- 

    def evaluate(self, obs, **kwargs) -> torch.Tensor:
        """Compute value estimates from critic.
        
        Args:
            obs: Observation dict.
            
        Returns:
            Value estimates, shape (N, 1).
        """

        obs = self.get_critic_obs(obs)
        obs = self.critic_obs_normalizer(obs)

        return self.critic(obs)

    # -------------------------------------------------------------------- 

    def get_actor_obs(self, obs) -> torch.Tensor:
        """Concatenate observation groups for actor."""

        obs_list = []
        for obs_group in self.obs_groups["policy"]:
            obs_list.append(obs[obs_group])

        return torch.cat(obs_list, dim=-1)

    # -------------------------------------------------------------------- 

    def get_critic_obs(self, obs) -> torch.Tensor:
        """Concatenate observation groups for critic."""

        obs_list = []
        for obs_group in self.obs_groups["critic"]:
            obs_list.append(obs[obs_group])

        return torch.cat(obs_list, dim=-1)

    # -------------------------------------------------------------------- 

    def get_actions_log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        """Compute log probability of actions under current distribution.
        
        Args:
            actions: Discrete action indices, shape (N,) or (N, 1).
            
        Returns:
            Log probabilities, shape (N,).
        """
        if actions.ndim > 1:
            actions = actions.squeeze(-1)
        return self.distribution.log_prob(actions)

    # -------------------------------------------------------------------- 

    def update_normalization(self, obs, **kwargs) -> None:
        """Update observation normalizers with new observations."""

        if self.actor_obs_normalization:
            actor_obs = self.get_actor_obs(obs)
            self.actor_obs_normalizer.update(actor_obs)

        if self.critic_obs_normalization:
            critic_obs = self.get_critic_obs(obs)
            self.critic_obs_normalizer.update(critic_obs)

    # -------------------------------------------------------------------- 

    def load_state_dict(self, state_dict, strict=True):
        """Load the parameters of the actor-critic model.

        Args:
            state_dict (dict): State dictionary of the model.
            strict (bool): Whether to strictly enforce that the keys in state_dict 
                           match the keys returned by this module's state_dict() function.

        Returns:
            bool: Whether this training resumes a previous training.
        """

        super().load_state_dict(state_dict, strict=strict)
        return True  # training resumes
