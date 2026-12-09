"""Native DI-engine discrete HAPPO on trajectories from the cascade collector."""
from importlib.metadata import PackageNotFoundError, version

import numpy as np
import torch
from torch import nn

from harl.common.valuenorm import DIEngineValueScale
from harl.runners.cascade_reservoir_runner import CascadeReservoirRunner


DI_ENGINE_VERSION = '0.5.3'
NORMALIZATION_SCHEDULE = 'di_engine_shared_std_per_agent_epoch'


def native_policy_class():
    try:
        installed = version('DI-engine')
    except PackageNotFoundError as exc:
        raise RuntimeError("Install the optional backend with pip install -e '.[di_engine]'") from exc
    if installed != DI_ENGINE_VERSION:
        raise RuntimeError(f'DI-engine {DI_ENGINE_VERSION} required, found {installed}')
    from ding.policy.happo import HAPPOPolicy
    return HAPPOPolicy


class ReservoirModel(nn.Module):
    """Expose the collector's actual modules to HAPPOPolicy's HAVAC interface."""

    def __init__(self, actors, critics):
        super().__init__()
        self.agent_models = nn.ModuleList()
        for actor, critic in zip(actors, critics):
            agent = nn.Module()
            agent.actor = actor.actor
            agent.critic = critic
            self.agent_models.append(agent)
        self.agent_num = len(self.agent_models)

    def forward(self, agent_id, inputs, mode):
        obs = inputs['obs']
        agent = self.agent_models[agent_id]
        result = {}
        if mode in ('compute_actor', 'compute_actor_critic'):
            features = agent.actor.base(obs['agent_state'])
            result['logit'] = agent.actor.act.action_out(features).logits
        if mode in ('compute_critic', 'compute_actor_critic'):
            result['value'] = agent.critic(obs['global_state']).squeeze(-1)
        return result


def lane_rows(values):
    """Flatten (time, environment, ...) with complete time series adjacent."""
    return torch.as_tensor(values).transpose(0, 1).flatten(0, 1)


class DIEngineReservoirRunner(CascadeReservoirRunner):
    actor_optimization_scope = 'one entry per sequentially updated reservoir parameter group'

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        policy_class = native_policy_class()
        cfg = policy_class.default_config()
        model = ReservoirModel(self.actor, self.critic.critic)
        algo, network = self.algo_args['algo'], self.algo_args['model']
        cfg.agent_num = model.agent_num
        cfg.action_space = 'discrete'
        cfg.recompute_adv = True
        cfg.collect.discount_factor = algo['gamma']
        cfg.collect.gae_lambda = algo['gae_lambda']
        cfg.learn.update(dict(
            epoch_per_collect=algo['ppo_epoch'],
            batch_size=self.length*self.n_envs//algo['actor_num_mini_batch'],
            learning_rate=network['lr'], critic_learning_rate=network['critic_lr'],
            entropy_weight=algo['entropy_coef'], value_weight=algo['value_loss_coef'],
            clip_ratio=algo['clip_param'], grad_clip_value=algo['max_grad_norm'],
            grad_clip_type='clip_norm', adv_norm=False, value_norm=True,
            ppo_param_init=False))  # Both arms start from the same initialized weights.
        self.native_policy = policy_class(cfg, model=model, enable_field=['learn'])
        self.value_normalizer = DIEngineValueScale()
        self._sync_value_scale()

    def _normalization_schedule(self):
        return NORMALIZATION_SCHEDULE

    def _sync_value_scale(self):
        # Inference checkpoints and rollout summaries need only the current std.
        self.value_normalizer.std.fill_(float(self.native_policy._running_mean_std.std))

    @torch.no_grad()
    def _native_samples(self):
        cb = self.critic_buffer
        state = lane_rows(cb.share_obs[:-1])
        next_state = lane_rows(cb.share_obs[1:])
        obs = lane_rows(np.stack([buf.obs[:-1] for buf in self.actor_buffer], axis=2))
        actions = lane_rows(np.concatenate([buf.actions for buf in self.actor_buffer], axis=-1)).long()
        # No updates since sampling: recover the full behavior logits for DI-engine.
        logits = torch.stack([agent.rollout_distribution(buf).logits.reshape(
            self.length, self.n_envs, self.action_bins) for agent, buf in zip(self.actor, self.actor_buffer)], dim=2)
        logits = lane_rows(logits)
        saved_logp = lane_rows(np.concatenate([buf.action_log_probs for buf in self.actor_buffer], axis=-1))
        if not torch.allclose(logits.gather(-1, actions.unsqueeze(-1)).squeeze(-1), saved_logp,
                              rtol=1e-5, atol=1e-5):
            raise RuntimeError('Behavior logits disagree with collected command log probabilities')
        rewards = lane_rows(cb.rewards)
        terminal = lane_rows(1.-cb.bootstrap_masks[1:]).squeeze(-1)
        boundary = lane_rows(1.-cb.masks[1:]).squeeze(-1)
        return [dict(obs=dict(agent_state=obs[b], global_state=state[b].expand(self.num_agents, -1)),
                     next_obs=dict(agent_state=next_state[b, :self.num_agents*obs.shape[-1]].reshape_as(obs[b]),
                                   global_state=next_state[b].expand(self.num_agents, -1)),
                     action=actions[b], logit=logits[b], reward=rewards[b],
                     done=terminal[b], traj_flag=boundary[b])
                for b in range(len(rewards))]

    def train(self):
        reports = self.native_policy.learn_mode.forward(self._native_samples())
        self._sync_value_scale()
        actors, value_losses = [], []
        for agent_id in range(self.num_agents):
            prefix = f'agent{agent_id}_'
            updates = [row for row in reports if prefix+'policy_loss' in row]
            actors.append(dict(optimizer_steps=len(updates), update_position=agent_id+1,
                               ppo_epochs_completed=self.algo_args['algo']['ppo_epoch'],
                               policy_loss=np.mean([r[prefix+'policy_loss'] for r in updates]),
                               dist_entropy=np.mean([r[prefix+'entropy_loss'] for r in updates])))
            value_losses.extend(row[prefix+'value_loss'] for row in updates)
        return actors, dict(value_loss=np.mean(value_losses))
