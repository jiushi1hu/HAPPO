import unittest
import numpy as np

from examples.train_cascade import ROOT, load_configuration
from harl.envs.cascade_reservoir.data_loader import CascadeData
from harl.runners.cascade_reservoir_runner import CascadeReservoirRunner


class SequentialUpdateTest(unittest.TestCase):
    def test_prefix_matches_completed_independent_policies(self):
        args, physical = load_configuration()
        self.assertEqual((args['algo']['ppo_epoch'], args['algo']['critic_epoch']), (10, 10))
        self.assertEqual((args['algo']['actor_num_mini_batch'], args['algo']['critic_num_mini_batch']), (6, 6))
        self.assertEqual(args['algo']['critic_mode'], 'per_reservoir')
        args['train'].update(episode_length=12, n_rollout_threads=1)
        args['experiment'].update(episodes=1, window_sampling='uniform')
        data = CascadeData(ROOT/'data/cascade_reservoir_new', physical, args['experiment'])
        runner = CascadeReservoirRunner(data, physical, args, seed=10)
        self.addCleanup(runner.close)
        runner.collect_batch(1)
        self.assertEqual(runner.critic_buffer.rewards.shape, (12, 1, 5))
        self.assertEqual(runner.actor_rewards.shape, (12, 1, 5))
        self.assertEqual(sum(p.numel() for a in runner.actor for p in a.actor.parameters()), 671540)
        self.assertEqual(sum(p.numel() for p in runner.critic.critic.parameters()), 572485)
        self.assertEqual(len({id(a.actor_optimizer) for a in runner.actor}), 5)
        parameters = [{id(p) for p in a.actor.parameters()} for a in runner.actor]
        self.assertEqual(len(set.union(*parameters)), sum(map(len, parameters)))
        for b in runner.actor_buffer:
            b.active_masks[0] = 0
        runner.correctness_enabled = True
        runner.prep_training()
        old_logp = [buffer.action_log_probs.copy() for buffer in runner.actor_buffer]
        actors, critic = runner.train()
        self.assertEqual(critic['optimizer_steps'], 60)
        for info, buffer, old in zip(actors, runner.actor_buffer, old_logp):
            self.assertEqual(info['optimizer_steps'], 60)
            np.testing.assert_array_equal(buffer.action_log_probs, old)
        report = runner.last_correctness_happo
        self.assertEqual(sorted(report['agent_order']), list(range(5)))
        for position, agent in enumerate(report['agent_order'], 1):
            self.assertEqual(actors[agent]['update_position'], position)
        self.assertTrue(any(np.any(abs(b.factor - 1.) > 1e-6) for b in runner.actor_buffer))
        for result in report['actors']:
            self.assertLess(result['factor_max_relative_error'], 1e-5)
            self.assertEqual(result['forced_factor_ratio_max_abs_error'], 0.)

    def test_epoch_partition_keeps_prefix_factors_with_sampled_commands(self):
        from gym.spaces import Box, Discrete
        from harl.common.buffers.on_policy_actor_buffer import OnPolicyActorBuffer
        b = OnPolicyActorBuffer(dict(episode_length=3, n_rollout_threads=2),
                                Box(-100., 100., (1,), dtype=np.float32), Discrete(6))
        ids = np.arange(6, dtype=np.float32).reshape(3, 2, 1)
        b.obs[:-1] = b.actions[:] = ids
        b.action_log_probs[:] = -ids
        b.update_factor(ids + 1)
        order = np.array([4, 2, 0, 5, 1, 3])
        visited = []
        for obs, actions, _, _, old, advantages, _, factors in b.feed_forward_generator_actor(
                2*ids, 3, transition_order=order):
            visited.extend(obs[:, 0])
            np.testing.assert_array_equal(actions, obs)
            np.testing.assert_array_equal(old, -obs)
            np.testing.assert_array_equal(advantages, 2*obs)
            np.testing.assert_array_equal(factors, obs+1)
        np.testing.assert_array_equal(visited, order)
