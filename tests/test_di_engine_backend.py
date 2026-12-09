import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from examples.train_cascade import load_configuration
from harl.envs.cascade_reservoir.checkpoint import load_checkpoint, save_checkpoint
from harl.envs.cascade_reservoir.data_loader import CascadeData
from harl.runners.cascade_reservoir_runner import CascadeReservoirRunner
from harl.runners.di_engine_runner import DIEngineReservoirRunner


@unittest.skipUnless(importlib.util.find_spec('ding'), 'optional DI-engine backend')
class NativeCascadeTest(unittest.TestCase):
    def test_two_lanes_two_epochs_and_checkpoint(self):
        import ding.policy.happo as native
        config, physical = load_configuration()
        config['experiment'].update(episodes=2, training_backend='di_engine')
        config['train'].update(episode_length=6, n_rollout_threads=2)
        config['algo'].update(ppo_epoch=2, actor_num_mini_batch=2, critic_num_mini_batch=2)
        data = CascadeData(Path(__file__).resolve().parents[1]/'data/cascade_reservoir_new',
                           physical, config['experiment'])
        reference = CascadeReservoirRunner(data, physical, config, 1)
        runner = DIEngineReservoirRunner(data, physical, config, 1)
        self.addCleanup(runner.close)
        model = runner.native_policy._model
        self.assertEqual(sum(p.numel() for p in model.parameters()), 1244025)
        for expected, actual in zip(reference.actor, runner.actor):
            for a, b in zip(expected.actor.parameters(), actual.actor.parameters()):
                torch.testing.assert_close(a, b)
        runner.collect_batch(2)
        samples = runner._native_samples()
        self.assertEqual(len(samples), 12)
        self.assertEqual(samples[0]['logit'].shape, (5, 100))
        self.assertEqual(samples[0]['obs']['agent_state'].shape, (5, 22))
        self.assertEqual(samples[0]['obs']['global_state'].shape, (5, 110))
        cb = runner.critic_buffer
        for lane in range(2):
            for day in range(6):
                np.testing.assert_equal(samples[lane*6+day]['reward'].numpy(), cb.rewards[day, lane])
        runner.prep_training()
        with patch.object(native, 'gae', wraps=native.gae) as gae:
            actors, _ = runner.train()
        self.assertEqual(gae.call_count, 10)
        for i, call in enumerate(gae.call_args_list):
            record = call.args[0]
            np.testing.assert_array_equal(record.reward.numpy(), cb.rewards[:, :, i//2].T.flatten())
            np.testing.assert_array_equal(record.traj_flag.numpy(), [0]*5+[1]+[0]*5+[1])
            self.assertEqual(record.value.shape, (12,))
        self.assertEqual([a['optimizer_steps'] for a in actors], [4]*5)
        self.assertNotEqual(float(runner.value_normalizer.std), 1.)
        for old, new in zip(reference.actor, runner.actor):
            self.assertTrue(any(not torch.equal(a,b) for a,b in zip(old.actor.parameters(),new.actor.parameters())))
        for old, new in zip(reference.critic.critic, runner.critic.critic):
            self.assertTrue(any(not torch.equal(a,b) for a,b in zip(old.parameters(),new.parameters())))
        runner.update_count = 1
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'update.pt'
            save_checkpoint(runner, path)
            frozen = load_checkpoint(path)
            np.testing.assert_allclose(frozen.value_normalizer.std, runner.value_normalizer.std)
            for i in range(5):
                obs = samples[0]['obs']['agent_state'][i:i+1]
                torch.testing.assert_close(frozen.actors[i].act(obs, deterministic=True),
                                           runner.actor[i].act(obs, deterministic=True))
