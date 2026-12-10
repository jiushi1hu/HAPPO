import csv
from datetime import date
from pathlib import Path
import tempfile
import unittest

import numpy as np

from harl.envs.cascade_reservoir.data_loader import IDS, load_release_bounds
from harl.envs.cascade_reservoir.level_ramp import RampConflictWriter
from harl.envs.cascade_reservoir.dispatch_kernel import InfeasibleCascade, dispatch_release


class ActionCorrectionTest(unittest.TestCase):
    def test_mapping_bounds_follow_dates_and_reservoir_names(self):
        days = [date(2000, 1, i) for i in (1, 2)]
        columns = [f'{name}_{bound}_m3s' for name in reversed(IDS) for bound in ('Qmax', 'Qmin')]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'bounds.csv'
            with path.open('w', newline='') as stream:
                writer = csv.DictWriter(stream, ['date', *columns])
                writer.writeheader()
                for day in reversed(days):
                    row = {'date': day.isoformat()}
                    for i, name in enumerate(IDS):
                        row[f'{name}_Qmin_m3s'] = day.day + i
                        row[f'{name}_Qmax_m3s'] = day.day + i + 10
                    writer.writerow(row)
            bounds = load_release_bounds(path, days)
            np.testing.assert_array_equal(bounds[:, :, 0], np.arange(5) + np.array([[1], [2]]))
            np.testing.assert_array_equal(bounds[:, :, 1], bounds[:, :, 0]+10)
            with self.assertRaises(ValueError):
                load_release_bounds(path, days[:1])

    def test_engineering_mapping_and_storage_projection(self):
        storage = np.full((1, 5), 6000.)
        lower, upper = np.zeros_like(storage), 2*storage
        upper[:, 0] = 3000.
        row = dispatch_release(storage, np.zeros_like(storage), np.full_like(storage, .1),
                               lower, upper, np.full(5, 4000.), 1.,
                               mapping_min=np.full(5, 2000.), mapping_max=np.full(5, 4000.))
        for key, expected in [('low', 3000.), ('high', 4000.), ('target_release', 2200.),
                              ('release', 3000.), ('realized_action', .5),
                              ('correction_magnitude', .4), ('correction_penalty', -.37)]:
            self.assertAlmostEqual(row[key][0, 0], expected)

    def test_singleton_mapping_and_empty_intersection(self):
        storage = np.zeros((1, 5))
        actions = np.full_like(storage, .27)
        bounds = np.zeros(5)
        row = dispatch_release(storage, storage, actions, storage, storage, bounds, 1.,
                               mapping_min=bounds, mapping_max=bounds)
        self.assertTrue(row['degenerate_mapping'].all())
        np.testing.assert_array_equal(row['realized_action'], actions)
        np.testing.assert_array_equal(row['correction_magnitude'], 0.)
        external = storage.copy()
        external[0, 0] = 1.e-10
        with self.assertRaises(InfeasibleCascade) as ctx:
            dispatch_release(storage, external, actions, storage, storage, bounds, 1.,
                             mapping_min=bounds, mapping_max=bounds)
        conflict = ctx.exception.conflicts[0]
        self.assertEqual(conflict['actual_inflow_m3s'], 1.e-10)
        self.assertGreater(conflict['release_lower_m3s'], conflict['release_upper_m3s'])
        self.assertEqual(conflict['engineering_max_m3s'], 0.)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'conflicts.csv'
            writer = RampConflictWriter(path, seed=1)
            try:
                writer.write(ctx.exception.conflicts, 'evaluation')
            finally:
                writer.close()
            with path.open() as stream:
                saved = next(csv.DictReader(stream))
            for key in ('engineering_min_m3s', 'engineering_max_m3s', 'actual_inflow_m3s',
                        'current_storage_m3', 'next_storage_min_m3', 'next_storage_max_m3',
                        'release_lower_m3s', 'release_upper_m3s'):
                self.assertEqual(float(saved[key]), conflict[key])

    def test_target_inside_physical_interval(self):
        storage = np.full((1, 5), 100.)
        result = dispatch_release(storage, np.zeros_like(storage), np.full_like(storage, .25),
                                  np.zeros_like(storage), 2*storage, np.full(5, 80.), 1.,
                                  mapping_min=np.full(5, 4.), mapping_max=np.full(5, 20.))
        np.testing.assert_allclose(result['release'], 8.)
        np.testing.assert_allclose(result['correction_penalty'], 0.)
        self.assertFalse(result['action_violation'].any())
