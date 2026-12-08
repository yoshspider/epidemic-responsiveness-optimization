import unittest

import numpy as np
from scipy import sparse

from epidemic.replay_inputs import Replay
from epidemic.state_level_sir import aggregate_counties, state_truth


class StateModelTests(unittest.TestCase):
    def setUp(self):
        fips = np.asarray(["06001", "06037", "36001"])
        matrix = sparse.csr_matrix([
            [0., .5, .5],
            [.5, 0., .5],
            [.5, .5, 0.],
        ])
        self.replay = Replay(
            n=np.asarray([100., 300., 200.]),
            s=np.asarray([90., 270., 180.]),
            i=np.asarray([10., 30., 20.]),
            fips=fips,
            matrices=[matrix, matrix],
            beta=np.asarray([.1, .1]),
            mobility=.25,
        )

    def test_aggregation_shapes_and_row_normalization(self):
        state_replay = aggregate_counties(self.replay)
        np.testing.assert_array_equal(state_replay.states, ["06", "36"])
        np.testing.assert_array_equal(state_replay.n, [400., 200.])
        np.testing.assert_array_equal(state_replay.s, [360., 180.])
        np.testing.assert_array_equal(state_replay.i, [40., 20.])
        for matrix in state_replay.matrices:
            np.testing.assert_allclose(np.asarray(matrix.sum(axis=1)).ravel(),
                                       np.ones(2), rtol=1e-12)

    def test_state_truth_is_population_weighted_mean(self):
        state_replay = aggregate_counties(self.replay)
        truth = np.asarray([.2, .8, .5])
        result = state_truth(truth, self.replay, state_replay)
        np.testing.assert_allclose(result, [.65, .5])


if __name__ == "__main__":
    unittest.main()
