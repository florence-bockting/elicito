import numpy as np

import elicito as el


def test_compute_num_weights_counts_every_weight():
    total = el.utils.compute_num_weights([(3, 4), (4, 5), (5,), (5, None)])
    # an axis of None counts as 1
    np.testing.assert_equal(total, 3 * 4 + 4 * 5 + 5 + 5)
