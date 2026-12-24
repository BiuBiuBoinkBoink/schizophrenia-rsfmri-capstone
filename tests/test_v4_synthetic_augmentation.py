import numpy as np

from scripts.diagnose_v4_synthetic_augmentation import mix_within_site_class


def test_synthetic_vectors_only_mix_distinct_training_people_same_site_and_class():
    x = np.arange(24, dtype=float).reshape(8, 3)
    y = np.array([0, 0, 1, 1, 0, 0, 1, 1])
    site = np.array(['a'] * 4 + ['b'] * 4)

    synthetic, labels, sites, parents = mix_within_site_class(
        x, y, site, seed=42,
    )

    assert synthetic.shape == x.shape
    assert np.array_equal(labels, y)
    assert np.array_equal(sites, site)
    for index, (left, right, alpha) in enumerate(parents):
        assert left != right
        assert y[left] == y[right] == labels[index]
        assert site[left] == site[right] == sites[index]
        assert 0.25 <= alpha <= 0.75
        np.testing.assert_allclose(
            synthetic[index], alpha * x[left] + (1 - alpha) * x[right]
        )
