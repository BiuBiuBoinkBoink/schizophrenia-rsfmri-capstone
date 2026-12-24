import numpy as np
import pytest

from scripts.evaluate_v2_aal_svm import normalised_region_means, resample_labels


def test_resample_labels_preserves_region_ids_on_aligned_grids():
    atlas = np.zeros((4, 4, 4), dtype=np.int16)
    atlas[1, 1, 1] = 2001
    atlas[2, 2, 2] = 2002
    atlas_affine = np.diag([2.0, 2.0, 2.0, 1.0])
    target_affine = np.diag([4.0, 4.0, 4.0, 1.0])

    mapped = resample_labels(atlas, atlas_affine, (2, 2, 2), target_affine)

    assert mapped[1, 1, 1] == 2002
    assert set(np.unique(mapped)) == {0, 2002}


def test_region_means_rejects_a_different_subject_foreground():
    mask = np.array([True, True, False])
    volume = np.array([1.0, 2.0, 3.0])

    with pytest.raises(ValueError, match="foreground differs"):
        normalised_region_means(volume, mask, [np.array([0, 1])])
