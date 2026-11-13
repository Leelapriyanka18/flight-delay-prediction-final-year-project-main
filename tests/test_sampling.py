"""Training-only resampling must not mutate source partitions or categories."""
import numpy as np
from src.models.proposed import balance_training_data


def test_random_oversampler_duplicates_valid_encoded_rows_only():
    x_train = np.array([[0.2, 1, 0], [0.7, 1, 0], [0.1, 0, 1], [0.4, 1, 0]])
    y_train = np.array([0, 0, 0, 1])
    x_test = np.array([[0.3, 0, 1]])
    test_before = x_test.copy()
    train_before, labels_before = x_train.copy(), y_train.copy()
    x_balanced, y_balanced = balance_training_data(x_train, y_train, random_state=13)
    assert np.bincount(y_balanced).tolist() == [3, 3]
    assert all(any(np.array_equal(row, source) for source in x_train) for row in x_balanced)
    assert np.array_equal(x_train, train_before)
    assert np.array_equal(y_train, labels_before)
    assert np.array_equal(x_test, test_before)
