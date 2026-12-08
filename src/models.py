"""Classifiers: edge-density threshold baseline (E1) and SVM (E2-E5)."""


def threshold_baseline(train_df, test_df, feature="edge_density"):
    """Pick the F1-optimal threshold on train, apply it to test.

    TODO: implement. Never tune the threshold on test.
    """
    raise NotImplementedError


def train_svm(X_train, y_train, groups):
    """StandardScaler + SVC(rbf, class_weight='balanced'), GroupKFold tuning.

    TODO: implement. Tune C and gamma; GroupKFold groups are dates.
    """
    raise NotImplementedError
