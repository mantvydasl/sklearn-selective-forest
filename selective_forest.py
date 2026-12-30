"""SelectiveForest: random forests that keep only trees with the features you require.

scikit-learn grows normal random trees. This module throws away every tree that
does not split on all required features, and lets scikit-learn grow new ones
until there are enough. It uses only public parts of scikit-learn and does not
change it.
"""

# Copyright (c) 2026 SelectiveForest contributors
# SPDX-License-Identifier: BSD-3-Clause

import warnings
from inspect import Signature, signature
from math import ceil
from numbers import Integral

import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.utils import check_random_state

__all__ = ["SelectiveForestClassifier", "SelectiveForestRegressor"]
__version__ = "1.0.0"


def _init_with_settings_of(forest):
    """Returns an __init__ that takes all settings of forest and two new ones."""

    def __init__(
        self, n_estimators=100, *, required_features=None, max_tries=1000, **settings
    ):
        forest.__init__(self, n_estimators, **settings)
        self.required_features = required_features
        self.max_tries = max_tries

    # scikit-learn, help() and Jupyter read the settings from this signature.
    # It comes from the installed scikit-learn, so it fits every version.
    ours = dict(signature(__init__).parameters)
    del ours["settings"]
    theirs = signature(forest.__init__).parameters
    __init__.__signature__ = Signature([*{**ours, **theirs}.values()])
    return __init__


class _SelectiveForest:
    """The part that the classifier and the regressor share."""

    def fit(self, X, y, sample_weight=None):
        """Grow trees until enough of them split on all required features.

        X, y and sample_weight are the same as for the random forests of
        scikit-learn.
        """
        if self.warm_start:
            raise ValueError("SelectiveForest does not support warm_start=True.")
        if not isinstance(self.max_tries, Integral) or self.max_tries < 1:
            raise ValueError(
                f"max_tries must be a whole number above 0, not {self.max_tries!r}."
            )
        required = self._find_required_columns(X)
        settings = self.get_params(deep=False)
        try:
            self._grow_suitable_trees(X, y, sample_weight, required)
        except BaseException:
            # Do not leave an unfinished forest
            vars(self).pop("estimators_", None)
            vars(self).pop("n_trees_grown_", None)
            raise
        finally:
            self.set_params(**settings)
        return self

    def _find_required_columns(self, X):
        """Returns the required features and the numbers of their columns."""
        required = self.required_features
        if required is None:
            return {}
        if isinstance(required, (str, Integral)):
            required = [required]
        names = list(getattr(X, "columns", []))
        shape = X.shape if hasattr(X, "shape") else np.asarray(X).shape
        n_columns = shape[1] if len(shape) == 2 else 0
        columns = {}
        for feature in required:
            if isinstance(feature, str):
                if not names:
                    raise ValueError(
                        "required_features: X has no column names. Use column "
                        "numbers (the first column is 0) or a pandas DataFrame."
                    )
                if feature not in names:
                    raise ValueError(
                        f"required_features: X has no column called {feature!r}. "
                        "Upper and lower case matter."
                    )
                columns[feature] = names.index(feature)
            elif isinstance(feature, Integral) and not isinstance(feature, bool):
                if n_columns and not 0 <= feature < n_columns:
                    raise ValueError(
                        f"required_features: X has no column {feature}. "
                        f"Its columns have the numbers 0 to {n_columns - 1}."
                    )
                columns[feature] = feature
            else:
                raise ValueError(
                    "required_features must contain column names or column "
                    f"numbers, not {feature!r}."
                )
        return columns

    def _grow_suitable_trees(self, X, y, sample_weight, required):
        """Grows normal random forests and keeps their suitable trees."""
        columns = list(required.values())
        n_trees = self.n_estimators
        oob_score = self.oob_score
        trees = []
        n_grown = 0
        misses = []  # which features the trees use, since the last suitable tree

        # All batches share one source of random numbers. So the result is always
        # the first suitable trees of one long random forest, whatever the size of
        # the batches is.
        self.random_state = check_random_state(self.random_state)
        while n_grown == 0 or len(trees) < n_trees:
            super().fit(X, y, sample_weight)
            if required and oob_score and self._has_categorical_features():
                raise ValueError(
                    "SelectiveForest does not support oob_score=True together "
                    "with categorical features."
                )
            for tree in self.estimators_:
                n_grown += 1
                used = np.isin(columns, tree.tree_.feature)
                if used.all():
                    trees.append(tree)
                    misses = []
                    if len(trees) == n_trees:
                        break
                else:
                    misses.append(used)
                    if len(misses) == self.max_tries:
                        raise ValueError(_explain(required, misses))

            # The next batch: as many trees as are probably needed, but not too
            # many, because all of them must fit into memory
            share = (len(trees) + 1) / (n_grown + 1)
            self.n_estimators = min(
                ceil((n_trees - len(trees)) / share), max(n_trees, 100)
            )
            self.oob_score = False

        self.estimators_ = trees
        self.n_trees_grown_ = n_grown
        if oob_score and n_grown > n_trees:
            self._update_oob_score(X, y, sample_weight, oob_score)

    def _update_oob_score(self, X, y, sample_weight, oob_score):
        """Lets scikit-learn calculate the out-of-bag score of the kept trees."""
        # With warm_start=True and no tree to add, scikit-learn only calculates
        # the missing score
        vars(self).pop("oob_score_", None)
        self.n_estimators = len(self.estimators_)
        self.warm_start = True
        self.oob_score = oob_score
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "Warm-start|class_weight presets")
            super().fit(X, y, sample_weight)

    def _has_categorical_features(self):
        """Tells whether this forest uses them (new in scikit-learn 1.10)."""
        return getattr(self, "is_categorical_", None) is not None


def _explain(required, misses):
    """Returns the error message for the case that no tree is suitable."""
    counts = np.sum(misses, axis=0)
    counts = ", ".join(f"{name}: {count}" for name, count in zip(required, counts))
    return (
        f"None of {len(misses)} trees in a row splits on all required features. "
        f"Number of trees that split on each of them: {counts}. "
        "If no tree uses a feature, it may have the same value in nearly all "
        "rows, or y may have only one class. Otherwise, raise max_features or "
        "max_tries, or require fewer features."
    )


class SelectiveForestClassifier(_SelectiveForest, RandomForestClassifier):
    """A random forest classifier that keeps only trees with all required features.

    Parameters
    ----------
    n_estimators : int, default=100
        The number of trees in the finished forest.

    required_features : list of str or int, default=None
        The columns that every tree must split on: names if X is a DataFrame, or
        numbers (the first column is 0). Where and how often a tree uses them is
        left to chance. None gives a normal random forest.

    max_tries : int, default=1000
        Training stops with an error if this many trees in a row miss a required
        feature.

    All other settings are the ones of RandomForestClassifier in scikit-learn.
    Only warm_start=True is not supported.

    Attributes
    ----------
    n_trees_grown_ : int
        The number of trees that were grown, discarded ones included.

    All other attributes are the ones of RandomForestClassifier.

    Examples
    --------
    >>> from sklearn.datasets import load_iris
    >>> from selective_forest import SelectiveForestClassifier
    >>> X, y = load_iris(as_frame=True, return_X_y=True)
    >>> forest = SelectiveForestClassifier(
    ...     required_features=["petal length (cm)", "petal width (cm)"]
    ... )
    >>> forest.fit(X, y).predict(X[:3])
    array([0, 0, 0])
    """

    __init__ = _init_with_settings_of(RandomForestClassifier)


class SelectiveForestRegressor(_SelectiveForest, RandomForestRegressor):
    """A random forest regressor that keeps only trees with all required features.

    Parameters
    ----------
    n_estimators : int, default=100
        The number of trees in the finished forest.

    required_features : list of str or int, default=None
        The columns that every tree must split on: names if X is a DataFrame, or
        numbers (the first column is 0). Where and how often a tree uses them is
        left to chance. None gives a normal random forest.

    max_tries : int, default=1000
        Training stops with an error if this many trees in a row miss a required
        feature.

    All other settings are the ones of RandomForestRegressor in scikit-learn.
    Only warm_start=True is not supported.

    Attributes
    ----------
    n_trees_grown_ : int
        The number of trees that were grown, discarded ones included.

    All other attributes are the ones of RandomForestRegressor.
    """

    __init__ = _init_with_settings_of(RandomForestRegressor)
