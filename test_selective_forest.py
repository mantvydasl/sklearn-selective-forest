"""Tests for SelectiveForest. Run them with: pytest"""

import inspect
import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
import sklearn
from scipy.sparse import csr_matrix
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.estimator_checks import check_estimator

from selective_forest import SelectiveForestClassifier, SelectiveForestRegressor

VERSION = tuple(int(part) for part in sklearn.__version__.split(".")[:2])

# With these data and settings, most normal trees do not use both "c" and "f"
random = np.random.RandomState(0)
X = pd.DataFrame(random.normal(size=(60, 8)), columns=list("abcdefgh"))
NUMBERS = np.asarray(2 * X["a"] + X["b"] + 0.5 * X["c"])
CLASSES = np.where(NUMBERS > 0, "ill", "healthy")
SETTINGS = dict(max_features=2, max_depth=4, random_state=0)

BOTH = pytest.mark.parametrize(
    "Forest, Normal, y",
    [
        (SelectiveForestClassifier, RandomForestClassifier, CLASSES),
        (SelectiveForestRegressor, RandomForestRegressor, NUMBERS),
    ],
)


def uses(tree, *columns):
    return set(columns) <= set(tree.tree_.feature)


def same_trees(trees, others):
    return len(trees) == len(others) and all(
        np.array_equal(tree.tree_.feature, other.tree_.feature)
        and np.array_equal(tree.tree_.threshold, other.tree_.threshold)
        and np.array_equal(tree.tree_.value, other.tree_.value)
        for tree, other in zip(trees, others)
    )


@BOTH
def test_every_tree_splits_on_all_required_features(Forest, Normal, y):
    forest = Forest(required_features=["c", "f"], **SETTINGS).fit(X, y)
    assert len(forest.estimators_) == 100
    assert all(uses(tree, 2, 5) for tree in forest.estimators_)
    assert forest.n_trees_grown_ > 150


@BOTH
@pytest.mark.parametrize("n_estimators", [1, 7, 250])
def test_trees_are_the_suitable_ones_of_a_long_normal_forest(
    Forest, Normal, y, n_estimators
):
    forest = Forest(n_estimators, required_features=["c", "f"], **SETTINGS).fit(X, y)
    normal = Normal(forest.n_trees_grown_, **SETTINGS).fit(X, y)
    suitable = [tree for tree in normal.estimators_ if uses(tree, 2, 5)]
    assert same_trees(forest.estimators_, suitable)
    assert uses(normal.estimators_[-1], 2, 5)


@BOTH
@pytest.mark.parametrize("required", [None, []])
def test_normal_forest_without_required_features(Forest, Normal, y, required):
    forest = Forest(required_features=required, oob_score=True, **SETTINGS).fit(X, y)
    normal = Normal(oob_score=True, **SETTINGS).fit(X, y)
    assert same_trees(forest.estimators_, normal.estimators_)
    assert np.array_equal(forest.predict(X), normal.predict(X))
    assert forest.oob_score_ == normal.oob_score_
    assert forest.n_trees_grown_ == 100


@BOTH
def test_names_and_numbers(Forest, Normal, y):
    def grow(data, required):
        return Forest(20, required_features=required, **SETTINGS).fit(data, y)

    names = grow(X, ["f", "c"]).estimators_
    assert same_trees(names, grow(X, [2, 5]).estimators_)
    assert same_trees(names, grow(X.to_numpy(), np.array([2, 5])).estimators_)
    assert same_trees(names, grow(X.to_numpy().tolist(), [2, 5]).estimators_)
    sparse = grow(csr_matrix(X), [2, 5]).estimators_
    assert all(uses(tree, 2, 5) for tree in sparse)

    # A single feature does not need a list
    single = grow(X, ["c"]).estimators_
    assert same_trees(single, grow(X, "c").estimators_)
    assert same_trees(single, grow(X, 2).estimators_)


def out_of_bag(Normal, y, weights, n_trees, predict):
    """The same by hand: predicts each row with the trees that did not use it."""
    normal = Normal(n_trees, **SETTINGS).fit(X, y, weights)
    data = X.to_numpy(dtype=np.float32)
    total, count = 0, 0
    for tree, rows in zip(normal.estimators_, normal.estimators_samples_):
        if uses(tree, 2, 5):
            unused = ~np.isin(np.arange(len(X)), rows)
            total = total + (getattr(tree, predict)(data).T * unused).T
            count = count + unused
    return (total.T / count).T


@pytest.mark.skipif(VERSION < (1, 4), reason="needs estimators_samples_")
@pytest.mark.parametrize("weights", [None, np.where(X["a"] > 0, 1, 3)])
def test_out_of_bag_score(weights):
    settings = dict(required_features=["c", "f"], oob_score=True, **SETTINGS)

    forest = SelectiveForestClassifier(**settings).fit(X, CLASSES, weights)
    grown = forest.n_trees_grown_
    assert grown > 150
    mean = out_of_bag(RandomForestClassifier, CLASSES, weights, grown, "predict_proba")
    assert np.allclose(forest.oob_decision_function_, mean)
    guess = forest.classes_[mean.argmax(axis=1)]
    assert forest.oob_score_ == pytest.approx(accuracy_score(CLASSES, guess))

    forest = SelectiveForestRegressor(**settings).fit(X, NUMBERS, weights)
    grown = forest.n_trees_grown_
    assert grown > 150
    mean = out_of_bag(RandomForestRegressor, NUMBERS, weights, grown, "predict")
    assert np.allclose(forest.oob_prediction_, mean)
    assert forest.oob_score_ == pytest.approx(r2_score(NUMBERS, mean))


@pytest.mark.skipif(VERSION < (1, 3), reason="new in scikit-learn 1.3")
def test_own_out_of_bag_score():
    forest = SelectiveForestRegressor(
        required_features=["c", "f"], oob_score=lambda y, p: len(y), **SETTINGS
    ).fit(X, NUMBERS)
    assert forest.oob_score_ == len(X)


@BOTH
def test_settings_stay_the_same_and_results_can_be_repeated(Forest, Normal, y):
    forest = Forest(required_features=["c", "f"], oob_score=True, **SETTINGS)
    before = forest.get_params()
    first = forest.fit(X, y).estimators_
    assert forest.get_params() == before
    assert same_trees(first, forest.fit(X, y).estimators_)
    forest.set_params(n_jobs=2)
    assert same_trees(first, forest.fit(X, y).estimators_)
    forest.set_params(random_state=1)
    assert not same_trees(first, forest.fit(X, y).estimators_)


@BOTH
def test_has_all_settings_of_the_normal_forest(Forest, Normal, y):
    ours = dict(inspect.signature(Forest).parameters)
    assert ours.pop("required_features").default is None
    assert ours.pop("max_tries").default == 1000
    assert ours == dict(inspect.signature(Normal).parameters)
    assert "f" in repr(Forest(required_features=["f"]))
    assert "max_depth" not in repr(Forest(required_features=["f"]))


@BOTH
def test_works_with_the_tools_of_scikit_learn(Forest, Normal, y):
    forest = Forest(20, required_features=["c", "f"], **SETTINGS)
    copy = pickle.loads(pickle.dumps(clone(forest).fit(X, y)))
    assert np.array_equal(copy.predict(X), forest.fit(X, y).predict(X))
    assert forest.feature_importances_.shape == (8,)
    assert list(forest.feature_names_in_) == list(X.columns)

    choices = {"required_features": [None, ["a"], ["c", "f"]]}
    search = GridSearchCV(forest, choices, cv=3, n_jobs=2).fit(X, y)
    assert np.isfinite(search.cv_results_["mean_test_score"]).all()

    pipeline = make_pipeline(StandardScaler(), forest)
    pipeline.set_output(transform="pandas")  # keeps the names of the columns
    assert pipeline.fit(X, y).score(X, y) > 0.5


@BOTH
def test_several_outputs_weights_and_missing_values(Forest, Normal, y):
    settings = dict(required_features=["c", "f"], **SETTINGS)
    two = np.column_stack([y, y[::-1]])
    forest = Forest(20, **settings).fit(X, two)
    assert forest.predict(X).shape == (60, 2)
    assert all(uses(tree, 2, 5) for tree in forest.estimators_)

    weights = np.where(X["a"] > 0, 1, 3)
    forest = Forest(20, **settings).fit(X, y, sample_weight=weights)
    normal = Normal(forest.n_trees_grown_, **SETTINGS).fit(X, y, weights)
    suitable = [tree for tree in normal.estimators_ if uses(tree, 2, 5)]
    assert same_trees(forest.estimators_, suitable)

    if VERSION >= (1, 4):
        gaps = X.mask(X < -1)
        forest = Forest(20, **settings).fit(gaps, y)
        assert all(uses(tree, 2, 5) for tree in forest.estimators_)


def test_balanced_classes_without_warnings():
    for weight in ("balanced", "balanced_subsample"):
        forest = SelectiveForestClassifier(
            required_features="f", class_weight=weight, oob_score=True, **SETTINGS
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            forest.fit(X, CLASSES)
        assert forest.n_trees_grown_ > 100


def test_a_feature_that_only_two_rows_have():
    # In many random samples of the rows, this feature is always 0. New trees
    # get new samples, so there are still enough suitable trees.
    data = X.assign(rare=0)
    data.loc[data.index[CLASSES == "ill"][:2], "rare"] = 1
    forest = SelectiveForestClassifier(required_features=["rare"], random_state=0)
    forest.fit(data, CLASSES)
    assert all(uses(tree, 8) for tree in forest.estimators_)


@BOTH
@pytest.mark.parametrize(
    "settings, message",
    [
        (dict(required_features=["C"]), "no column called 'C'"),
        (dict(required_features=[8]), "no column 8.*numbers 0 to 7"),
        (dict(required_features=[-1]), "no column -1"),
        (dict(required_features=[True, False]), "names or column numbers, not True"),
        (dict(required_features=[1.5]), "names or column numbers, not 1.5"),
        (dict(max_tries=0), "max_tries must be a whole number above 0, not 0"),
        (dict(max_tries="many"), "max_tries must be"),
        (dict(warm_start=True), "does not support warm_start"),
        (dict(n_estimators=0), "n_estimators"),
        (dict(n_estimators="many"), "n_estimators"),
        (dict(bootstrap=False, oob_score=True), "Out of bag"),
    ],
)
def test_wrong_settings(Forest, Normal, y, settings, message):
    with pytest.raises(ValueError, match=message):
        Forest(**{"required_features": ["c"], **settings}).fit(X, y)


def test_names_need_column_names():
    with pytest.raises(ValueError, match="X has no column names"):
        SelectiveForestClassifier(required_features=["c"]).fit(X.to_numpy(), CLASSES)
    with pytest.raises(ValueError, match="no column 8"):
        SelectiveForestClassifier(required_features=[8]).fit(
            X.to_numpy().tolist(), CLASSES
        )


@BOTH
def test_no_suitable_tree(Forest, Normal, y):
    forest = Forest(required_features=["a", "same"], max_tries=30, **SETTINGS)
    forest.fit(X.assign(same=X["a"]), y)
    settings = forest.get_params()

    normal = Normal(30, **SETTINGS).fit(X.assign(same=1), y)
    count = sum(uses(tree, 0) for tree in normal.estimators_)
    with pytest.raises(ValueError, match="None of 30 trees in a row") as error:
        forest.fit(X.assign(same=1), y)
    assert f"a: {count}, same: 0." in str(error.value)
    assert forest.get_params() == settings
    assert not hasattr(forest, "estimators_")  # nobody should use the old trees


@BOTH
def test_max_tries_counts_trees_in_a_row(Forest, Normal, y):
    normal = Normal(2000, **SETTINGS).fit(X, y)
    suitable = [uses(tree, 2, 5) for tree in normal.estimators_]
    places = np.flatnonzero(suitable)[:50]
    longest = max(np.diff(places, prepend=-1)) - 1  # bad trees in a row
    settings = dict(n_estimators=50, required_features=["c", "f"], **SETTINGS)
    Forest(max_tries=longest + 1, **settings).fit(X, y)
    with pytest.raises(ValueError, match=f"None of {longest} trees in a row"):
        Forest(max_tries=longest, **settings).fit(X, y)


@pytest.mark.skipif(VERSION < (1, 10), reason="new in scikit-learn 1.10")
def test_categorical_features():
    # The column "same" finds out if scikit-learn changes the order of the columns
    site = pd.Categorical(np.resize(["north", "south", "west"], 60))
    data = pd.DataFrame({"a": X["a"], "same": 1, "site": site})
    forest = SelectiveForestClassifier(
        required_features=["a", "site"], categorical_features="from_dtype"
    )
    forest.fit(data, CLASSES)
    assert all(uses(tree, 0, 2) for tree in forest.estimators_)
    with pytest.raises(ValueError, match="together with categorical features"):
        forest.set_params(oob_score=True).fit(data, CLASSES)
    forest.set_params(required_features=None).fit(data, CLASSES)
    assert 0 < forest.oob_score_ <= 1


@pytest.mark.skipif(VERSION < (1, 6), reason="needs expected_failed_checks")
@BOTH
@pytest.mark.parametrize("required", [None, [0]])
def test_checks_of_scikit_learn(Forest, Normal, y, required):
    expected = {
        "check_sample_weight_equivalence_on_dense_data": "same as RandomForest",
        "check_sample_weight_equivalence_on_sparse_data": "same as RandomForest",
    }
    if required and VERSION >= (1, 9):
        expected["check_class_weight_classifiers"] = "all rows from one class"
    check_estimator(
        Forest(5, required_features=required),
        expected_failed_checks=expected,
        on_skip=None,
    )
