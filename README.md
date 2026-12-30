# SelectiveForest for scikit-learn

[![tests](../../actions/workflows/tests.yml/badge.svg)](../../actions/workflows/tests.yml)

Random forests for [scikit-learn](https://scikit-learn.org) that keep only the trees that use the features (variables) you require.

In a normal random forest, each split chooses from a few features picked at random. So even a feature that you know is important is missing from many trees. SelectiveForest lets scikit-learn grow normal random trees, throws away every tree that does not split on all required features, and grows new ones until there are enough.

Nothing else is forced:

- A required feature can be anywhere in the tree, and it can be used more than once.
- All other features stay random.
- Without required features, the forest is exactly the same as the one of scikit-learn.

There is also a [version for WEKA](../../../weka-selective-forest).

## Install

You need Python 3.9 or newer.

```
pip install https://github.com/mantvydasl/sklearn-selective-forest/archive/main.zip
```

This also installs scikit-learn if you do not have it. Versions from 1.2 work.

## Use

```python
from sklearn.datasets import load_iris
from selective_forest import SelectiveForestClassifier

X, y = load_iris(as_frame=True, return_X_y=True)  # needs pandas

forest = SelectiveForestClassifier(
    required_features=["petal length (cm)", "petal width (cm)"]
)
forest.fit(X, y)
print(forest.predict(X[:3]))
print(forest.n_trees_grown_, "trees grown,", len(forest), "kept")
```

To predict numbers instead of classes, use `SelectiveForestRegressor`. Both work with the other tools of scikit-learn, for example `cross_val_score`, `GridSearchCV` and pipelines.

### Settings

- `required_features`: the columns that every tree must split on. Use names if your data is a DataFrame, or column numbers (the first column is 0).
- `max_tries`: safety stop, 1000 by default. Training stops with an error if this many trees in a row miss a required feature.

All other settings are the ones of [RandomForestClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html) and [RandomForestRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html). Only `warm_start=True` is not supported.

**Many features:** with hundreds or thousands of features, most trees are thrown away and training gets slow. Raise `max_features`, so that each split can choose from more features.

**Regression:** by default, scikit-learn lets each split of a regression forest choose from all features. For random features as in classification, use `max_features="sqrt"`.

## Does it help?

That depends on your data. In simulations, it made fewer errors than RandomForestClassifier when the required features were informative and no other feature could replace them. It made more errors when many other features were informative too. With few features or many rows, nearly every tree uses the required features anyway, so there is little difference.

Compare both forests on your data. Without required features, you get the normal forest:

```python
from sklearn.model_selection import cross_val_score

for required in None, ["petal length (cm)", "petal width (cm)"]:
    forest = SelectiveForestClassifier(required_features=required)
    print(required, cross_val_score(forest, X, y, cv=10).mean())
```

Choose the required features from earlier knowledge or from other data, not from the data that you test on. Otherwise the result looks better than it really is.

`feature_importances_` is higher for the required features, because every tree uses them. Do not take it as proof that they are important.

## Change and test the code

All the code is in `selective_forest.py`. To run the tests, type this in the folder of this repository:

```
pip install pytest pandas scikit-learn
pytest
```

After every push, GitHub runs the same tests on Windows, macOS and Linux, and with an old version of scikit-learn.

## License

BSD 3-Clause, the same license as scikit-learn. See [LICENSE](LICENSE).
