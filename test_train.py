
import pytest
import pandas as pd

from train import load_data, train_model
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score


@pytest.fixture(scope="module")
def model_data():

    X, y = load_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42
    )

    model = train_model(X_train, y_train)

    y_pred = model.predict(X_test)

    return X, y, X_test, y_test, y_pred


# Test 1: Dataset memiliki 5 fitur dan 10.000 baris
def test_data_shape(model_data):

    X, y, _, _, _ = model_data

    assert X.shape == (10000, 5)


# Test 2: Dataset tidak memiliki missing values
def test_no_missing_values(model_data):

    X, y, _, _, _ = model_data

    assert X.isnull().sum().sum() == 0
    assert y.isnull().sum() == 0


# Test 3: Prediksi memiliki panjang sama dan hanya 0 atau 1
def test_predictions(model_data):

    _, _, X_test, _, y_pred = model_data

    assert len(y_pred) == len(X_test)
    assert set(y_pred).issubset({0, 1})


# Test 4: F1 Score minimal 0.70
def test_f1_score(model_data):

    _, _, _, y_test, y_pred = model_data

    score = f1_score(y_test, y_pred)

    assert score >= 0.70
