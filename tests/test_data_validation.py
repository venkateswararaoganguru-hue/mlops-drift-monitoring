import numpy as np

from app.data import generate_synthetic, validate_dataframe


def test_valid_batch_passes():
    df = generate_synthetic(n=500, seed=1)
    report = validate_dataframe(df, require_target=True)
    assert report.passed, report.summary()
    assert report.row_count == 500


def test_missing_column_is_reported():
    df = generate_synthetic(n=100, seed=1).drop(columns=["annual_income"])
    report = validate_dataframe(df)
    assert not report.passed
    assert any("annual_income" in e for e in report.errors)


def test_out_of_range_values_are_reported():
    df = generate_synthetic(n=100, seed=1)
    df.loc[0, "credit_utilization"] = 1.7
    df.loc[1, "age"] = 12
    report = validate_dataframe(df)
    assert not report.passed
    assert any("credit_utilization" in e and "outside range" in e for e in report.errors)
    assert any("age" in e and "outside range" in e for e in report.errors)


def test_excess_missing_values_are_reported():
    df = generate_synthetic(n=200, seed=1)
    df.loc[:40, "annual_income"] = np.nan  # ~20% missing, limit is 5%
    report = validate_dataframe(df)
    assert not report.passed
    assert any("missing rate" in e for e in report.errors)


def test_empty_batch_fails():
    df = generate_synthetic(n=10, seed=1).iloc[0:0]
    assert not validate_dataframe(df).passed
