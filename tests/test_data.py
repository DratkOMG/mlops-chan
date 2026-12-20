import pandera.pandas as pa
import pytest
from pandas.api.types import is_integer_dtype

from src.config import TARGET
from src.data.generate import generate
from src.data.prepare import split_data
from src.data.validate import validate


def test_schema(split):
    schema = pa.DataFrameSchema(
        {
            "customer_id": pa.Column(str, unique=True),
            "tenure_months": pa.Column(int, pa.Check.in_range(1, 72)),
            "monthly_charges": pa.Column(float, pa.Check.gt(0)),
            "total_charges": pa.Column(float, pa.Check.ge(0)),
            "contract_type": pa.Column(str, pa.Check.isin(["month-to-month", "one_year", "two_year"])),
            TARGET: pa.Column(checks=[pa.Check(lambda s: is_integer_dtype(s.dtype)), pa.Check.isin([0, 1])]),
        }
    )
    schema.validate(split["train"])


def test_disjoint_stratified(split):
    assert [len(frame) for frame in split.values()] == [2800, 400, 800]
    customers = set()
    for part in split.values():
        assert not customers.intersection(part.customer_id)
        customers.update(part.customer_id)
        assert abs(part.churn.mean() - split["train"].churn.mean()) < 0.01
        assert part.total_charges.notna().all()


def test_duplicate_customer(config):
    frame = generate(100, 42)
    frame.loc[1, "customer_id"] = frame.loc[0, "customer_id"]
    with pytest.raises(ValueError, match="Duplicate"):
        split_data(frame, config)


@pytest.mark.parametrize(
    ("column", "value", "key"),
    [
        ("churn", 0, "churn"),
        ("monthly_charges", 0, "charges"),
        ("customer_id", "C0", "unique"),
        ("tenure_months", 120, "tenure"),
    ],
)
def test_corrupt_batch(split, config, column, value, key):
    assert not validate(split["train"].assign(**{column: value}), config["validate"])[key]


def test_gate_can_pass_and_block(split, config):
    train = split["train"]
    assert all(validate(train, dict(config["validate"], min_rows=len(train))).values())
    assert not validate(train, config["validate"])["rows"]
