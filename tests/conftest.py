import pytest

from src.config import TARGET, feature_columns, load_params
from src.data.generate import generate
from src.data.prepare import split_data
from src.train import build_model


@pytest.fixture(scope="session")
def config():
    return load_params()


@pytest.fixture(scope="session")
def split(config):
    return split_data(generate(4000, config["seed"]), config)


@pytest.fixture(scope="session")
def fitted(split, config):
    train = split["train"]
    return build_model(config).fit(train[feature_columns(config)], train[TARGET])
