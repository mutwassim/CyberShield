"""Shared fixtures: small synthetic datasets and a quickly trained model (once per run)."""
from pathlib import Path

import numpy as np
import pytest

from cybershield.config import Config
from cybershield.data import synthetic
from cybershield.data.loader import load_flows
from cybershield.models.ids_model import IDSModel


@pytest.fixture(scope="session")
def workdir(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("cybershield")


@pytest.fixture(scope="session")
def train_csv(workdir) -> Path:
    return synthetic.write_csv(synthetic.generate(12_000, seed=7), workdir / "train.csv")


@pytest.fixture(scope="session")
def stream_csv(workdir) -> Path:
    return synthetic.write_csv(synthetic.generate(5_000, seed=8, attack_scale=1.5),
                               workdir / "stream.csv")


@pytest.fixture(scope="session")
def model_cfg(workdir, train_csv) -> Config:
    cfg = Config(epochs=10, knn_prototypes=1500, window_size=1000,
                 model_path=str(workdir / "model.npz"),
                 alerts_path=str(workdir / "alerts.jsonl"))
    d = load_flows(train_csv)
    IDSModel.train(d.Xraw, d.y, cfg, verbose=False).save(cfg.model_path)
    return cfg


@pytest.fixture(scope="session")
def model(model_cfg) -> IDSModel:
    return IDSModel.load(model_cfg.model_path)


@pytest.fixture(scope="session")
def stream_data(stream_csv):
    return load_flows(stream_csv)


@pytest.fixture(scope="session")
def features(model, stream_data) -> np.ndarray:
    return model.transform(stream_data.Xraw)
