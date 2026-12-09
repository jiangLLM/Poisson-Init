from __future__ import annotations

import pytest

from poisson_init.prepare_data import synthetic


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("data")
    synthetic(out, train_tokens=16_384, val_tokens=8_192, seed=0)
    return out
