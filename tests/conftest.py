import threading

import pytest

from remix_runner.store import Store


@pytest.fixture
def cancel():
    return threading.Event()


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "models")
