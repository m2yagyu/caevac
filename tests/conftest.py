import numpy as np
import pytest

from caevac import config as C


@pytest.fixture
def cfg_det():
    """ほぼ決定論的な設定（k_S が大きく，動的FFなし）．"""
    return C.from_dict({"model": {"k_S": 50.0, "k_D": 0.0, "alpha": 0.0,
                                  "delta": 0.0, "mu": 0.0}})


def corridor(length: int) -> str:
    """左端が出口の 1 列の通路．"""
    return "#" * (length + 2) + "\nE" + "." * length + "#\n" + "#" * (length + 2)
