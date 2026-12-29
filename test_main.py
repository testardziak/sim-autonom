from main import Akumulator, Homeostat
import pytest
import numpy as np
import random


@pytest.fixture
def create_homeostat():
    def _create_homeostat(emocja: float, obciazenie: float):
        h = Homeostat()
        h.inputs[0] = emocja
        h.inputs[1] = obciazenie
        return h
    return _create_homeostat

def test_homeostat(create_homeostat):
    h = create_homeostat(1.0, 1.0)
    h.react()
    assert h.outputs[0] == h.outputs[1]


def test_iterations(create_homeostat):
    for i in range(100):
        h = create_homeostat(random.uniform(0.0, 2.1), random.uniform(0.0, 2.1))
        h.react()
        assert h.outputs[0] == h.outputs[1]
        assert h.outputs[0] >= 0.0

