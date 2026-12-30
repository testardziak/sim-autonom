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

@pytest.fixture
def create_akumulator():
    def _create_akumulator(energy: float, naprezenie: float, alimentacja: float):
        a = Akumulator(energy)
        a.inputs[0] = naprezenie
        a.inputs[1] = alimentacja
        return a
    return _create_akumulator

def test_homeostat(create_homeostat):
    h = create_homeostat(1.0, 1.0)
    h.react()
    assert h.outputs[0] == h.outputs[1]


def test_iterations_homeostat(create_homeostat):
    for i in range(100):
        h = create_homeostat(random.uniform(0.0, 2.0), random.uniform(0.0, 2.0))
        h.react()
        assert h.outputs[0] == h.outputs[1]
        assert h.outputs[0] >= 0.0


def test_akumulator_died(create_akumulator):
    a = create_akumulator(0.0, 0.0, 0.0)
    result = a.react()
    assert result == "Autonom died"


def test_akumulator_survival(create_akumulator):
    a = create_akumulator(1000.0, random.uniform(0.0, 2.0), random.uniform(0.0, 10.0))
    for i in range(100_000):
        a.inputs[0] = random.uniform(0.0, 2.0)
        a.inputs[1] = random.uniform(0.0, 10.1)
        result = a.react()
        if result == "Autonom died":
            print("Died at", i)
        assert result != "Autonom died"
    print("energy: ", a.energy)




