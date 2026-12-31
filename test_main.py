from typing import Callable

from main import Akumulator, Homeostat, ReceptorKierunku, ReceptorKierunkuOka, ReceptorOdleglosci
import pytest
import numpy as np
import random
import math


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

@pytest.fixture
def create_receptor_odleglosci():
    def _create_receptor_odleglosci(distance: float):
        ro = ReceptorOdleglosci()
        ro.inputs[0] = distance
        return ro
    return _create_receptor_odleglosci

@pytest.fixture
def create_receptor_kierunku():
    def _create_receptor_kierunku(x: float, y: float, z: float):
        rk = ReceptorKierunku()
        rk.inputs[0] = x
        rk.inputs[1] = y
        rk.inputs[2] = z
        return rk
    return _create_receptor_kierunku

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


def test_receptor_odleglosci(create_receptor_odleglosci):
    for i in range(1_000):
        ro = create_receptor_odleglosci(random.uniform(0.0, 10.0))
        reaction = ro.perceive()
        assert reaction <= 1.0
        assert reaction >= 0.0
        assert math.fabs(reaction - math.e ** (-ro.inputs[0])) < 1e-6


def test_receptor_kierunku(create_receptor_kierunku):
    for i in range(1_000):
        x = random.uniform(-10.0, 10.0)
        y = random.uniform(-10.0, 10.0)
        z = random.uniform(-10.0, 10.0)
        rk = create_receptor_kierunku(x, y, z)
        outputs = rk.perceive()
        norm = math.sqrt(outputs[0]**2 + outputs[1]**2 + outputs[2]**2)
        assert math.fabs(norm - 1.0) < 1e-5


def test_receptor_kierunku_zero_vector(create_receptor_kierunku):
    rk = create_receptor_kierunku(0.0, 0.0, 0.0)

    assert np.array_equal(rk.perceive(), np.zeros(3))


