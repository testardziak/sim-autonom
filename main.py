import gymnasium as gym
import numpy as np
from random import uniform
from copy import deepcopy
import math


def vec_norm(x: float, y: float):
    if math.sqrt(x**2 + y**2) != 1.0:
        x /= math.sqrt(x**2 + y**2)
        y /= math.sqrt(x**2 + y**2)
        return x, y
    return x, y

def rotate(x: float, y: float, angle: float):
    x_rot = x * math.cos(angle) - y * math.sin(angle)
    y_rot = x * math.sin(angle) + y * math.cos(angle)
    return x_rot, y_rot


class System:
    def __init__(self, inputs: int, outputs: int, *reactivity: float):
        self.inputs = np.array([0.0] * inputs) # potencjały na wejściach
        self.outputs = np.array([0.0] * outputs) # potencjały na wyjściach
        self.reactivity = reactivity[0] if len(reactivity) == 1 else reactivity if reactivity else None

class Receptor(System):
    def __init__(self):
        super().__init__(1, 1, 1.0)


    def receive(self):
        self.outputs[0] = self.inputs[0] * self.reactivity
        return self.outputs[0]

class Alimentator(System):
    def __init__(self):
        super().__init__(1, 1, 1.0)

    def karm(self):
        return

class Homeostat(System):
    def __init__(self):
        super().__init__(2, 2, -1.0)

    def react(self):
        out = (self.inputs[0] + self.inputs[1] - 2.0) / 2.0 * self.reactivity
        naprezenie = 1.0 + out
        refleksja = 1.0 + out
        self.outputs[0] = refleksja
        self.outputs[1] = naprezenie
        if self.outputs[0] < 0.0:
            return "Autonom died"
        return self.outputs[0], self.outputs[1]

class Akumulator(System):
    def __init__(self, energy: float):
        self.inputs = np.array([1.0, 0.0])
        self.outputs = np.array([1.0, 1.0, 1.0, 1.0, 50.0, 1.0, 1.0, 1.0, 5.0])
        self.energy = energy if energy > 0.0 else 0.0

    def react(self):
        full = np.array([1.0, 1.0, 1.0, 1.0, 50.0, 1.0, 1.0, 1.0, 5.0]) # obciażenie, mov dir, propeller, eye, aliment
        difference = np.subtract(full[1:], self.outputs[1:])
        suma = np.sum(difference)
        if self.energy - 5.0 - suma < 0.0:
            return "Autonom died"
        self.energy -= 5.0 # min moc jałowa
        self.energy -= suma

        # self.outputs[0] = self.inputs[0] # od naprężenia do obciążenia
        self.energy += self.inputs[1] # alimentacja, moc fizjologiczna
        self.inputs[1] = 0.0
        efektor_potential = self.inputs[0] * full[1:] # pot. efektorowy proporcjonalny do naprężenia
        efektor_increment = np.subtract(efektor_potential, full[1:]) # nadmiar od średniej, pot. efektorowego
        self.energy -= np.sum(efektor_increment)
        self.outputs = np.array([0.0] + efektor_potential.tolist())

        # wykrycie małej ilości energii powodującej zmniejszenie obciążenia
        coefficient = self.energy / 1000.0
        self.outputs[0] = (coefficient + self.inputs[0]) / 2.0
        return self.energy


class Korelator(System):
    def __init__(self):
        super().__init__(11, 9, 1.0)

    def react(self):
        position = self.inputs[0:3]
        oko = self.inputs[3:5] # distance and detector
        energy_lvl = self.inputs[5]
        mov_dir = self.inputs[6:9]
        oko_dir = self.inputs[9:12]
        if oko[1] == 1.0:
            mov_x = mov_dir[0]
            mov_y = mov_dir[1]
            mov_x, mov_y = vec_norm(mov_x, mov_y)
            if math.fabs((mov_x - oko_dir[0]) + (mov_y - oko_dir[1])) > 0.05:
                position[0] += mov_x
                position[1] += mov_y
            else:
                mov_x, mov_y = rotate(mov_x, mov_y, math.pi/100.0)
                mov_dir[0] = mov_x
                mov_dir[1] = mov_y
        else:
            x = oko_dir[0]
            y = oko_dir[1]
            x, y = vec_norm(x, y) 
            x, y = rotate(x, y, math.pi/100.0)
            oko_dir[0] = x
            oko_dir[1] = y
        return
    
    


class Aquarium(gym.Env):
    def __init__(self, side: float, *xyz):
        self.max_dimenstion = side
        self.agent_pos = np.array([x if len(xyz) == 3 and x <= side and type(x) == float else uniform(0, side) for x in xyz])

        self.observation_space = gym.spaces.Dict({
            "continuous": gym.spaces.Box(low=np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), high=np.array([side, side, side, 2*side, 1.0, np.inf, np.inf, 1.0, 1.0, 1.0])),
            "discrete": gym.spaces.Discrete(2), # plankton detector
        })
        # 3 position receptors
        # 1 plankton distance receptor
        # 1 plankton detector (discrete)
        # 1 energy level/max energy proprioreceptor
        ## 1 idle power proprioreceptor
        ## 1 executing? power proprioreceptor
        # 3 movement direction (proprio)receptors
        # 3 eye orientation (proprio)receptors
        self.action_space = gym.spaces.Dict({
            "continuos": gym.spaces.Box(low=np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), high=np.array([1.0, 1.0, 1.0, np.inf, 1.0, 1.0, 1.0])),
            "discrete": gym.spaces.Discrete(2),
        })
        # 3 movement direction variables
        # 1 propeller force
        # 3 eye pointing modificators
        # 1 efektor-alimentator

        def step(self, action):
            return

        def render(self):
            return

        def reset(self):
            pass

        def close(self):
            pass




def main():
    environment = Aquarium(10.0, 1.0, 1.4, 11.0)
    print(environment.agent_pos)
    print(environment.observation_space)
    print(environment.observation_space.sample())

if __name__ == "__main__":
    main()