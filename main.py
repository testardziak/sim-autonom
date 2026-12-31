import gymnasium as gym
import numpy as np
import random
from copy import deepcopy
import math
from Box2D import b2World, b2CircleShape, b2PolygonShape



def vec_norm_2(x: float, y: float):
    length = math.hypot(x, y)
    if length == 0.0:
        return 0.0, 0.0
    return x / length, y / length

def vec_norm_3(x: float, y: float, z: float):
    length = math.hypot(x, y, z)
    if length == 0.0:
        return 0.0, 0.0, 0.0
    return x / length, y / length, z / length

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


class ReceptorPozycji(System):
    def __init__(self):
        super().__init__(3, 3, 1.0)

    def perceive(self, side: float):
        self.outputs[0] = self.inputs[0] / side
        self.outputs[1] = self.inputs[1] / side
        self.outputs[2] = self.inputs[2] / side
        return self.outputs

class ReceptorKierunku(System):
    def __init__(self):
        super().__init__(3, 3, 1.0)

    def perceive(self):
        x, y, z = self.inputs[0], self.inputs[1], self.inputs[2]
        x, y, z = vec_norm_3(x, y, z)
        self.outputs[0] = x
        self.outputs[1] = y
        self.outputs[2] = z
        return self.outputs

class ReceptorKierunkuOka(System):
    def __init__(self):
        super().__init__(3, 3, 1.0)

    def perceive(self):
        x, y, z = self.inputs[0], self.inputs[1], self.inputs[2]
        x, y, z = vec_norm_3(x, y, z)
        self.outputs[0] = x
        self.outputs[1] = y
        self.outputs[2] = z
        return self.outputs


class ReceptorOdleglosci(Receptor):
    def __init__(self):
        super().__init__()

    def perceive(self):
        reaction = math.e ** (-self.inputs[0])
        self.outputs[0] = reaction
        return reaction

class DetektorPlanktonu(System):
    def __init__(self):
        super().__init__(1, 1, 1.0)

    def perceive(self):
        self.outputs[0] = 1.0 if self.inputs[0] > 0.5 else 0.0
        return self.outputs[0]

class ReceptorEnergii(System): # proprioreceptor
    def __init__(self):
        super().__init__(1, 1, 0.001)

    def perceive(self):
        self.outputs[0] = self.inputs[0] * self.reactivity
        return self.outputs[0]


class Alimentator(System):
    def __init__(self):
        super().__init__(1, 1, 1.0)

    def karm(self):
        return

class Efektor(System):
    def __init__(self, prog: float):
        super().__init__(2, 1, 1.0)
        self.prog = prog

class Efektor3(System):
    def __init__(self, prog: float):
        super().__init__(4, 3, 1.0)
        self.prog = prog

class EfektorRuchu(Efektor):
    def __init__(self):
        super().__init__(0.9)

    def react(self):
        if self.inputs[0] >= self.prog:
            self.outputs[0] = min(self.inputs[0] * self.inputs[1] * 0.02, self.inputs[1] * 0.02)
            self.inputs = np.zeros(2)
            return self.outputs[0]
        self.outputs[0] = 0.0
        return self.outputs[0]

class EfektorAlimentacji(Efektor):
    def __init__(self):
        super().__init__(0.9)

    def react(self):
        if self.inputs[0] >= self.prog:
            self.outputs[0] = min(self.inputs[0] * self.inputs[1] * 0.2, self.inputs[1] * 0.2)
            self.inputs = np.zeros(2)
            return self.outputs[0]
        self.outputs[0] = 0.0
        return self.outputs[0]

class EfektorKierunku(Efektor3): # oka lub ruchu
    def __init__(self):
        super().__init__(0.0)

    def react(self):
        self.outputs = self.inputs[0:3] * self.inputs[3]
        return self.outputs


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
        super().__init__(13, 9, 1.0)

    def react(self):
        position = self.inputs[0:3]
        oko = self.inputs[3:5] # distance and detector
        energy_lvl = self.inputs[5]
        mov_dir = self.inputs[6:9]
        oko_dir = self.inputs[9:12]
        pot_homeostat = self.inputs[12]

        mov_dir_out = self.outputs[0:3]
        propeller = self.outputs[3]
        oko_dir_out = self.outputs[4:7]
        alimentator = self.outputs[7]

        if oko[1] == 1.0:
            mov_x = mov_dir[0]
            mov_y = mov_dir[1]
            mov_x, mov_y = vec_norm_2(mov_x, mov_y)
            if math.fabs((mov_x - oko_dir[0]) + (mov_y - oko_dir[1])) > 0.05:
                self.outputs[8] = self.inputs[3] # alimentacja lub jej brak
                # assign new movement direction to outputs
                self.outputs[3] = 1.0 # propeller force
            else:
                mov_x, mov_y = rotate(mov_x, mov_y, math.pi/100.0)
                # assign new movement direction to outputs
                self.outputs[0] = mov_x
                self.outputs[1] = mov_y
                # no propeller
                self.outputs[3] = 0.0
        else:
            x = oko_dir[0]
            y = oko_dir[1]
            x, y = vec_norm_2(x, y)
            x, y = rotate(x, y, math.pi/100.0)
            # assigning new eye direction to outputs
            self.outputs[4] = x
            self.outputs[5] = y
        return


class Autonom(System):
    def __init__(self):
        super().__init__(13, 8, 1.0)
        self.homeostat = Homeostat()
        self.akumulator = Akumulator(1000.0)
        self.korelator = Korelator()

        self.r_pozycji = ReceptorPozycji()  # 3 (2)
        self.r_old = ReceptorOdleglosci() # 1
        self.detektor = DetektorPlanktonu() # 1
        self.energia = ReceptorEnergii() # 1
        self.r_kierunku = ReceptorKierunku() # 3 (2)
        self.r_k_oka = ReceptorKierunkuOka() # 3 (2)
        self.alimentator = Alimentator() # 1

        self.e_k_ruchu = EfektorKierunku()
        self.naped = EfektorRuchu()
        self.e_k_oka = EfektorKierunku()
        self.e_alimentator = EfektorAlimentacji()

        self.env = None
    
    


class Aquarium(gym.Env):
    def __init__(self, side=10.0):
        self.side = side
        self.dt = 1.0 / 60.0
        self.world = b2World(gravity=(0, 0), doSleep=True)
        self._create_walls()

        self.agent = self.world.CreateDynamicBody(
            position=(side / 2.0, side / 2.0),
            linearDamping=2.0,
        )

        self.agent.CreateCircleFixture(
            shape=b2CircleShape(radius=0.25),
            density=1.0,
            friction=0.2,
        )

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
    def _create_walls(self):
        side = self.side
        thickness = 0.2
        walls = [
            ((side/2.0, 0.0), (side/2.0, thickness)),
            ((side/2.0, side), (side/2.0, thickness)),
            ((0, side / 2), (thickness, side / 2)),
            ((side, side / 2), (thickness, side / 2)),
        ]
        for position, half_size in walls:
            self.world.CreateStaticBody(
                position=position,
                shapes=b2PolygonShape(box=half_size),
            )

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