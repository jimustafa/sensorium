from abc import ABC

import numpy as np
from pydantic import BaseModel, PositiveFloat, PositiveInt


class Readout(BaseModel, ABC): ...


class BasicReadout(Readout):
    read_noise: PositiveFloat
    well_capacity: PositiveFloat
    output_swing: PositiveFloat
    bit_depth: PositiveInt

    @property
    def Zt(self) -> float:
        return self.output_swing / self.well_capacity

    @property
    def LSB(self):
        return self.output_swing / 2**self.bit_depth

    @property
    def ADC_noise(self):
        return (self.LSB / np.sqrt(12)) / self.Zt
