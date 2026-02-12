from abc import ABC, abstractmethod

import blackbody as bb
import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel


class EmissiveScene(BaseModel, ABC):
    @abstractmethod
    def Lq(self, xlambda: NDArray[np.float64]): ...

    @abstractmethod
    def dLq_dT(self, xlambda: NDArray[np.float64]): ...


class BasicEmissiveScene(EmissiveScene):
    temperature: float

    def Lq(self, xlambda: NDArray[np.float64]):
        return bb.spectral_photon_sterance(
            self.temperature, xlambda, spectral_unit="um", area_unit="cm^2"
        )

    def dLq_dT(self, xlambda: NDArray[np.float64]):
        Lq_0 = bb.spectral_photon_sterance(
            self.temperature, xlambda, spectral_unit="um", area_unit="cm^2"
        )
        Lq_dT = bb.spectral_photon_sterance(
            self.temperature + 0.01, xlambda, spectral_unit="um", area_unit="cm^2"
        )
        return (Lq_dT - Lq_0) / 0.01
