from abc import ABC, abstractmethod
from typing import Annotated

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, Field, PositiveFloat
from scipy.constants import e


class Detector(BaseModel, ABC):
    pixel_pitch: PositiveFloat

    @property
    @abstractmethod
    def Jdark(self) -> float: ...

    @abstractmethod
    def QE(self, xlambda: NDArray[np.float64]) -> NDArray[np.float64]: ...

    @property
    def Adet_cm2(self) -> float:
        return self.pixel_pitch**2 * 1e-4**2

    @property
    def Idark(self) -> float:
        return self.Jdark * self.Adet_cm2

    def Ndark(self, *, t_int: float) -> float:
        return self.Idark * t_int / e

    def Jphoto(self, Lq: NDArray[np.float64], xlambda: NDArray[np.float64]) -> float:
        return np.trapezoid(Lq * self.QE(xlambda), xlambda) * e

    def Iphoto(self, Lq: NDArray[np.float64], xlambda: NDArray[np.float64]) -> float:
        return self.Jphoto(Lq, xlambda) * self.Adet_cm2

    def Nphoto(
        self, Lq: NDArray[np.float64], xlambda: NDArray[np.float64], t_int: float
    ) -> float:
        return self.Iphoto(Lq, xlambda) * t_int / e


class BasicDetector(Detector):
    Jdark_: Annotated[PositiveFloat, Field(..., alias="Jdark")]
    QE_avg: PositiveFloat

    @property
    def Jdark(self):
        return self.Jdark_

    def QE(self, xlambda: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.ones_like(xlambda) * self.QE_avg
