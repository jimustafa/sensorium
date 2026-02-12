from abc import ABC, abstractmethod

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, Field, PositiveFloat, model_validator


class Lens(BaseModel, ABC):
    fnumber: float = PositiveFloat

    @abstractmethod
    def Tcoeff(self, xlambda: NDArray[np.float64]) -> NDArray[np.float64]: ...


class BasicLens(Lens):
    Tcoeff_avg: float = Field(..., ge=0, le=1)

    def Tcoeff(self, xlambda: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.ones_like(xlambda) * self.Tcoeff_avg


class Window(BaseModel, ABC):
    @abstractmethod
    def Tcoeff(self, xlambda: NDArray[np.float64]) -> NDArray[np.float64]: ...


class BasicWindow(Window):
    Tcoeff_avg: float

    def Tcoeff(self, xlambda: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.ones_like(xlambda) * self.Tcoeff_avg


class SpectralFilter(BaseModel, ABC):
    @abstractmethod
    def Tcoeff(self, xlambda: NDArray[np.float64]) -> NDArray[np.float64]: ...


class BasicSpectralFilter(SpectralFilter):
    lambda_min: PositiveFloat
    lambda_max: PositiveFloat
    Tcoeff_avg: PositiveFloat

    @model_validator(mode="after")
    def check_lambda_range(cls, model):
        if model.lambda_max <= model.lambda_min:
            raise ValueError("`lambda_max` must be greater than `lambda_min`")
        return model

    def Tcoeff(self, xlambda: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.piecewise(
            xlambda,
            [
                xlambda < self.lambda_min,
                (xlambda >= self.lambda_min) & (xlambda <= self.lambda_max),
                xlambda > self.lambda_max,
            ],
            [0, self.Tcoeff_avg, 0],
        )


class OpticalSystem(BaseModel):
    lens: Lens
    window: Window
    spectral_filter: SpectralFilter

    def Tcoeff(self, xlambda: NDArray[np.float64]) -> NDArray[np.float64]:
        return (
            self.lens.Tcoeff(xlambda)
            * self.window.Tcoeff(xlambda)
            * self.spectral_filter.Tcoeff(xlambda)
        )
