"""Paired data and interpolation backed by corehydropy."""

from __future__ import annotations

from typing import Any
import numpy as np
import corehydropy as ch
from corehydropy.toolbox import _toolbox_run

from pynumerics._tracker import record_corehydro
from pynumerics._util import is_scalar_input
from pynumerics.enums import Extrapolation, SortOrder, Transform


def _tok_order(order: SortOrder | str) -> str:
    return SortOrder(order).value.lower()


def _tok_transform(tr: Transform | str) -> str:
    t = Transform(tr)
    return {Transform.NONE: "none", Transform.LOGARITHMIC: "logarithmic", Transform.NORMAL_Z: "normal_z"}[t]


def _tok_extrap(ex: Extrapolation | str) -> str:
    return Extrapolation(ex).value.lower()


class Linear:
    def __init__(
        self,
        x: Any,
        y: Any,
        sort_order: SortOrder | str = SortOrder.ASCENDING,
        x_transform: Transform | str = Transform.NONE,
        y_transform: Transform | str = Transform.NONE,
    ) -> None:
        self._x = np.asarray(x, dtype=np.float64).ravel().copy()
        self._y = np.asarray(y, dtype=np.float64).ravel().copy()
        self._sort_order = SortOrder(sort_order)
        self._x_transform = Transform(x_transform)
        self._y_transform = Transform(y_transform)
        if self._x.size != self._y.size:
            raise ValueError("x and y must have the same length.")

    @property
    def x(self) -> np.ndarray:
        return self._x.copy()

    @property
    def y(self) -> np.ndarray:
        return self._y.copy()

    @property
    def x_transform(self) -> Transform:
        return self._x_transform

    @x_transform.setter
    def x_transform(self, value: Transform | str) -> None:
        self._x_transform = Transform(value)

    @property
    def y_transform(self) -> Transform:
        return self._y_transform

    @y_transform.setter
    def y_transform(self, value: Transform | str) -> None:
        self._y_transform = Transform(value)

    def interpolate(self, xout: Any) -> Any:
        record_corehydro("data.Linear.interpolate")
        scalar = is_scalar_input(xout)
        vals = np.atleast_1d(np.asarray(xout, dtype=np.float64))
        out = ch.interpolate(
            self._x,
            self._y,
            vals.ravel(),
            method="linear",
            x_transform=_tok_transform(self._x_transform),
            y_transform=_tok_transform(self._y_transform),
            sort_order=_tok_order(self._sort_order),
            extrapolate=False,
        )
        arr = np.asarray(out, dtype=np.float64)
        return float(arr[0]) if scalar else arr.reshape(vals.shape)

    def extrapolate(self, xout: Any) -> Any:
        record_corehydro("data.Linear.extrapolate")
        scalar = is_scalar_input(xout)
        vals = np.atleast_1d(np.asarray(xout, dtype=np.float64))
        out = ch.interpolate(
            self._x,
            self._y,
            vals.ravel(),
            method="linear",
            x_transform=_tok_transform(self._x_transform),
            y_transform=_tok_transform(self._y_transform),
            sort_order=_tok_order(self._sort_order),
            extrapolate=True,
        )
        arr = np.asarray(out, dtype=np.float64)
        return float(arr[0]) if scalar else arr.reshape(vals.shape)


class OrderedPairedData:
    def __init__(
        self,
        x: Any,
        y: Any,
        strict_x: bool = True,
        x_order: SortOrder | str = SortOrder.ASCENDING,
        strict_y: bool = True,
        y_order: SortOrder | str = SortOrder.ASCENDING,
    ) -> None:
        self._x = np.asarray(x, dtype=np.float64).ravel().copy()
        self._y = np.asarray(y, dtype=np.float64).ravel().copy()
        if self._x.size != self._y.size:
            raise ValueError("x and y must have the same length.")
        self._strict_x = bool(strict_x)
        self._strict_y = bool(strict_y)
        self._x_order = SortOrder(x_order)
        self._y_order = SortOrder(y_order)

    @property
    def x(self) -> np.ndarray:
        return self._x.copy()

    @property
    def y(self) -> np.ndarray:
        return self._y.copy()

    @property
    def count(self) -> int:
        return int(self._x.size)

    def __len__(self) -> int:
        return self.count

    @property
    def strict_x(self) -> bool:
        return self._strict_x

    @property
    def strict_y(self) -> bool:
        return self._strict_y

    @property
    def x_order(self) -> SortOrder:
        return self._x_order

    @property
    def y_order(self) -> SortOrder:
        return self._y_order

    @property
    def is_valid(self) -> bool:
        record_corehydro("data.OrderedPairedData.is_valid")
        r = _toolbox_run(
            "paired_data",
            "is_valid",
            [self._x, self._y],
            {
                "strict_x": self._strict_x,
                "strict_y": self._strict_y,
                "order_x": _tok_order(self._x_order),
                "order_y": _tok_order(self._y_order),
            },
        )
        return bool(r["values"][0] != 0.0)

    def get_y_from_x(
        self,
        x: Any,
        x_transform: Transform | str = Transform.NONE,
        y_transform: Transform | str = Transform.NONE,
        extrapolation: Extrapolation | str = Extrapolation.NONE,
    ) -> Any:
        record_corehydro("data.OrderedPairedData.get_y_from_x")
        scalar = is_scalar_input(x)
        vals = np.atleast_1d(np.asarray(x, dtype=np.float64))
        out = ch.curve_interpolate(
            self._x,
            self._y,
            xout=vals.ravel(),
            x_transform=_tok_transform(x_transform),
            y_transform=_tok_transform(y_transform),
            extrapolation=_tok_extrap(extrapolation),
            order_x=_tok_order(self._x_order),
            order_y=_tok_order(self._y_order),
            strict_x=self._strict_x,
            strict_y=self._strict_y,
        )
        arr = np.asarray(out, dtype=np.float64)
        return float(arr[0]) if scalar else arr.reshape(vals.shape)

    def get_x_from_y(
        self,
        y: Any,
        x_transform: Transform | str = Transform.NONE,
        y_transform: Transform | str = Transform.NONE,
        extrapolation: Extrapolation | str = Extrapolation.NONE,
    ) -> Any:
        record_corehydro("data.OrderedPairedData.get_x_from_y")
        scalar = is_scalar_input(y)
        vals = np.atleast_1d(np.asarray(y, dtype=np.float64))
        out = ch.curve_interpolate(
            self._x,
            self._y,
            yout=vals.ravel(),
            x_transform=_tok_transform(x_transform),
            y_transform=_tok_transform(y_transform),
            extrapolation=_tok_extrap(extrapolation),
            order_x=_tok_order(self._x_order),
            order_y=_tok_order(self._y_order),
            strict_x=self._strict_x,
            strict_y=self._strict_y,
        )
        arr = np.asarray(out, dtype=np.float64)
        return float(arr[0]) if scalar else arr.reshape(vals.shape)

    def trapezoidal_area_under_y(self) -> float:
        record_corehydro("data.OrderedPairedData.area_under_y")
        return float(
            ch.curve_area(
                self._x,
                self._y,
                under="y",
                order_x=_tok_order(self._x_order),
                order_y=_tok_order(self._y_order),
                strict_x=self._strict_x,
                strict_y=self._strict_y,
            )
        )
