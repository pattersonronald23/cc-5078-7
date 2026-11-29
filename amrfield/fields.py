"""解析标量场：节点真值与单元平均真值成对提供。

每个场都显式实现两种语义：
- node:        f 在节点坐标上的点值；
- cell_average: f 在单元上的体积/面积平均 (1/|C|) ∫_C f dx，
  用解析积分而非对节点值简单平均，避免把两种语义的误差混在一起。
"""

from __future__ import annotations

from enum import Enum

import numpy as np


class Semantics(str, Enum):
    NODE = "node"
    CELL_AVERAGE = "cell_average"


class AnalyticField:
    """解析场基类。ndim 为支持的维度；方法对形状 (..., ndim) 的坐标批量求值。"""

    name = "base"

    def __init__(self, ndim: int) -> None:
        if ndim not in (2, 3):
            raise ValueError("仅支持 2D/3D")
        self.ndim = ndim

    def node_value(self, coords: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def cell_average(self, lowers: np.ndarray, uppers: np.ndarray) -> np.ndarray:
        """lowers/uppers 形状 (M, ndim)，返回每个盒子上的解析平均 (M,)。"""
        raise NotImplementedError

    # -- 便利方法 -----------------------------------------------------------
    def sample_grid(self, coords: np.ndarray, semantics: Semantics) -> np.ndarray:
        if semantics == Semantics.NODE:
            return self.node_value(coords)
        raise ValueError("网格坐标只对应节点语义；单元平均请用 block 采样接口")


class TrigField(AnalyticField):
    """f = prod_d sin(2π x_d)，单元平均可逐轴解析积分。

    平滑、在域边界为零，适合检查跨层连续插值与积分守恒。
    """

    name = "trig"

    def node_value(self, coords: np.ndarray) -> np.ndarray:
        coords = np.asarray(coords, dtype=np.float64)
        return np.prod(np.sin(2.0 * np.pi * coords), axis=-1)

    def cell_average(self, lowers: np.ndarray, uppers: np.ndarray) -> np.ndarray:
        lowers = np.asarray(lowers, dtype=np.float64)
        uppers = np.asarray(uppers, dtype=np.float64)
        # ∫_a^b sin(2πx) dx / (b-a) = (cos(2πa)-cos(2πb)) / (2π(b-a))
        per_axis = (np.cos(2 * np.pi * lowers) - np.cos(2 * np.pi * uppers)) / (
            2 * np.pi * (uppers - lowers))
        return np.prod(per_axis, axis=-1)

    def integral_box(self, lowers: np.ndarray, uppers: np.ndarray) -> np.ndarray:
        """盒子上的解析积分，供守恒核对。"""
        lowers = np.asarray(lowers, dtype=np.float64)
        uppers = np.asarray(uppers, dtype=np.float64)
        per_axis = (np.cos(2 * np.pi * lowers) - np.cos(2 * np.pi * uppers)) / (
            2 * np.pi)
        return np.prod(per_axis, axis=-1)


class GaussianField(AnalyticField):
    """各向同性高斯包，中心在域中部；单元平均用误差函数逐轴解析积分。"""

    name = "gaussian"

    def __init__(self, ndim: int, center: float | tuple[float, ...] = 0.5,
                 sigma: float = 0.12, amplitude: float = 1.0) -> None:
        super().__init__(ndim)
        if np.isscalar(center):
            center = (float(center),) * ndim  # type: ignore[arg-type]
        self.center = np.asarray(center, dtype=np.float64)
        if self.center.shape != (ndim,):
            raise ValueError("center 形状与 ndim 不一致")
        self.sigma = float(sigma)
        self.amplitude = float(amplitude)

    def node_value(self, coords: np.ndarray) -> np.ndarray:
        coords = np.asarray(coords, dtype=np.float64)
        r2 = np.sum((coords - self.center) ** 2, axis=-1)
        return self.amplitude * np.exp(-r2 / (2 * self.sigma ** 2))

    def _one_d_mass(self, lowers: np.ndarray, uppers: np.ndarray) -> np.ndarray:
        """场 A·exp(-(x-c)^2/2σ^2)（未归一化）在各轴 [a,b] 上的一维积分。

        ∫_a^b exp(-(x-c)^2/2σ^2) dx
          = σ√(π/2)·[erf((b-c)/(√2σ)) - erf((a-c)/(√2σ))]
        """
        from math import erf
        s = self.sigma * np.sqrt(2.0)
        erf_vec = np.vectorize(erf, otypes=[np.float64])
        factor = self.sigma * np.sqrt(np.pi / 2.0)
        return factor * (erf_vec((uppers - self.center) / s)
                         - erf_vec((lowers - self.center) / s))

    def cell_average(self, lowers: np.ndarray, uppers: np.ndarray) -> np.ndarray:
        lowers = np.asarray(lowers, dtype=np.float64)
        uppers = np.asarray(uppers, dtype=np.float64)
        box_integral = self.amplitude * np.prod(
            self._one_d_mass(lowers, uppers), axis=-1)
        volume = np.prod(uppers - lowers, axis=-1)
        return box_integral / volume

    def integral_box(self, lowers: np.ndarray, uppers: np.ndarray) -> np.ndarray:
        lowers = np.asarray(lowers, dtype=np.float64)
        uppers = np.asarray(uppers, dtype=np.float64)
        return self.amplitude * np.prod(
            self._one_d_mass(lowers, uppers), axis=-1)


class QuadraticField(AnalyticField):
    """f = sum_d x_d^2 + c，多项式场，单元平均有闭式结果且全域积分可手算。

    1D 上 x^2 在 [a,b] 的平均为 (a^2 + ab + b^2)/3。
    """

    name = "quadratic"

    def __init__(self, ndim: int, const: float = 0.1) -> None:
        super().__init__(ndim)
        self.const = float(const)

    def node_value(self, coords: np.ndarray) -> np.ndarray:
        coords = np.asarray(coords, dtype=np.float64)
        return np.sum(coords ** 2, axis=-1) + self.const

    def cell_average(self, lowers: np.ndarray, uppers: np.ndarray) -> np.ndarray:
        lowers = np.asarray(lowers, dtype=np.float64)
        uppers = np.asarray(uppers, dtype=np.float64)
        per_axis = (lowers ** 2 + lowers * uppers + uppers ** 2) / 3.0
        # sum_d (x_d^2 的平均) + 常数
        return np.sum(per_axis, axis=-1) + self.const

    def integral_box(self, lowers: np.ndarray, uppers: np.ndarray) -> np.ndarray:
        lowers = np.asarray(lowers, dtype=np.float64)
        uppers = np.asarray(uppers, dtype=np.float64)
        vol = np.prod(uppers - lowers, axis=-1)
        return self.cell_average(lowers, uppers) * vol
