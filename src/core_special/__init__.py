"""Python/NumPy drop-in wrapper for `core-special` C99 kernels (`hyp1f1`, `hyperu`, `gammaincc`, `jv`, `betainc`).

Uses a prebuilt native CPython C99 extension (`_core_special_ext`) with zero runtime
C compiler invocations, zero `ctypes` overhead, zero `libm` transcendentals, and
100% cross-CPU IEEE-754 bit-identity.
"""
from __future__ import annotations

from typing import Tuple, Union
import numpy as np

from . import _core_special_ext as _ext

STATUS_OK: int = _ext.STATUS_OK
STATUS_DOMAIN_UNSUPPORTED: int = _ext.STATUS_DOMAIN_UNSUPPORTED
STATUS_OVERFLOW: int = _ext.STATUS_OVERFLOW
STATUS_UNDERFLOW: int = _ext.STATUS_UNDERFLOW
STATUS_NAN_INPUT: int = _ext.STATUS_NAN_INPUT

ArrayOrFloat = Union[float, np.ndarray]
CheckedReturn = Union[ArrayOrFloat, Tuple[ArrayOrFloat, Union[int, np.ndarray]]]


def _eval_3(
    a: ArrayOrFloat,
    b: ArrayOrFloat,
    c: ArrayOrFloat,
    scalar_fn,
    batch_fn,
    return_status: bool = False,
) -> CheckedReturn:
    if np.ndim(a) == 0 and np.ndim(b) == 0 and np.ndim(c) == 0:
        if return_status:
            val, st = scalar_fn(float(a), float(b), float(c), True)
            return float(val), int(st)
        return float(scalar_fn(float(a), float(b), float(c), False))
    aa, bb, cc = np.broadcast_arrays(
        np.asarray(a, dtype=np.float64),
        np.asarray(b, dtype=np.float64),
        np.asarray(c, dtype=np.float64),
    )
    a_c = np.ascontiguousarray(aa.ravel(), dtype=np.float64)
    b_c = np.ascontiguousarray(bb.ravel(), dtype=np.float64)
    c_c = np.ascontiguousarray(cc.ravel(), dtype=np.float64)
    out = np.empty(a_c.size, dtype=np.float64)
    if return_status:
        st_arr = np.empty(a_c.size, dtype=np.uint8)
        batch_fn(a_c, b_c, c_c, out, st_arr)
        return out.reshape(aa.shape), st_arr.reshape(aa.shape)
    batch_fn(a_c, b_c, c_c, out)
    return out.reshape(aa.shape)


def _eval_2(
    a: ArrayOrFloat,
    b: ArrayOrFloat,
    scalar_fn,
    batch_fn,
    return_status: bool = False,
) -> CheckedReturn:
    if np.ndim(a) == 0 and np.ndim(b) == 0:
        if return_status:
            val, st = scalar_fn(float(a), float(b), True)
            return float(val), int(st)
        return float(scalar_fn(float(a), float(b), False))
    aa, bb = np.broadcast_arrays(
        np.asarray(a, dtype=np.float64),
        np.asarray(b, dtype=np.float64),
    )
    a_c = np.ascontiguousarray(aa.ravel(), dtype=np.float64)
    b_c = np.ascontiguousarray(bb.ravel(), dtype=np.float64)
    out = np.empty(a_c.size, dtype=np.float64)
    if return_status:
        st_arr = np.empty(a_c.size, dtype=np.uint8)
        batch_fn(a_c, b_c, out, st_arr)
        return out.reshape(aa.shape), st_arr.reshape(aa.shape)
    batch_fn(a_c, b_c, out)
    return out.reshape(aa.shape)


def hyp1f1(
    a: ArrayOrFloat,
    b: ArrayOrFloat,
    z: ArrayOrFloat,
    *,
    mode: str = "exact",
    return_status: bool = False,
) -> CheckedReturn:
    """Evaluate confluent hypergeometric M(a, b, z) with optional per-element status byte."""
    if mode == "exact":
        return _eval_3(a, b, z, _ext.hyp1f1_exact_scalar, _ext.hyp1f1_exact_batch, return_status)
    if mode == "fast":
        return _eval_3(a, b, z, _ext.hyp1f1_fast_scalar, _ext.hyp1f1_fast_batch, return_status)
    raise ValueError(f"Unknown mode={mode!r}; expected 'exact' or 'fast'")


def hyperu(
    a: ArrayOrFloat,
    b: ArrayOrFloat,
    x: ArrayOrFloat,
    *,
    return_status: bool = False,
) -> CheckedReturn:
    """Evaluate Tricomi confluent hypergeometric U(a, b, x) with optional status byte."""
    return _eval_3(a, b, x, _ext.hyperu_scalar, _ext.hyperu_batch, return_status)


def gammainc(
    a: ArrayOrFloat,
    x: ArrayOrFloat,
    *,
    return_status: bool = False,
) -> CheckedReturn:
    """Evaluate lower regularized incomplete gamma P(a, x) with optional status byte."""
    return _eval_2(a, x, _ext.gammainc_scalar, _ext.gammainc_batch, return_status)


def gammaincc(
    a: ArrayOrFloat,
    x: ArrayOrFloat,
    *,
    return_status: bool = False,
) -> CheckedReturn:
    """Evaluate upper regularized incomplete gamma Q(a, x) with optional status byte."""
    return _eval_2(a, x, _ext.gammaincc_scalar, _ext.gammaincc_batch, return_status)


def gammaincinv(
    a: ArrayOrFloat,
    p: ArrayOrFloat,
    *,
    return_status: bool = False,
) -> CheckedReturn:
    """Evaluate monotone, zero-drift inverse lower regularized incomplete gamma P^{-1}(a, p)."""
    return _eval_2(a, p, _ext.gammaincinv_scalar, _ext.gammaincinv_batch, return_status)


def gammainccinv(
    a: ArrayOrFloat,
    q: ArrayOrFloat,
    *,
    return_status: bool = False,
) -> CheckedReturn:
    """Evaluate monotone, zero-drift inverse upper regularized incomplete gamma Q^{-1}(a, q)."""
    return _eval_2(a, q, _ext.gammainccinv_scalar, _ext.gammainccinv_batch, return_status)


def jv(
    v: ArrayOrFloat,
    x: ArrayOrFloat,
    *,
    return_status: bool = False,
) -> CheckedReturn:
    """Evaluate Bessel function of the first kind J_v(x) with optional status byte."""
    return _eval_2(v, x, _ext.jv_scalar, _ext.jv_batch, return_status)


def betainc(
    a: ArrayOrFloat,
    b: ArrayOrFloat,
    x: ArrayOrFloat,
    *,
    return_status: bool = False,
) -> CheckedReturn:
    """Evaluate regularized incomplete beta I_x(a, b) (a, b up to 1e12) with optional status byte."""
    return _eval_3(a, b, x, _ext.betainc_scalar, _ext.betainc_batch, return_status)


def betaincinv(
    a: ArrayOrFloat,
    b: ArrayOrFloat,
    p: ArrayOrFloat,
    *,
    return_status: bool = False,
) -> CheckedReturn:
    """Evaluate monotone, zero-drift inverse regularized incomplete beta I^{-1}_p(a, b)."""
    return _eval_3(a, b, p, _ext.betaincinv_scalar, _ext.betaincinv_batch, return_status)


__all__ = [
    "hyp1f1",
    "hyperu",
    "gammainc",
    "gammaincc",
    "gammaincinv",
    "gammainccinv",
    "jv",
    "betainc",
    "betaincinv",
    "STATUS_OK",
    "STATUS_DOMAIN_UNSUPPORTED",
    "STATUS_OVERFLOW",
    "STATUS_UNDERFLOW",
    "STATUS_NAN_INPUT",
]
