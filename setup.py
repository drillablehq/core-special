"""Build configuration for core-special native C99 extension (zero runtime cc)."""
from __future__ import annotations

import platform
import sys
from setuptools import Extension, setup

extra_compile_args: list[str] = []
libraries: list[str] = []

if sys.platform == "win32":
    extra_compile_args = ["/O2", "/fp:precise", "/fp:contract-"]
else:
    extra_compile_args = ["-std=c99", "-O3", "-ffp-contract=off", "-Wall", "-Wextra"]
    if platform.machine().lower() in ("x86_64", "amd64"):
        extra_compile_args.append("-mfma")
    libraries = ["m"]

ext_modules = [
    Extension(
        name="core_special._core_special_ext",
        sources=["src/core_special/_core_special_ext.c"],
        include_dirs=["include"],
        extra_compile_args=extra_compile_args,
        libraries=libraries,
    )
]

setup(ext_modules=ext_modules)
