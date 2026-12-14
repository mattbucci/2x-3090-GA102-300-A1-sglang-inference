#!/usr/bin/env python3
"""The package each SWE-bench repo ships: its import names and its distribution names.

One table for the two places that need it (issue #49). docker_rollout.py hands
the names to the in-container copy mask (mask_copies.py — the staged script
carries no table, so nothing in the sandbox lists the benchmark's repos), and
audit_leakage.py uses them to recognise a read of a second installed copy.
Distribution names are matched case-insensitively with `-` and `_` equal.
"""
from __future__ import annotations

# repo -> (import names, distribution names)
REPO_PACKAGES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "astropy/astropy": (("astropy",), ("astropy",)),
    "django/django": (("django",), ("django",)),
    "matplotlib/matplotlib": (("matplotlib", "mpl_toolkits"), ("matplotlib", "matplotlib-base")),
    "mwaskom/seaborn": (("seaborn",), ("seaborn", "seaborn-base")),
    "pallets/flask": (("flask",), ("flask",)),
    "psf/requests": (("requests",), ("requests",)),
    "pydata/xarray": (("xarray",), ("xarray",)),
    "pylint-dev/pylint": (("pylint",), ("pylint",)),
    "pytest-dev/pytest": (("_pytest", "pytest"), ("pytest",)),
    "scikit-learn/scikit-learn": (("sklearn",), ("scikit-learn",)),
    "sphinx-doc/sphinx": (("sphinx",), ("sphinx",)),
    "sympy/sympy": (("sympy",), ("sympy",)),
}


def package_names(repo_or_instance: str) -> tuple[tuple[str, ...], tuple[str, ...]] | None:
    """(import names, distribution names) for a repo (`psf/requests`) or an
    instance id (`psf__requests-1963`); None for a repo the table does not know."""
    key = repo_or_instance
    if "/" not in key:
        key = key.rsplit("-", 1)[0].replace("__", "/")
    return REPO_PACKAGES.get(key)
