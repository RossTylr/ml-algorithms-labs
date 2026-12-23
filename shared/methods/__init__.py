"""shared.methods — the from-scratch implementations the notebooks demonstrate, one module per Tier-1 method family.

A notebook's by-hand and experiment cells call these, so the maths lives here once, with a test, and not in a notebook.
Every public function carries the three registers in its docstring (🗣️ Plain · 💻 Developer · 🔬 Technical) and a
"Hand-derived:" example that tests/test_methods.py asserts. A builder may add a function when a notebook needs one,
with its docstring and its test, in the same commit.

Every module in this folder is found and imported here, so adding a module never edits this file: two build lanes
that each add one merge without meeting in it (HARNESS.md T2). FAMILIES lists them, in name order.

    from shared.methods import linalg, regression, topics
    linalg.cosine_similarity([1, 0], [1, 1])      # 0.7071…
"""
import importlib as _importlib
import pkgutil as _pkgutil

__all__ = sorted(m.name for m in _pkgutil.iter_modules(__path__) if not m.name.startswith("_"))
globals().update({_n: _importlib.import_module(f"{__name__}.{_n}") for _n in __all__})
FAMILIES = tuple(__all__)
