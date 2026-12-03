"""``awesomepmc``: import name matching the distribution, an alias of :mod:`pmcprg`.

``import awesomepmc`` and ``import awesomepmc.<module>`` return the very same module objects as ``pmcprg`` /
``pmcprg.<module>`` (same classes, so ``isinstance`` checks behave the same). ``pmcprg`` remains the package
where the code lives; both names are supported.
"""

import importlib
import importlib.abc
import importlib.util
import sys

import pmcprg as _pmcprg


class _AliasFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Resolve ``awesomepmc.<x>`` to the (already or freshly imported) ``pmcprg.<x>`` module."""

    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith("awesomepmc."):
            return importlib.util.spec_from_loader(fullname, self, is_package=True)
        return None

    def create_module(self, spec):
        return importlib.import_module("pmcprg" + spec.name[len("awesomepmc"):])

    def exec_module(self, module):  # the target module is already executed
        pass


if not any(isinstance(f, _AliasFinder) for f in sys.meta_path):
    sys.meta_path.insert(0, _AliasFinder())

sys.modules["awesomepmc"] = _pmcprg
