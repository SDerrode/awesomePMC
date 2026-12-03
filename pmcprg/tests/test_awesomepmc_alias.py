"""``awesomepmc`` is an alias of ``pmcprg``: same modules, same classes, no warning."""

import importlib
import warnings


def test_awesomepmc_alias_returns_the_same_modules():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        awesomepmc = importlib.import_module("awesomepmc")
        alias = importlib.import_module("awesomepmc.copulas")
    import pmcprg
    import pmcprg.copulas as real

    assert awesomepmc is pmcprg
    assert alias is real
    assert alias.CopulaGaussian is real.CopulaGaussian
