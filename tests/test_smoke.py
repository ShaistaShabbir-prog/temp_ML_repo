import importlib

def test_import():
    assert importlib.import_module('template_ml_repo.cli')
