import importlib

def test_import_and_app():
    cli = importlib.import_module('temp_ml.cli')
    assert hasattr(cli, 'app')
