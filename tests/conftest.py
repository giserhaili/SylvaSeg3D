import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest
import torch


SOURCE_ROOT = Path(__file__).parents[1] / 'code' / 'oneformer3d'


@pytest.fixture
def load_source_module(monkeypatch):
    loaded_modules = []

    def load(module_name, dependencies=None):
        for dependency_name, dependency in (dependencies or {}).items():
            monkeypatch.setitem(sys.modules, dependency_name, dependency)

        qualified_name = f'_sylvaseg3d_tests_{module_name}_{len(loaded_modules)}'
        spec = importlib.util.spec_from_file_location(
            qualified_name, SOURCE_ROOT / f'{module_name}.py')
        module = importlib.util.module_from_spec(spec)
        sys.modules[qualified_name] = module
        loaded_modules.append(qualified_name)
        spec.loader.exec_module(module)
        return module

    yield load

    for module_name in loaded_modules:
        sys.modules.pop(module_name, None)


@pytest.fixture
def torch_cluster_stub():
    module = ModuleType('torch_cluster')
    module.fps = lambda features, batch, ratio: features.new_tensor(
        [3, 1, 2], dtype=torch.long)
    return module
