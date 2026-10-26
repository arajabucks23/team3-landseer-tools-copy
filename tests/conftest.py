"""Shared fixtures: a throwaway repos/ folder holding small repos shaped like the defense repos we adapt."""

import importlib
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools import patch_store, patch_utils   # noqa: E402

# tools/__init__.py rebinds `tools.add_model` to the tool object, so fetch the module itself
add_model_module = importlib.import_module("tools.add_model")

# Shaped like models/ in https://github.com/pranavj834/NIPS2022_EP_BNP, with tiny networks.
EP_BNP_FILES = {
    "models/__init__.py": """\
from .resnet import resnet18
from .resnet20 import resnet20
import torch.nn as nn


def get_model(model, num_classes, norm_layer=nn.BatchNorm2d):
    if model == 'resnet18':
        return resnet18(num_classes, norm_layer=norm_layer)
    elif model == 'resnet20':
        return resnet20(num_classes, norm_layer=norm_layer)
    else:
        raise
""",
    "models/resnet.py": """\
import torch.nn as nn


def resnet18(num_classes=10, norm_layer=nn.BatchNorm2d):
    return nn.Sequential(nn.Conv2d(3, 8, 3, padding=1, bias=False), norm_layer(8), nn.ReLU(),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(8, num_classes))
""",
    "models/resnet20.py": """\
import torch.nn as nn


def _net(width, num_classes, norm_layer):
    return nn.Sequential(nn.Conv2d(3, width, 3, padding=1, bias=False), norm_layer(width), nn.ReLU(),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(width, num_classes))


def resnet20(num_classes=10, norm_layer=nn.BatchNorm2d):
    return _net(16, num_classes, norm_layer)


def resnet32(num_classes=10, norm_layer=nn.BatchNorm2d):
    return _net(16, num_classes, norm_layer)


def resnet44(num_classes=10, norm_layer=nn.BatchNorm2d):
    return _net(16, num_classes, norm_layer)
""",
    "train.py": """\
import argparse

from models import get_model

parser = argparse.ArgumentParser()
parser.add_argument('--model', default='resnet18')
""",
}


@pytest.fixture
def repos(tmp_path, monkeypatch):
    """An empty repos/ folder that the tools and the patch workflow use instead of the real one."""
    folder = tmp_path / "repos"
    folder.mkdir()
    monkeypatch.setattr(add_model_module, "REPOS_DIR", folder)
    monkeypatch.setattr(patch_utils, "REPOS_DIR", folder)
    for record in patch_store.list_pending_patches():
        patch_store.reject_patch(record.patch_id)
    yield folder
    for record in patch_store.list_pending_patches():
        patch_store.reject_patch(record.patch_id)


def make_repo(repos, name, files):
    for rel, text in files.items():
        path = repos / name / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(text, bytes):
            path.write_bytes(text)
        else:
            path.write_text(text, encoding="utf-8")
    return repos / name


@pytest.fixture
def ep_bnp(repos):
    return make_repo(repos, "ep_bnp", EP_BNP_FILES)
