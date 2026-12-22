"""Tests for tools/add_model.py and the patch review step that applies its changes.

Run from the project root: python -m pytest tests
"""

import subprocess
import sys

import pytest

from tools import add_model
from tools.patch_review import review_pending_patches

from conftest import make_repo

pytest.importorskip("torch")   # add_model builds every proposed model with PyTorch


SID = "test-session"


def propose(repo, model, **kwargs):
    return add_model.invoke({"repo_name": repo, "model_name": model, "session_id": SID, **kwargs})


def approve():
    return review_pending_patches(ask=lambda question: "y", session_id=SID)


def reject():
    return review_pending_patches(ask=lambda question: "n", session_id=SID)


def build(root, *models):
    """Builds models through the repo's own get_model() in a separate Python process."""
    script = ("import torch\nfrom models import get_model\n"
              f"for m in {list(models)!r}:\n"
              "    print(m, tuple(get_model(m, 10).eval()(torch.randn(2, 3, 32, 32)).shape))\n")
    result = subprocess.run([sys.executable, "-c", script], cwd=root, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    return result.stdout


DENSENET_CODE = """\
import torch.nn as nn


def densenet121(num_classes=10, norm_layer=nn.BatchNorm2d):
    return nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), norm_layer(8), nn.ReLU(),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(8, num_classes))
"""


# ---------- proposing ----------

def test_already_supported_model_changes_nothing(ep_bnp):
    out = propose("ep_bnp", "resnet18")
    assert "already supported" in out
    assert approve() == ""                      # nothing pending


def test_existing_unregistered_function_is_only_registered(ep_bnp):
    out = propose("ep_bnp", "resnet32")
    assert out.startswith("PROPOSED")
    assert "already defined at models/resnet20.py" in out
    assert "+from .resnet20 import resnet32" in out
    assert "+    elif model == 'resnet32':" in out
    assert "+        return resnet32(num_classes, norm_layer=norm_layer)" in out
    assert "Smoke test: passed" in out and "built through norm_layer" in out
    assert "--model resnet32" in out


def test_template_model_adds_new_file(ep_bnp):
    out = propose("ep_bnp", "vgg11")
    assert "built-in template" in out and "models/vgg.py (new file)" in out
    assert "Smoke test: passed" in out


def test_unknown_model_explains_what_code_to_supply(ep_bnp):
    out = propose("ep_bnp", "densenet121")
    assert out.startswith("Error") and "no built-in template" in out
    assert "norm_layer(num_features)" in out
    assert "resnet18(num_classes, norm_layer=norm_layer)" in out


def test_supplied_code_is_saved_and_registered(ep_bnp):
    out = propose("ep_bnp", "densenet121", code=DENSENET_CODE)
    assert out.startswith("PROPOSED") and "models/densenet121.py (new file)" in out


def test_supplied_code_that_ignores_norm_layer_is_refused(ep_bnp):
    bad = DENSENET_CODE.replace("norm_layer(8)", "nn.BatchNorm2d(8)")
    out = propose("ep_bnp", "densenet121", code=bad)
    assert out.startswith("Error") and "ignore norm_layer" in out
    assert approve() == ""


def test_proposing_never_writes_the_repo(ep_bnp):
    before = {p: p.read_bytes() for p in ep_bnp.rglob("*.py")}
    propose("ep_bnp", "vgg11")
    assert {p: p.read_bytes() for p in ep_bnp.rglob("*.py")} == before


def test_second_proposal_waits_for_the_first_review(ep_bnp):
    propose("ep_bnp", "resnet32")
    out = propose("ep_bnp", "resnet44")
    assert out.startswith("Error") and "waiting for review" in out


# ---------- reviewing ----------

def test_rejected_changes_are_not_written(ep_bnp):
    before = (ep_bnp / "models/__init__.py").read_bytes()
    propose("ep_bnp", "resnet44")
    assert "rejected" in reject()
    assert (ep_bnp / "models/__init__.py").read_bytes() == before


def test_approved_models_build_from_the_real_repo(ep_bnp):
    propose("ep_bnp", "vgg11")
    assert "applied ep_bnp/models/vgg.py" in approve()
    propose("ep_bnp", "resnet32")
    approve()
    propose("ep_bnp", "densenet121", code=DENSENET_CODE)
    approve()
    out = build(ep_bnp, "resnet18", "resnet20", "resnet32", "vgg11", "densenet121")
    assert out.count("(2, 10)") == 5


# ---------- other repo styles and bad input ----------

def test_attribute_variable_double_quotes_and_assignment_branches(repos):
    make_repo(repos, "syn", {
        "nets/__init__.py": "",
        "nets/small.py": ("import torch.nn as nn\n\n\ndef small_cnn(n_classes):\n"
                          "    return nn.Sequential(nn.Flatten(), nn.Linear(3 * 32 * 32, n_classes))\n\n\n"
                          "def tiny_cnn(n_classes):\n"
                          "    return nn.Sequential(nn.Flatten(), nn.Linear(3 * 32 * 32, n_classes))\n"),
        "build.py": ("from nets.small import small_cnn\n\n\ndef build_net(args):\n"
                     "    if args.arch == \"small\":\n        net = small_cnn(args.n_classes)\n"
                     "    if args.dataset == \"cifar10\":\n        net = small_cnn(10)\n    return net\n"),
    })
    out = propose("syn", "tiny_cnn")
    assert "+from nets.small import tiny_cnn" in out
    assert '+    elif args.arch == "tiny_cnn":' in out
    assert "+        net = tiny_cnn(args.n_classes)" in out
    assert "Smoke test: passed" in out


def test_repo_without_model_selection_is_reported(repos):
    make_repo(repos, "plain", {"train.py": "print('one fixed model')\n"})
    out = propose("plain", "vgg11")
    assert out.startswith("Error") and "no model-selection code" in out


@pytest.mark.parametrize("repo_name", ["missing", "../ep_bnp", ""])
def test_bad_repo_names_are_rejected(ep_bnp, repo_name):
    assert propose(repo_name, "vgg11").startswith("Error")
