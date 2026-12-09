"""Offline egységtesztek a SpecAugment, partial unfreeze és összehasonlító ábrához."""

import sys
from pathlib import Path

import pytest
import torch

from ecg_project.models.spectrogram_resnet import SpectrogramResNet18, apply_spec_augment

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_experiments import plot_val_experiment_summary


def test_apply_spec_augment_preserves_shape_dtype_and_masks_without_mutating() -> None:
    torch.manual_seed(42)
    spec = torch.ones((2, 3, 64, 64), dtype=torch.float32)
    original = spec.clone()

    augmented = apply_spec_augment(spec, max_freq_mask=16, max_time_mask=20)

    assert augmented.shape == spec.shape
    assert augmented.dtype == spec.dtype
    assert torch.equal(spec, original)
    assert (augmented <= spec).all()
    assert (augmented == 0.0).any()


@pytest.mark.parametrize(
    ("bad_spec", "max_freq", "max_time"),
    [
        (torch.ones((3, 64, 64)), 16, 20),
        (torch.ones((2, 3, 64, 64)), -1, 20),
        (torch.ones((2, 3, 64, 64)), 16, -1),
    ],
)
def test_apply_spec_augment_invalid_args_raise(
    bad_spec: torch.Tensor,
    max_freq: int,
    max_time: int,
) -> None:
    with pytest.raises(ValueError):
        apply_spec_augment(bad_spec, max_freq_mask=max_freq, max_time_mask=max_time)


def test_spectrogram_resnet18_spec_augment_train_and_eval_modes() -> None:
    torch.manual_seed(42)
    model = SpectrogramResNet18(
        num_classes=4,
        pretrained=False,
        image_size=(64, 64),
        spec_augment=True,
    )
    x = torch.randn(2, 1, 1024, dtype=torch.float32)

    model.train()
    train_logits = model(x)
    assert train_logits.shape == (2, 4)
    assert torch.isfinite(train_logits).all()

    model.eval()
    with torch.no_grad():
        eval_logits_a = model(x)
        eval_logits_b = model(x)
    assert eval_logits_a.shape == (2, 4)
    assert torch.isfinite(eval_logits_a).all()
    assert torch.allclose(eval_logits_a, eval_logits_b)


def test_spectrogram_resnet18_unfreeze_layers_and_invalid_name() -> None:
    model = SpectrogramResNet18(num_classes=4, pretrained=False, freeze_backbone=False)
    model.unfreeze_layers(["layer3", "layer4"])

    assert all(not p.requires_grad for p in model.backbone.conv1.parameters())
    assert all(not p.requires_grad for p in model.backbone.layer1.parameters())
    assert all(not p.requires_grad for p in model.backbone.layer2.parameters())
    assert all(p.requires_grad for p in model.backbone.layer3.parameters())
    assert all(p.requires_grad for p in model.backbone.layer4.parameters())
    assert all(p.requires_grad for p in model.backbone.fc.parameters())

    with pytest.raises(ValueError):
        model.unfreeze_layers(["layer3", "nonexistent_layer"])


def test_plot_val_experiment_summary_creates_valid_png(tmp_path: Path) -> None:
    summary_rows: list[dict[str, object]] = [
        {"name": "Baseline (RF)", "val_accuracy": 0.694, "val_macro_f1": 0.586},
        {"name": "ResNet18 Partial + SpecAug", "val_accuracy": 0.831, "val_macro_f1": 0.761},
        {"name": "ResNet+BiGRU (AdamW + Aug)", "val_accuracy": 0.854, "val_macro_f1": 0.783},
    ]
    out_path = tmp_path / "val_experiments_comparison.png"

    returned = plot_val_experiment_summary(summary_rows, out_path, target_accuracy=0.80)

    assert returned == out_path
    assert out_path.is_file()
    header = out_path.read_bytes()[:8]
    assert header == b"\x89PNG\r\n\x1a\n"

    with pytest.raises(ValueError):
        plot_val_experiment_summary([], tmp_path / "empty.png")
