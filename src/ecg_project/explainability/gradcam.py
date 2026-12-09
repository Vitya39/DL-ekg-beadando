"""1D és 2D Grad-CAM számítás és vizualizáció EKG osztályozó modellekhez."""

from math import ceil
from pathlib import Path

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ecg_project.models.spectrogram_resnet import signal_to_spectrogram


def _validate_single_signal_tensor(signal_tensor: torch.Tensor) -> None:
    """Ellenőrzi, hogy a bemenet egyetlen `[1, 1, L]` alakú EKG tenzor-e."""
    if (
        signal_tensor.ndim != 3
        or signal_tensor.shape[0] != 1
        or signal_tensor.shape[1] != 1
        or signal_tensor.shape[2] == 0
    ):
        raise ValueError(
            "A signal_tensor alakjának [1, 1, L]-nek kell lennie (L > 0), "
            f"kapott: {tuple(signal_tensor.shape)}."
        )


def _normalize_cam(cam: torch.Tensor) -> np.ndarray:
    """[0.0, 1.0] tartományba skáláz egy nemnegatív CAM tenzort (0 max esetén biztonságos)."""
    cam_np = cam.detach().cpu().numpy().astype(np.float32)
    max_val = float(cam_np.max())
    if max_val > 0.0:
        cam_np = cam_np / max_val
    return np.clip(cam_np, 0.0, 1.0).astype(np.float32)


def compute_gradcam_1d(
    model: nn.Module,
    target_layer: nn.Module,
    signal_tensor: torch.Tensor,
    target_class: int | None = None,
) -> tuple[np.ndarray, int, float]:
    """1D Grad-CAM fontossági térképet számol egyetlen `[1, 1, L]` EKG jelre.

    A `torch.backends.cudnn.flags(enabled=False)` kontextus biztosítja, hogy a
    GRU visszaterjesztése `eval()` módban CUDA-n is hibamentesen fusson, miközben
    a BatchNorm és Dropout determinisztikus marad.

    Args:
        model: Kiértékelendő 1D PyTorch modell (pl. `ResNetBiGRU`).
        target_layer: A cél konvolúciós réteg/blokk (pl. `model.encoder[-1]`).
        signal_tensor: `[1, 1, L]` alakú bemeneti tenzor a modell eszközén.
        target_class: Opcionális cél osztályindex; `None` esetén az argmax osztály.

    Returns:
        `(cam_1d, class_idx, confidence)` hármas, ahol `cam_1d` alakja `(L,)`
        `float32` tömb `[0.0, 1.0]` értékekkel.
    """
    _validate_single_signal_tensor(signal_tensor)

    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def _forward_hook(_module: nn.Module, _inputs: tuple[object, ...], output: torch.Tensor) -> None:
        activations.append(output)

    def _backward_hook(
        _module: nn.Module,
        _grad_input: tuple[torch.Tensor | None, ...],
        grad_output: tuple[torch.Tensor | None, ...],
    ) -> None:
        if grad_output[0] is not None:
            gradients.append(grad_output[0])

    was_training = model.training
    fwd_handle = target_layer.register_forward_hook(_forward_hook)
    bwd_handle = target_layer.register_full_backward_hook(_backward_hook)

    try:
        model.eval()
        with torch.enable_grad(), torch.backends.cudnn.flags(enabled=False):
            x = signal_tensor.detach().clone().requires_grad_(True)
            logits = model(x)
            probs = torch.softmax(logits.detach(), dim=1)[0]
            class_idx = int(probs.argmax().item()) if target_class is None else int(target_class)
            if not (0 <= class_idx < logits.shape[1]):
                raise ValueError(
                    f"Érvénytelen target_class={class_idx} a(z) {logits.shape[1]} osztályhoz."
                )
            confidence = float(probs[class_idx].item())

            model.zero_grad(set_to_none=True)
            logits[0, class_idx].backward()

        if not activations or not gradients:
            raise RuntimeError("A célréteghez nem érkezett aktiváció vagy gradiens.")

        acts = activations[0].detach()
        grads = gradients[0].detach()
        weights = grads.mean(dim=-1, keepdim=True)
        cam = torch.relu((weights * acts).sum(dim=1, keepdim=True))
        cam_up = F.interpolate(
            cam,
            size=signal_tensor.shape[-1],
            mode="linear",
            align_corners=False,
        )[0, 0]
        return _normalize_cam(cam_up), class_idx, confidence
    finally:
        fwd_handle.remove()
        bwd_handle.remove()
        model.zero_grad(set_to_none=True)
        model.train(was_training)


def compute_gradcam_2d(
    model: nn.Module,
    target_layer: nn.Module,
    signal_tensor: torch.Tensor,
    target_class: int | None = None,
) -> tuple[np.ndarray, np.ndarray, int, float]:
    """2D Grad-CAM hőtérképet és spektrogramot számol `SpectrogramResNet18` modellhez.

    Args:
        model: 2D spektrogram-alapú PyTorch modell (pl. `SpectrogramResNet18`).
        target_layer: A cél 2D konvolúciós réteg (pl. `model.backbone.layer4`).
        signal_tensor: `[1, 1, L]` alakú bemeneti EKG tenzor a modell eszközén.
        target_class: Opcionális cél osztályindex; `None` esetén az argmax osztály.

    Returns:
        `(spec_2d, cam_2d, class_idx, confidence)` négyes, ahol mindkét tömb
        `(H, W)` alakú `float32`, és `cam_2d` értékei `[0.0, 1.0]` közé esnek.
    """
    _validate_single_signal_tensor(signal_tensor)

    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def _forward_hook(_module: nn.Module, _inputs: tuple[object, ...], output: torch.Tensor) -> None:
        activations.append(output)

    def _backward_hook(
        _module: nn.Module,
        _grad_input: tuple[torch.Tensor | None, ...],
        grad_output: tuple[torch.Tensor | None, ...],
    ) -> None:
        if grad_output[0] is not None:
            gradients.append(grad_output[0])

    was_training = model.training
    fwd_handle = target_layer.register_forward_hook(_forward_hook)
    bwd_handle = target_layer.register_full_backward_hook(_backward_hook)

    try:
        model.eval()
        fs = float(getattr(model, "fs", 300.0))
        image_size = tuple(getattr(model, "image_size", (128, 128)))

        with torch.no_grad():
            spec_3ch = signal_to_spectrogram(signal_tensor, fs=fs, image_size=image_size)
            spec_2d = spec_3ch[0, 0].detach().cpu().numpy().astype(np.float32)

        with torch.enable_grad():
            x = signal_tensor.detach().clone().requires_grad_(True)
            logits = model(x)
            probs = torch.softmax(logits.detach(), dim=1)[0]
            class_idx = int(probs.argmax().item()) if target_class is None else int(target_class)
            if not (0 <= class_idx < logits.shape[1]):
                raise ValueError(
                    f"Érvénytelen target_class={class_idx} a(z) {logits.shape[1]} osztályhoz."
                )
            confidence = float(probs[class_idx].item())

            model.zero_grad(set_to_none=True)
            logits[0, class_idx].backward()

        if not activations or not gradients:
            raise RuntimeError("A célréteghez nem érkezett aktiváció vagy gradiens.")

        acts = activations[0].detach()
        grads = gradients[0].detach()
        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * acts).sum(dim=1, keepdim=True))
        cam_up = F.interpolate(
            cam,
            size=(int(spec_2d.shape[0]), int(spec_2d.shape[1])),
            mode="bilinear",
            align_corners=False,
        )[0, 0]
        return spec_2d, _normalize_cam(cam_up), class_idx, confidence
    finally:
        fwd_handle.remove()
        bwd_handle.remove()
        model.zero_grad(set_to_none=True)
        model.train(was_training)


def plot_gradcam_1d_examples(
    examples: list[dict[str, object]],
    output_path: Path,
    fs: float = 300.0,
) -> Path:
    """4x1-es 1D Grad-CAM ábrát ment színes háttér-hőtérképpel az EKG görbe mögött.

    Args:
        examples: Példák listája `signal`, `cam`, `record_id`, `true_label`,
            `pred_label`, `confidence` kulcsokkal.
        output_path: A mentendő PNG fájl útvonala.
        fs: Mintavételezési frekvencia Hz-ben (> 0).

    Returns:
        A lementett PNG ábra útvonala.
    """
    if not examples:
        raise ValueError("Az examples lista nem lehet üres.")
    if fs <= 0.0:
        raise ValueError("Az fs értékének pozitívnak kell lennie.")

    n_items = len(examples)
    fig, axes_arr = plt.subplots(
        n_items,
        1,
        figsize=(11.5, max(3.2, 2.7 * n_items)),
        squeeze=False,
    )
    axes = axes_arr.ravel()
    last_im = None

    for idx, (ax, item) in enumerate(zip(axes, examples, strict=True)):
        signal = np.asarray(item["signal"], dtype=np.float32).ravel()
        cam = np.asarray(item["cam"], dtype=np.float32).ravel()
        duration_sec = float(len(signal)) / fs
        time_sec = np.arange(len(signal), dtype=np.float32) / fs

        y_min = float(signal.min())
        y_max = float(signal.max())
        span = max(y_max - y_min, 1.0)
        y_lo = y_min - 0.15 * span
        y_hi = y_max + 0.15 * span

        last_im = ax.imshow(
            cam[np.newaxis, :],
            cmap="YlOrRd",
            alpha=0.55,
            aspect="auto",
            vmin=0.0,
            vmax=1.0,
            extent=(0.0, duration_sec, y_lo, y_hi),
            origin="lower",
            zorder=1,
        )
        ax.plot(time_sec, signal, color="#111111", linewidth=0.95, zorder=2)
        ax.set_xlim(0.0, duration_sec)
        ax.set_ylim(y_lo, y_hi)
        ax.set_ylabel("Amplitúdó", fontsize=9.5)
        ax.set_title(
            f"Osztály: {item['true_label']} ({item['record_id']}) | "
            f"Predikció: {item['pred_label']} ({float(item['confidence']) * 100:.1f}%)",
            fontsize=10.5,
            fontweight="bold",
        )
        if idx == n_items - 1:
            ax.set_xlabel("Idő (mp)", fontsize=10)
        ax.grid(True, axis="x", linestyle=":", alpha=0.45, zorder=0)

    fig.suptitle("1D Grad-CAM magyarázatok – 1D ResNet + BiGRU", fontsize=13, y=0.985)
    fig.subplots_adjust(left=0.07, right=0.89, top=0.92, bottom=0.06, hspace=0.45)
    if last_im is not None:
        cax = fig.add_axes((0.91, 0.10, 0.02, 0.78))
        cbar = fig.colorbar(last_im, cax=cax)
        cbar.set_label("Grad-CAM fontosság", fontsize=10)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_gradcam_2d_examples(
    examples: list[dict[str, object]],
    output_path: Path,
    duration_sec: float = 9.0,
    max_freq_hz: float = 45.0,
) -> Path:
    """2x2-es 2D spektrogram + Grad-CAM overlay ábrát ment.

    Args:
        examples: Példák listája `spectrogram`, `cam`, `record_id`, `true_label`,
            `pred_label`, `confidence` kulcsokkal.
        output_path: A mentendő PNG fájl útvonala.
        duration_sec: Az időtengely hossza másodpercben (> 0).
        max_freq_hz: A frekvenciatengely felső határa Hz-ben (> 0).

    Returns:
        A lementett PNG ábra útvonala.
    """
    if not examples:
        raise ValueError("Az examples lista nem lehet üres.")
    if duration_sec <= 0.0 or max_freq_hz <= 0.0:
        raise ValueError("A duration_sec és max_freq_hz értékeknek pozitívnak kell lenniük.")

    n_items = len(examples)
    ncols = 2 if n_items > 1 else 1
    nrows = ceil(n_items / ncols)
    fig, axes_grid = plt.subplots(
        nrows,
        ncols,
        figsize=(5.8 * ncols + 0.8, 4.1 * nrows + 0.6),
        squeeze=False,
    )
    axes = axes_grid.ravel()
    extent = (0.0, duration_sec, 0.0, max_freq_hz)
    last_cam = None

    for ax, item in zip(axes[:n_items], examples, strict=True):
        spec = np.asarray(item["spectrogram"], dtype=np.float32)
        cam = np.asarray(item["cam"], dtype=np.float32)
        ax.imshow(spec, origin="lower", aspect="auto", cmap="gray", extent=extent)
        last_cam = ax.imshow(
            cam,
            origin="lower",
            aspect="auto",
            cmap="turbo",
            alpha=0.45,
            vmin=0.0,
            vmax=1.0,
            extent=extent,
        )
        ax.set_title(
            f"Osztály: {item['true_label']} ({item['record_id']}) | "
            f"Pred: {item['pred_label']} ({float(item['confidence']) * 100:.1f}%)",
            fontsize=10.5,
            fontweight="bold",
        )
        ax.set_xlabel("Idő (mp)", fontsize=9.5)
        ax.set_ylabel("Frekvencia (Hz)", fontsize=9.5)

    for extra_ax in axes[n_items:]:
        extra_ax.set_visible(False)

    fig.suptitle("2D Grad-CAM magyarázatok – 2D Spectrogram ResNet18", fontsize=13, y=0.975)
    fig.subplots_adjust(left=0.07, right=0.89, top=0.89, bottom=0.08, hspace=0.36, wspace=0.22)
    if last_cam is not None:
        cax = fig.add_axes((0.91, 0.12, 0.02, 0.74))
        cbar = fig.colorbar(last_cam, cax=cax)
        cbar.set_label("Grad-CAM fontosság", fontsize=10)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
