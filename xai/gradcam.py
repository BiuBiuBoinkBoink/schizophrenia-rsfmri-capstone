from torch import nn
import torch
import torch.nn.functional as functional


def generate_gradcam(
    model: nn.Module,
    input_tensor: torch.Tensor,
    target_layer: nn.Module,
    target_class: int | None = None,
    decision_threshold: float = 0.5,
) -> tuple[torch.Tensor, int, torch.Tensor]:
    if input_tensor.ndim != 5 or input_tensor.shape[0] != 1:
        raise ValueError("Grad-CAM expects one 3D input with shape 1 x C x D x H x W")

    activation: torch.Tensor | None = None

    def capture_activation(_module, _inputs, output) -> None:
        nonlocal activation
        activation = output
        activation.retain_grad()

    handle = target_layer.register_forward_hook(capture_activation)
    try:
        model.zero_grad(set_to_none=True)
        logits = model(input_tensor)
        if logits.ndim != 2 or logits.shape[0] != 1:
            raise ValueError("Model output must have shape 1 x classes")
        if logits.shape[1] == 1:
            if not 0.0 < decision_threshold < 1.0:
                raise ValueError("Decision threshold must be between zero and one")
            predicted_class = int(
                torch.sigmoid(logits[0, 0]).item() >= decision_threshold
            )
            selected_class = predicted_class if target_class is None else int(target_class)
            if selected_class not in {0, 1}:
                raise ValueError("Binary target class must be zero or one")
            selected_score = logits[0, 0] if selected_class == 1 else -logits[0, 0]
        else:
            predicted_class = int(logits.argmax(dim=1).item())
            selected_class = predicted_class if target_class is None else int(target_class)
            if selected_class < 0 or selected_class >= logits.shape[1]:
                raise ValueError("Target class is outside the model output range")
            selected_score = logits[0, selected_class]
        selected_score.backward()
        if activation is None or activation.grad is None:
            raise RuntimeError("Target layer did not produce differentiable activations")

        weights = activation.grad.mean(dim=(2, 3, 4), keepdim=True)
        heatmap = torch.relu((weights * activation).sum(dim=1, keepdim=True))
        heatmap = functional.interpolate(
            heatmap,
            size=input_tensor.shape[2:],
            mode="trilinear",
            align_corners=False,
        )[0, 0]
        minimum = heatmap.min()
        maximum = heatmap.max()
        if float(maximum - minimum) > 1e-12:
            heatmap = (heatmap - minimum) / (maximum - minimum)
        else:
            heatmap = torch.zeros_like(heatmap)
        return heatmap.detach().cpu(), predicted_class, logits.detach().cpu()
    finally:
        handle.remove()
