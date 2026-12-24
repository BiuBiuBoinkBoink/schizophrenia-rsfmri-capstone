import torch
from torch import nn

from xai.gradcam import generate_gradcam
from xai.model import Tiny3DClassifier
from xai.synthetic import make_synthetic_dataset


def run_synthetic_validation(
    seed: int = 42,
) -> tuple[Tiny3DClassifier, dict, torch.Tensor, torch.Tensor]:
    torch.manual_seed(seed)
    training_volumes, training_labels, _ = make_synthetic_dataset(
        count=64,
        size=16,
        seed=seed,
    )
    test_volumes, test_labels, test_masks = make_synthetic_dataset(
        count=24,
        size=16,
        seed=seed + 1,
    )

    model = Tiny3DClassifier(num_classes=2)
    optimiser = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_function = nn.CrossEntropyLoss()
    model.train()
    final_loss = 0.0
    generator = torch.Generator().manual_seed(seed)
    for _epoch in range(20):
        order = torch.randperm(len(training_labels), generator=generator)
        for start in range(0, len(order), 16):
            selected = order[start : start + 16]
            optimiser.zero_grad(set_to_none=True)
            logits = model(training_volumes[selected])
            loss = loss_function(logits, training_labels[selected])
            loss.backward()
            optimiser.step()
            final_loss = float(loss.detach())

    model.eval()
    with torch.no_grad():
        predictions = model(test_volumes).argmax(dim=1)
    accuracy = float((predictions == test_labels).float().mean())

    positive_index = int(torch.nonzero(test_labels == 1, as_tuple=False)[0, 0])
    sample = test_volumes[positive_index : positive_index + 1]
    mask = test_masks[positive_index : positive_index + 1]
    heatmap, predicted_class, _ = generate_gradcam(
        model,
        sample,
        target_layer=model.features,
        target_class=1,
    )
    region = mask[0, 0].bool()
    inside_density = float(heatmap[region].mean())
    outside_density = float(heatmap[~region].mean())
    density_ratio = inside_density / max(outside_density, 1e-12)

    metrics = {
        "seed": seed,
        "synthetic_training_samples": int(len(training_labels)),
        "synthetic_test_samples": int(len(test_labels)),
        "synthetic_training_epochs": 20,
        "synthetic_final_batch_loss": final_loss,
        "synthetic_test_accuracy": accuracy,
        "gradcam_target_class": 1,
        "gradcam_predicted_class": predicted_class,
        "gradcam_inside_density": inside_density,
        "gradcam_outside_density": outside_density,
        "gradcam_inside_outside_density_ratio": density_ratio,
    }
    return model, metrics, sample, mask
