import torch


def make_synthetic_dataset(
    count: int,
    size: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if count < 4 or count % 2 != 0:
        raise ValueError("Count must be an even number of at least four")
    if size < 12:
        raise ValueError("Synthetic volume size must be at least 12")

    generator = torch.Generator().manual_seed(seed)
    volumes = torch.randn(
        (count, 1, size, size, size),
        generator=generator,
    ) * 0.15
    labels = torch.cat(
        (
            torch.zeros(count // 2, dtype=torch.long),
            torch.ones(count // 2, dtype=torch.long),
        )
    )
    masks = torch.zeros_like(volumes)

    start = size // 4
    width = max(4, size // 3)
    depth_slice = slice(start, start + width)
    height_slice = slice(start + 1, start + 1 + width)
    width_slice = slice(start + 2, start + 2 + width)
    positive = labels == 1
    volumes[positive, :, depth_slice, height_slice, width_slice] += 4.0
    masks[positive, :, depth_slice, height_slice, width_slice] = 1.0

    order = torch.randperm(count, generator=generator)
    return volumes[order], labels[order], masks[order]
