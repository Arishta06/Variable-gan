import os
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CHANNELS = 7

os.makedirs("multivariate_test_results", exist_ok=True)


class MultivariateDataset(Dataset):
    def __init__(self, file_name="multivariate_dataset.npz"):
        data = np.load(file_name)
        self.lr = torch.tensor(data["lr"], dtype=torch.float32)
        self.hr = torch.tensor(data["hr"], dtype=torch.float32)

    def __len__(self):
        return len(self.lr)

    def __getitem__(self, index):
        return self.lr[index], self.hr[index]


class Generator(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Conv2d(CHANNELS, 64, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.Conv2d(32, CHANNELS, kernel_size=3, padding=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.network(x)


dataset = MultivariateDataset()
loader = DataLoader(dataset, batch_size=1, shuffle=True)

generator = Generator().to(DEVICE)
generator.load_state_dict(
    torch.load(
        "multivariate_models/generator_multivariate.pth",
        map_location=DEVICE
    )
)
generator.eval()

# Pick one rainy sample
for lr, hr in loader:
    if hr[:, 0].max().item() > 0.02:
        break

lr = lr.to(DEVICE)
hr = hr.to(DEVICE)

with torch.no_grad():
    generated = generator(lr)

low_res = nn.functional.interpolate(
    lr,
    size=(32, 32),
    mode="nearest"
).cpu()[0]

generated = generated.cpu()[0]
truth = hr.cpu()[0]

variable_names = ["tp", "t2m", "d2m", "u10", "v10", "cape", "sp"]

# Save one clear comparison image for each variable
for channel, name in enumerate(variable_names):
    low_map = low_res[channel].numpy()
    generated_map = generated[channel].numpy()
    truth_map = truth[channel].numpy()

    vmin = min(low_map.min(), generated_map.min(), truth_map.min())
    vmax = max(low_map.max(), generated_map.max(), truth_map.max())

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    maps = [low_map, generated_map, truth_map]
    titles = [
        "Low-resolution input",
        "Multivariate GAN output",
        "Original ERA5 target"
    ]

    for ax, image, title in zip(axes, maps, titles):
        im = ax.imshow(image, vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=14)
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(f"{name} comparison", fontsize=16)
    plt.tight_layout()

    plt.savefig(
        f"multivariate_test_results/{name}_comparison.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

print("Saved 7 separate images in: multivariate_test_results/")