import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class RainfallDataset(Dataset):
    def __init__(self, file_name="rainfall_dataset.npz"):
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
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.Conv2d(32, 1, kernel_size=3, padding=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.network(x)


dataset = RainfallDataset()
loader = DataLoader(dataset, batch_size=1, shuffle=True)

generator = Generator().to(DEVICE)
generator.load_state_dict(
    torch.load("models/generator.pth", map_location=DEVICE)
)
generator.eval()

# Pick a sample with visible rainfall
for lr, hr in loader:
    if hr.max().item() > 0.02:
        break

lr = lr.to(DEVICE)
hr = hr.to(DEVICE)

with torch.no_grad():
    generated = generator(lr)

low_res = nn.functional.interpolate(
    lr,
    size=(32, 32),
    mode="nearest"
)

low_res = low_res.cpu().squeeze().numpy()
generated = generated.cpu().squeeze().numpy()
truth = hr.cpu().squeeze().numpy()

# Same scale for all three maps
vmin = 0
vmax = max(low_res.max(), generated.max(), truth.max())

fig, axes = plt.subplots(1, 3, figsize=(12, 4))

images = [low_res, generated, truth]
titles = [
    "Low-resolution rainfall",
    "GAN-generated rainfall",
    "Original ERA5 rainfall"
]

for ax, image, title in zip(axes, images, titles):
    im = ax.imshow(image, vmin=vmin, vmax=vmax)
    ax.set_title(title)
    ax.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

plt.tight_layout()
plt.show()