import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------
# Dataset
# ---------------------------
class RainfallDataset(Dataset):
    def __init__(self, file_name="rainfall_dataset.npz"):
        data = np.load(file_name)

        self.lr = torch.tensor(data["lr"], dtype=torch.float32)
        self.hr = torch.tensor(data["hr"], dtype=torch.float32)

    def __len__(self):
        return len(self.lr)

    def __getitem__(self, index):
        return self.lr[index], self.hr[index]


# ---------------------------
# Generator
# Must be exactly same as train_gan.py
# ---------------------------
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


# ---------------------------
# Load dataset and trained model
# ---------------------------
dataset = RainfallDataset()

# Use a smaller random subset for faster graph generation
loader = DataLoader(dataset, batch_size=32, shuffle=True)

generator = Generator().to(DEVICE)
generator.load_state_dict(
    torch.load("models/generator.pth", map_location=DEVICE)
)
generator.eval()


# ---------------------------
# Collect actual and predicted values
# ---------------------------
all_actual = []
all_predicted = []

with torch.no_grad():
    for batch_number, (lr, hr) in enumerate(loader):
        lr = lr.to(DEVICE)

        generated = generator(lr).cpu().numpy()
        actual = hr.numpy()

        all_actual.append(actual.flatten())
        all_predicted.append(generated.flatten())

        # 20 batches × 32 maps = about 640 maps
        if batch_number == 19:
            break

actual = np.concatenate(all_actual)
predicted = np.concatenate(all_predicted)


# ---------------------------
# Metrics
# ---------------------------
mae = np.mean(np.abs(actual - predicted))
rmse = np.sqrt(np.mean((actual - predicted) ** 2))
correlation = np.corrcoef(actual, predicted)[0, 1]

print("\nEvaluation Results")
print("------------------")
print(f"MAE: {mae:.5f}")
print(f"RMSE: {rmse:.5f}")
print(f"Correlation: {correlation:.5f}")


# ---------------------------
# Scatter graph
# ---------------------------
plt.figure(figsize=(7, 7))

plt.scatter(
    actual,
    predicted,
    alpha=0.15,
    s=4
)

max_value = max(actual.max(), predicted.max())

plt.plot(
    [0, max_value],
    [0, max_value],
    linestyle="--",
    label="Perfect prediction"
)

plt.xlabel("Original ERA5 rainfall (normalized)")
plt.ylabel("GAN-generated rainfall (normalized)")
plt.title(
    f"GAN vs ERA5 Rainfall\n"
    f"MAE = {mae:.4f}, RMSE = {rmse:.4f}, Correlation = {correlation:.4f}"
)

plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig("results/gan_vs_era5_scatter.png", dpi=300)
plt.show()