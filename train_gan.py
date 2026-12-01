import os
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split

# ---------------------------
# Settings
# ---------------------------
BATCH_SIZE = 32
EPOCHS = 250
LEARNING_RATE = 0.0002
LAMBDA_L1 = 100

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

print("Using device:", DEVICE)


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
# Generator: 8x8 -> 32x32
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
# Discriminator
# ---------------------------
class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Conv2d(2, 32, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2),

            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2),

            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),

            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 1),
            nn.Sigmoid()
        )

    def forward(self, lr, hr):
        lr_up = nn.functional.interpolate(
            lr,
            size=(32, 32),
            mode="bilinear",
            align_corners=False
        )

        combined = torch.cat([lr_up, hr], dim=1)
        return self.network(combined)


# ---------------------------
# Save a rainy comparison map
# ---------------------------
def save_sample(generator, lr, hr, epoch):
    generator.eval()

    with torch.no_grad():
        generated = generator(lr[:1]).cpu().squeeze().numpy()

    low_res = nn.functional.interpolate(
        lr[:1].cpu(),
        size=(32, 32),
        mode="nearest"
    ).squeeze().numpy()

    truth = hr[:1].cpu().squeeze().numpy()

    # Same scale for fair comparison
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
    plt.savefig(f"results/epoch_{epoch:03d}.png")
    plt.close()


# ---------------------------
# Load data
# ---------------------------
dataset = RainfallDataset()

train_size = int(0.8 * len(dataset))
test_size = len(dataset) - train_size

train_dataset, test_dataset = random_split(
    dataset,
    [train_size, test_size],
    generator=torch.Generator().manual_seed(42)
)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

print("Training samples:", len(train_dataset))
print("Testing samples:", len(test_dataset))


# ---------------------------
# Models and training tools
# ---------------------------
generator = Generator().to(DEVICE)
discriminator = Discriminator().to(DEVICE)

adversarial_loss = nn.BCELoss()
content_loss = nn.L1Loss()

optimizer_g = torch.optim.Adam(
    generator.parameters(),
    lr=LEARNING_RATE,
    betas=(0.5, 0.999)
)

optimizer_d = torch.optim.Adam(
    discriminator.parameters(),
    lr=LEARNING_RATE,
    betas=(0.5, 0.999)
)


# ---------------------------
# Train
# ---------------------------
for epoch in range(1, EPOCHS + 1):
    generator.train()
    discriminator.train()

    total_g_loss = 0
    total_d_loss = 0

    for lr, hr in train_loader:
        lr = lr.to(DEVICE)
        hr = hr.to(DEVICE)

        batch_size = lr.size(0)

        real_labels = torch.ones(batch_size, 1, device=DEVICE)
        fake_labels = torch.zeros(batch_size, 1, device=DEVICE)

        # Train Discriminator
        optimizer_d.zero_grad()

        real_output = discriminator(lr, hr)
        real_loss = adversarial_loss(real_output, real_labels)

        fake_hr = generator(lr)
        fake_output = discriminator(lr, fake_hr.detach())
        fake_loss = adversarial_loss(fake_output, fake_labels)

        d_loss = (real_loss + fake_loss) / 2
        d_loss.backward()
        optimizer_d.step()

        # Train Generator
        optimizer_g.zero_grad()

        fake_hr = generator(lr)
        fake_output = discriminator(lr, fake_hr)

        g_adv_loss = adversarial_loss(fake_output, real_labels)
        g_l1_loss = content_loss(fake_hr, hr)

        g_loss = g_adv_loss + LAMBDA_L1 * g_l1_loss

        g_loss.backward()
        optimizer_g.step()

        total_g_loss += g_loss.item()
        total_d_loss += d_loss.item()

    avg_g_loss = total_g_loss / len(train_loader)
    avg_d_loss = total_d_loss / len(train_loader)

    # Print only every 5 epochs
    if epoch % 10 == 0:
        print(
            f"Epoch [{epoch}/{EPOCHS}] | "
            f"G Loss: {avg_g_loss:.4f} | "
            f"D Loss: {avg_d_loss:.4f}"
        )

        lr_sample, hr_sample = next(iter(test_loader))
        lr_sample = lr_sample.to(DEVICE)
        hr_sample = hr_sample.to(DEVICE)

        save_sample(generator, lr_sample, hr_sample, epoch)

        torch.save(generator.state_dict(), "models/generator.pth")
        torch.save(discriminator.state_dict(), "models/discriminator.pth")

print("\nTraining complete.")
print("Model saved in models/generator.pth")
print("Comparison images saved in results/")