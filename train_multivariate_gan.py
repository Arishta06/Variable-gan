import os
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split

# --------------------------------
# Settings
# --------------------------------
BATCH_SIZE = 16
EPOCHS = 100

# Generator learns faster than Discriminator
LEARNING_RATE_G = 0.0002
LEARNING_RATE_D = 0.00005

LAMBDA_L1 = 150
CHANNELS = 7

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

os.makedirs("multivariate_models", exist_ok=True)
os.makedirs("multivariate_results", exist_ok=True)

print("Using device:", DEVICE)


# --------------------------------
# Dataset
# --------------------------------
class MultivariateDataset(Dataset):
    def __init__(self, file_name="multivariate_dataset.npz"):
        data = np.load(file_name)

        self.lr = torch.tensor(data["lr"], dtype=torch.float32)
        self.hr = torch.tensor(data["hr"], dtype=torch.float32)

    def __len__(self):
        return len(self.lr)

    def __getitem__(self, index):
        return self.lr[index], self.hr[index]


# --------------------------------
# Generator: 7 channels, 8x8 -> 32x32
# --------------------------------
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


# --------------------------------
# Discriminator: sees LR + HR maps
# --------------------------------
class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Conv2d(CHANNELS * 2, 32, kernel_size=4, stride=2, padding=1),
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
        # Resize low-resolution input from 8x8 to 32x32
        lr_up = nn.functional.interpolate(
            lr,
            size=(32, 32),
            mode="bilinear",
            align_corners=False
        )

        # 7 LR channels + 7 HR channels = 14 channels
        combined = torch.cat([lr_up, hr], dim=1)

        return self.network(combined)


# --------------------------------
# Save precipitation comparison
# --------------------------------
def save_rainfall_sample(generator, lr, hr, epoch):
    generator.eval()

    with torch.no_grad():
        generated = generator(lr[:1]).cpu()

    # Channel 0 = precipitation
    generated_rain = generated[0, 0].numpy()

    low_res_rain = nn.functional.interpolate(
        lr[:1, 0:1].cpu(),
        size=(32, 32),
        mode="nearest"
    )[0, 0].numpy()

    truth_rain = hr[:1, 0:1].cpu()[0, 0].numpy()

    vmin = 0
    vmax = max(low_res_rain.max(), generated_rain.max(), truth_rain.max())

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    images = [low_res_rain, generated_rain, truth_rain]
    titles = [
        "Low-resolution precipitation",
        "Multivariate GAN precipitation",
        "Original ERA5 precipitation"
    ]

    for ax, image, title in zip(axes, images, titles):
        im = ax.imshow(image, vmin=vmin, vmax=vmax)
        ax.set_title(title)
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(f"multivariate_results/epoch_{epoch:03d}.png")
    plt.close()


# --------------------------------
# Load and split data
# --------------------------------
dataset = MultivariateDataset()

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


# --------------------------------
# Models, losses, optimizers
# --------------------------------
generator = Generator().to(DEVICE)
discriminator = Discriminator().to(DEVICE)

adversarial_loss = nn.BCELoss()
content_loss = nn.L1Loss()

optimizer_g = torch.optim.Adam(
    generator.parameters(),
    lr=LEARNING_RATE_G,
    betas=(0.5, 0.999)
)

optimizer_d = torch.optim.Adam(
    discriminator.parameters(),
    lr=LEARNING_RATE_D,
    betas=(0.5, 0.999)
)


# --------------------------------
# Training loop
# --------------------------------
for epoch in range(1, EPOCHS + 1):
    generator.train()
    discriminator.train()

    total_g_loss = 0
    total_d_loss = 0

    for lr, hr in train_loader:
        lr = lr.to(DEVICE)
        hr = hr.to(DEVICE)

        current_batch_size = lr.size(0)

        # Label smoothing: prevents Discriminator from becoming too confident
        real_labels = torch.full(
            (current_batch_size, 1),
            0.9,
            device=DEVICE
        )

        fake_labels = torch.full(
            (current_batch_size, 1),
            0.1,
            device=DEVICE
        )

        # ----------------------------
        # Train Discriminator
        # ----------------------------
        optimizer_d.zero_grad()

        real_output = discriminator(lr, hr)
        real_loss = adversarial_loss(real_output, real_labels)

        fake_hr = generator(lr)
        fake_output = discriminator(lr, fake_hr.detach())
        fake_loss = adversarial_loss(fake_output, fake_labels)

        d_loss = (real_loss + fake_loss) / 2
        d_loss.backward()
        optimizer_d.step()

        # ----------------------------
        # Train Generator
        # ----------------------------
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

    # Print and save output every 5 epochs
    if epoch % 10 == 0:
        print(
            f"Epoch [{epoch}/{EPOCHS}] | "
            f"G Loss: {avg_g_loss:.4f} | "
            f"D Loss: {avg_d_loss:.4f}"
        )

        lr_sample, hr_sample = next(iter(test_loader))
        lr_sample = lr_sample.to(DEVICE)
        hr_sample = hr_sample.to(DEVICE)

        save_rainfall_sample(generator, lr_sample, hr_sample, epoch)

        torch.save(
            generator.state_dict(),
            "multivariate_models/generator_multivariate.pth"
        )

print("\nMultivariate GAN training complete.")
print("Model saved: multivariate_models/generator_multivariate.pth")
print("Images saved in: multivariate_results/")