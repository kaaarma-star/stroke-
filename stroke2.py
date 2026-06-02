import os
import shutil
import torch
from sklearn.model_selection import train_test_split

from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd,
    ConcatItemsd, Spacingd, NormalizeIntensityd,
    ToTensord, SpatialPadd
)
from monai.data import Dataset, DataLoader
from monai.networks.nets import UNet
from monai.losses import DiceLoss
from monai.metrics import DiceMetric
from monai.transforms import Activations, AsDiscrete

# =========================
# 1. PATH
# =========================

source_dir = "/Users/apple/.cache/huggingface/hub/datasets--Angelou0516--isles2022/snapshots/52e0ebc98cac6f32513c885d54b3b2428df0a70d"
target_dir = "dataset"

# =========================
# 2. FIND FILES
# =========================

all_files = []
for root, dirs, files in os.walk(source_dir):
    for f in files:
        if f.endswith(".nii") or f.endswith(".nii.gz"):
            all_files.append(os.path.join(root, f))

# =========================
# 3. ORGANIZE CASES
# =========================

cases = {}

for filepath in all_files:
    filename = os.path.basename(filepath).lower()
    case_id = filename.split("_")[0]

    if "dwi" in filename:
        cases.setdefault(case_id, {})["dwi"] = filepath
    elif "adc" in filename:
        cases.setdefault(case_id, {})["adc"] = filepath
    elif "msk" in filename or "label" in filename:
        cases.setdefault(case_id, {})["label"] = filepath

# =========================
# 4. CONVERT DATASET
# =========================

os.makedirs(target_dir, exist_ok=True)

valid_cases = 0

for case_id, mods in cases.items():
    if not all(k in mods for k in ["dwi", "adc", "label"]):
        continue

    case_path = os.path.join(target_dir, case_id)
    os.makedirs(case_path, exist_ok=True)

    shutil.copy(mods["dwi"], os.path.join(case_path, "dwi.nii.gz"))
    shutil.copy(mods["adc"], os.path.join(case_path, "adc.nii.gz"))
    shutil.copy(mods["label"], os.path.join(case_path, "label.nii.gz"))

    valid_cases += 1

print(f"✅ Valid cases: {valid_cases}")

# =========================
# 5. LOAD DATA
# =========================

data_dicts = []

for case in os.listdir(target_dir):
    case_path = os.path.join(target_dir, case)

    dwi = os.path.join(case_path, "dwi.nii.gz")
    adc = os.path.join(case_path, "adc.nii.gz")
    label = os.path.join(case_path, "label.nii.gz")

    if os.path.exists(dwi) and os.path.exists(adc) and os.path.exists(label):
        data_dicts.append({"dwi": dwi, "adc": adc, "label": label})

train_files, test_files = train_test_split(data_dicts, test_size=0.2, random_state=42)

# =========================
# 6. TRANSFORMS (FIXED)
# =========================

transforms = Compose([
    LoadImaged(keys=["dwi", "adc", "label"]),
    EnsureChannelFirstd(keys=["dwi", "adc", "label"]),
    ConcatItemsd(keys=["dwi", "adc"], name="image"),

    Spacingd(keys=["image", "label"],
             pixdim=(1.5, 1.5, 1.5),
             mode=("bilinear", "nearest")),

    # 🔥 THIS FIXES YOUR ERROR
    SpatialPadd(keys=["image", "label"], spatial_size=(160, 160, 96)),

    NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
    ToTensord(keys=["image", "label"])
])

train_ds = Dataset(train_files, transform=transforms)
test_ds = Dataset(test_files, transform=transforms)

train_loader = DataLoader(train_ds, batch_size=1)
test_loader = DataLoader(test_ds, batch_size=1)

# =========================
# 7. MODEL
# =========================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = UNet(
    spatial_dims=3,
    in_channels=2,
    out_channels=1,
    channels=(16, 32, 64, 128),
    strides=(2, 2, 2),
).to(device)

# =========================
# 8. LOSS + OPTIMIZER
# =========================

loss_function = DiceLoss(sigmoid=True)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

# =========================
# 9. METRIC
# =========================

dice_metric = DiceMetric(include_background=True, reduction="mean")

post_pred = Compose([Activations(sigmoid=True), AsDiscrete(threshold=0.5)])
post_label = Compose([AsDiscrete(threshold=0.5)])

# =========================
# 10. TRAIN
# =========================

epochs = 5

for epoch in range(epochs):
    model.train()
    epoch_loss = 0

    for batch in train_loader:
        inputs = batch["image"].to(device)
        labels = batch["label"].to(device)

        optimizer.zero_grad()
        outputs = model(inputs)

        loss = loss_function(outputs, labels)
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()

    print(f"Epoch {epoch+1}/{epochs}, Loss: {epoch_loss:.4f}")

# =========================
# 11. EVALUATE
# =========================

model.eval()
dice_metric.reset()

with torch.no_grad():
    for batch in test_loader:
        inputs = batch["image"].to(device)
        labels = batch["label"].to(device)

        outputs = model(inputs)

        outputs = post_pred(outputs)
        labels = post_label(labels)

        dice_metric(y_pred=outputs, y=labels)

final_dice = dice_metric.aggregate().item()
dice_metric.reset()

print(f"\n🎯 Final Dice Score: {final_dice:.4f}")