import os
import shutil
from sklearn.model_selection import train_test_split

from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd,
    ConcatItemsd, Spacingd, NormalizeIntensityd,
    ToTensord
)
from monai.data import Dataset, DataLoader
import nibabel as nib



# 🔥 SET THIS to snapshot folder (NOT data/nii)
source_dir = "/Users/apple/.cache/huggingface/hub/datasets--Angelou0516--isles2022/snapshots/52e0ebc98cac6f32513c885d54b3b2428df0a70d"

target_dir = "dataset"

all_files = []

for root, dirs, files in os.walk(source_dir):
    for f in files:
        if f.endswith(".nii") or f.endswith(".nii.gz"):
            all_files.append(os.path.join(root, f))

print(f"🔍 Total NIfTI files found: {len(all_files)}")

cases = {}

for filepath in all_files:
    filename = os.path.basename(filepath).lower()

    # extract case id (safe method)
    case_id = filename.split("_")[0]

    if "dwi" in filename:
        cases.setdefault(case_id, {})["dwi"] = filepath
    elif "adc" in filename:
        cases.setdefault(case_id, {})["adc"] = filepath
    elif "msk" in filename or "label" in filename:
        cases.setdefault(case_id, {})["label"] = filepath



if not os.path.exists(target_dir):
    os.makedirs(target_dir)

valid_cases = 0

for case_id, mods in cases.items():
    if not all(k in mods for k in ["dwi", "adc", "label"]):
        continue  # skip incomplete cases

    case_path = os.path.join(target_dir, case_id)
    os.makedirs(case_path, exist_ok=True)

    shutil.copy(mods["dwi"], os.path.join(case_path, "dwi.nii.gz"))
    shutil.copy(mods["adc"], os.path.join(case_path, "adc.nii.gz"))
    shutil.copy(mods["label"], os.path.join(case_path, "label.nii.gz"))

    valid_cases += 1

print(f"✅ Dataset converted! Valid cases: {valid_cases}")


cases = sorted(os.listdir(target_dir))

data_dicts = []

for case in cases:
    case_path = os.path.join(target_dir, case)

    dwi = os.path.join(case_path, "dwi.nii.gz")
    adc = os.path.join(case_path, "adc.nii.gz")
    label = os.path.join(case_path, "label.nii.gz")

    if os.path.exists(dwi) and os.path.exists(adc) and os.path.exists(label):
        data_dicts.append({
            "dwi": dwi,
            "adc": adc,
            "label": label
        })

print(f"\n✅ Total valid cases: {len(data_dicts)}")


train_files, test_files = train_test_split(
    data_dicts,
    test_size=0.2,
    random_state=42
)

print(f"📊 Train cases: {len(train_files)}")
print(f"📊 Test cases: {len(test_files)}")

# Check that all valid cases are included in train and test
assert len(train_files) + len(test_files) == len(data_dicts), "Some cases are missing from train/test split!"
print(f"\n🔎 Check: Train + Test = {len(train_files) + len(test_files)} (should be {len(data_dicts)})")


transforms = Compose([
    LoadImaged(keys=["dwi", "adc", "label"]),
    EnsureChannelFirstd(keys=["dwi", "adc", "label"]),

    # Combine DWI + ADC → 2-channel input
    ConcatItemsd(keys=["dwi", "adc"], name="image"),

    Spacingd(
        keys=["image", "label"],
        pixdim=(1.5, 1.5, 1.5),
        mode=("bilinear", "nearest")
    ),

    NormalizeIntensityd(keys="image"),
    ToTensord(keys=["image", "label"])
])



train_ds = Dataset(train_files, transform=transforms)
test_ds = Dataset(test_files, transform=transforms)

train_loader = DataLoader(train_ds, batch_size=1)
test_loader = DataLoader(test_ds, batch_size=1)


print("\n🔍 Checking TRAIN batch...")
for batch in train_loader:
    print("Image shape:", batch["image"].shape)
    print("Label shape:", batch["label"].shape)
    break

print("\n🔍 Checking TEST batch...")
for batch in test_loader:
    print("Image shape:", batch["image"].shape)
    print("Label shape:", batch["label"].shape)
    break

print("\n🔍 Visualizing first TEST batch slice...")
import matplotlib.pyplot as plt

for batch in test_loader:
    image = batch["image"][0]  # shape: [2, D, H, W]
    label = batch["label"][0]  # shape: [D, H, W] or [1, D, H, W]
    if label.ndim == 4:
        label = label[0]
    dwi = image[0].cpu().numpy()
    adc = image[1].cpu().numpy()
    label = label.cpu().numpy()
    mid_slice = dwi.shape[0] // 2
    plt.figure(figsize=(12,4))
    plt.subplot(1,3,1)
    plt.imshow(dwi[mid_slice], cmap='gray')
    plt.title('DWI (mid slice)')
    plt.axis('off')
    plt.subplot(1,3,2)
    plt.imshow(adc[mid_slice], cmap='gray')
    plt.title('ADC (mid slice)')
    plt.axis('off')
    plt.subplot(1,3,3)
    plt.imshow(label[mid_slice], cmap='gray')
    plt.title('Label (mid slice)')
    plt.axis('off')
    plt.show()
    break

# Visualize original (raw) images for the first test case
print("\n🔍 Visualizing ORIGINAL images (before preprocessing)...")
if len(test_files) == 0:
    print("No test cases available for raw visualization.")
else:
    first_case = test_files[0]
    dwi_nii = nib.load(first_case["dwi"]).get_fdata()
    adc_nii = nib.load(first_case["adc"]).get_fdata()
    label_nii = nib.load(first_case["label"]).get_fdata()
    mid_slice = dwi_nii.shape[2] // 2  # NIfTI is usually [H, W, D]
    import matplotlib.pyplot as plt
    plt.figure(figsize=(12,4))
    plt.subplot(1,3,1)
    plt.imshow(dwi_nii[:,:,mid_slice], cmap='gray')
    plt.title('Raw DWI (mid slice)')
    plt.axis('off')
    plt.subplot(1,3,2)
    plt.imshow(adc_nii[:,:,mid_slice], cmap='gray')
    plt.title('Raw ADC (mid slice)')
    plt.axis('off')
    plt.subplot(1,3,3)
    plt.imshow(label_nii[:,:,mid_slice], cmap='gray')
    plt.title('Raw Label (mid slice)')
    plt.axis('off')
    plt.show()
