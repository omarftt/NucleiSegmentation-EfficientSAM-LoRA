
import numpy as np
from PIL import Image
import os
import glob
from sklearn.model_selection import KFold
from skimage.feature import peak_local_max
import albumentations as A

import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF

PIXEL_MEAN = [0.485, 0.456, 0.406]
PIXEL_STD = [0.229, 0.224, 0.225]
PEAK_MIN_DISTANCE = 10
PEAK_THRESHOLD_ABS = 0.1


def discover_samples(data_root):
    # Recursively find image, label_mask, distance_map data
    samples = []
    
    for organ_dir in sorted(os.listdir(data_root)):
        organ_path = os.path.join(data_root, organ_dir)

        img_dir = os.path.join(organ_path,"tissue images")
        mask_dir = os.path.join(organ_path,"label masks modify")
        dist_dir = os.path.join(organ_path,"distance maps")


        for img_name in sorted(os.listdir(img_dir)):
            img_path = os.path.join(img_dir, img_name)
            stem = os.path.splitext(img_name)[0]

            # Find matching mask
            mask_path = find_match(mask_dir, stem)

            # Find matching distance map
            dist_path = find_match(dist_dir, stem)

            samples.append({
                "image": img_path,
                "mask": mask_path,
                "distance_map": dist_path,
            })

    print(f"Found {len(samples)}")
    return samples


def find_match(directory, stem):
    matches = glob.glob(os.path.join(directory, stem + ".*"))
    return matches[0] if matches else None


def get_fold_splits(samples):
    #Return list of train and val indices for k-fold CV
    kf = KFold(n_splits=5, random_state=10, shuffle=True)
    indices = np.arange(len(samples))
    return list(kf.split(indices))


class NuInsSeg(Dataset):
    """
    NuInsSeg dataset for nuclei instance segmentation

    Returns dict with:
        - image
        - label_mask
        - distance_map
    """

    def __init__(self, samples, indices, augment=False):
        self.samples = [samples[i] for i in indices]
        self.augment = augment
        self.transform = A.Compose([
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
        ], additional_targets={"dist_map": "mask"})

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        # Load image
        image = Image.open(sample["image"]).convert("RGB")

        # Load instance mask, here each nucleus has a unique integer label
        label_mask = np.array(Image.open(sample["mask"])).astype(np.int32)

        # Load distance map
        dist_map = np.array(Image.open(sample["distance_map"])).astype(np.float32)/255.0

        # Geometric augmentation
        if self.augment:
            result = self.transform(image=np.array(image), mask=label_mask, dist_map=dist_map)
            image = Image.fromarray(result["image"])
            label_mask = result["mask"]
            dist_map = result["dist_map"]

        # Resize to SAM input resolution
        image = TF.resize(image, [1024, 1024])

        label_mask_resized=resize_mask(label_mask,1024)
        dist_map_resized=resize_array(dist_map,1024)

        # Convert to tensors
        image_tensor = TF.to_tensor(image)

        # Normalize with ImageNet stats
        image_tensor = TF.normalize(image_tensor, mean=PIXEL_MEAN, std=PIXEL_STD)

        label_mask_tensor = torch.from_numpy(label_mask_resized).long()
        dist_map_tensor = torch.from_numpy(dist_map_resized).float()

        return {
            "image": image_tensor,
            "label_mask": label_mask_tensor,
            "distance_map": dist_map_tensor,
            "path": sample["image"],
        }


def resize_mask(mask, size):
    mask_img = Image.fromarray(mask.astype(np.int32), mode="I")
    mask_img = mask_img.resize((size, size), resample=Image.NEAREST)
    return np.array(mask_img, dtype=np.int32)


def resize_array(arr, size):
    img = Image.fromarray(arr)
    return np.array(img.resize((size, size), resample=Image.BILINEAR), dtype=np.float32)


def extract_nuclei_from_mask(label_mask):
    # Extract per nucleus info from instance label mask
    nuclei = []
    unique_ids = np.unique(label_mask)
    for nid in unique_ids:
        if nid == 0:
            continue
        nuclei.append({
            "id": int(nid),
            "binary_mask": (label_mask == nid),
        })
    return nuclei


def extract_prompts_dist_m(distance_map, min_distance=PEAK_MIN_DISTANCE,threshold_abs=PEAK_THRESHOLD_ABS):
    # Extract local maxima from distance map as point prompts

    coords = peak_local_max(
        distance_map,
        min_distance=min_distance,
        threshold_abs=threshold_abs,
        exclude_border=False,
    )
    if len(coords) == 0:
        return np.zeros((0, 2), dtype=np.float32), np.zeros(0, dtype=np.int32)

    points = coords[:, ::-1].copy().astype(np.float32)
    labels = np.ones(len(points), dtype=np.int32)
    return points, labels


def match_points_to_nuclei(points, label_mask):
    # Match each point prompt to the nucleus it falls inside
    h, w = label_mask.shape
    matched = []
    for pt in points:
        x = int(np.clip(round(pt[0]), 0, w-1))
        y = int(np.clip(round(pt[1]), 0, h-1))
        nid = label_mask[y, x]
        if nid > 0:
            matched.append((pt, (label_mask == nid).astype(np.float32)))
    return matched
