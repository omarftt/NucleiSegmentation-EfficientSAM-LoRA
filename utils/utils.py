import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from PIL import Image


def build_instance_map_from_masks(masks, scores, shape):
    # Combine per-nucleus binary masks into instance map, highest confidence wins overlaps
    if len(masks) == 0:
        return np.zeros(shape, dtype=np.int32)

    order = np.argsort(scores)[::-1]
    instance_map = np.zeros(shape, dtype=np.int32)
    current_id = 1

    for idx in order:
        mask = masks[idx]
        if mask.shape != shape:
            mask = np.array(Image.fromarray(mask).resize(
                (shape[1], shape[0]), Image.NEAREST
            ))
        free_pixels = (instance_map == 0) & (mask > 0)
        if free_pixels.sum() > 0:
            instance_map[free_pixels] = current_id
            current_id += 1

    return instance_map


def vis_instance_seg(image, gt_mask, pred_mask, save_path=None):
    rng = np.random.RandomState(42)
    n = max(gt_mask.max(), pred_mask.max()) + 10
    colors = rng.rand(n, 3)
    colors[0] = [0, 0, 0]
    cmap = ListedColormap(colors)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(image)
    axes[0].set_title("Input Image")
    axes[0].axis("off")

    axes[1].imshow(gt_mask, cmap=cmap, interpolation="nearest")
    axes[1].set_title(f"GT ({len(np.unique(gt_mask))-1} nuclei)")
    axes[1].axis("off")

    axes[2].imshow(pred_mask, cmap=cmap, interpolation="nearest")
    axes[2].set_title(f"Pred ({len(np.unique(pred_mask))-1} nuclei)")
    axes[2].axis("off")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")
    else:
        plt.show()
    plt.close()


