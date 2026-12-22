"""RGB 画像の読み込み、変換、保存。"""

import numpy as np
import torch
from PIL import Image, ImageOps

from trainframework.utils.file import save_atomic

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def load_rgb(path):
    """[3, H, W]、値域 [-1, 1] として読む（先に EXIF の向きを反映する）。"""
    with Image.open(path) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        data = np.array(rgb, dtype=np.uint8, copy=True)
    return torch.from_numpy(data).permute(2, 0, 1).float().div(127.5).sub(1.0)


def to_uint8(image):
    """[3, H, W]，[-1, 1] -> [H, W, 3] uint8。"""
    return (
        image.detach()
        .float()
        .cpu()
        .clamp(-1, 1)
        .add(1)
        .mul(127.5)
        .round()
        .to(torch.uint8)
        .permute(1, 2, 0)
        .numpy()
    )


def save_png(path, image):
    """有限な RGB テンソル [3, H, W] を PNG としてアトミックに保存する。"""
    if (
        image.ndim != 3
        or image.shape[0] != 3
        or min(image.shape[1:]) < 1
        or not torch.isfinite(image).all()
    ):
        raise ValueError("画像は空でない有限値の [3, H, W] にしてください")
    rgb = to_uint8(image)
    save_atomic(
        path, ".png", lambda temp: Image.fromarray(rgb).save(temp, format="PNG")
    )
