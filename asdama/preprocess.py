"""Подготовка изображений: загрузка, вырезание объекта, набор «видов» для поиска.

Фото из отзыва и фото из карточки сильно отличаются: в карточке — рекламный
постер с надписями и ярким фоном, в отзыве — игрушка в руке или на ковре.
Поэтому сравниваем не только кадр целиком, но и вырезанный объект на
нейтральном фоне: так модель смотрит на саму игрушку.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .config import REMBG_MODEL

NEUTRAL = (255, 255, 255)


def load_rgb(path: str | Path, max_side: int = 1280) -> Image.Image:
    im = Image.open(path)
    im = ImageOps.exif_transpose(im)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, NEUTRAL)
        bg.paste(im, mask=im.split()[-1])
        im = bg
    else:
        im = im.convert("RGB")
    im.thumbnail((max_side, max_side), Image.LANCZOS)
    return im


@lru_cache(maxsize=1)
def _rembg_session():
    import torch  # noqa: F401  — подгружает DLL CUDA/cuDNN, нужные onnxruntime-gpu
    from rembg import new_session

    return new_session(REMBG_MODEL, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])


def object_mask(im: Image.Image) -> np.ndarray:
    """Маска объекта 0..1 той же размерности, что и картинка."""
    from rembg import remove

    m = remove(im, session=_rembg_session(), only_mask=True)
    return np.asarray(m, dtype=np.float32) / 255.0


HUE_BINS = 12


def color_hist(im: Image.Image, mask: np.ndarray) -> np.ndarray | None:
    """Цветовой «отпечаток» объекта: доли пикселей по оттенкам.

    Цветные пиксели — 12 оттенков × 2 уровня насыщенности, сглаженные по
    соседним оттенкам (свет в отзыве и на постере разный). Серые/белые/чёрные —
    три отдельные корзины по яркости. Яркость цветных пикселей не учитываем:
    она сильнее всего зависит от освещения.
    """
    hsv = np.asarray(im.convert("HSV"), dtype=np.int32)
    w = (mask > 0.5).astype(np.float32)
    if w.sum() < 50:
        return None
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    chroma = (s >= 60) & (v >= 50)
    hist = np.zeros(HUE_BINS * 2 + 3, np.float32)
    hb = h * HUE_BINS // 256 + HUE_BINS * (s >= 150)
    np.add.at(hist, hb[chroma], w[chroma])
    gb = 2 * HUE_BINS + np.clip(v // 86, 0, 2)
    np.add.at(hist, gb[~chroma], w[~chroma])
    for k in (0, HUE_BINS):  # круговое сглаживание по оттенку
        seg = hist[k : k + HUE_BINS].copy()
        hist[k : k + HUE_BINS] = 0.5 * seg + 0.25 * np.roll(seg, 1) + 0.25 * np.roll(seg, -1)
    return hist / hist.sum()


def color_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Пересечение гистограмм: 1 — цвета совпадают, 0 — ничего общего. b может быть матрицей."""
    return np.minimum(a, b).sum(-1)


def cut_object(im: Image.Image, pad: float = 0.08):
    """Возвращает (объект на белом фоне, кроп оригинала с фоном, цвет объекта) или None.

    None — если маска пустая или подозрительно маленькая/огромная
    (тогда вырезание ничего полезного не даёт).
    """
    mask = object_mask(im)
    binm = mask > 0.5
    area = binm.mean()
    if area < 0.01 or area > 0.97:
        return None
    ys, xs = np.where(binm)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    h, w = y1 - y0, x1 - x0
    py, px = int(h * pad), int(w * pad)
    box = (max(0, x0 - px), max(0, y0 - py), min(im.width, x1 + px), min(im.height, y1 + py))

    rgb = np.asarray(im, dtype=np.float32)
    a = mask[..., None]
    white = rgb * a + np.array(NEUTRAL, dtype=np.float32) * (1 - a)
    obj = Image.fromarray(white.clip(0, 255).astype(np.uint8)).crop(box)
    return obj, im.crop(box), color_hist(im, mask)


def square(im: Image.Image, fill=NEUTRAL) -> Image.Image:
    """Дополняет до квадрата, не обрезая (центр-кроп отрезал бы части игрушки)."""
    s = max(im.size)
    out = Image.new("RGB", (s, s), fill)
    out.paste(im, ((s - im.width) // 2, (s - im.height) // 2))
    return out


def views(im: Image.Image, for_query: bool) -> tuple[dict[str, Image.Image], np.ndarray | None]:
    """Набор видов одного изображения и цвет объекта (None, если объект не выделился).

    full    — кадр целиком;
    obj     — вырезанный объект на белом;
    crop    — кроп по объекту вместе с фоном;
    obj_flip (только для запроса) — зеркальный объект: на фото из отзыва
              игрушку часто снимают с другой стороны.
    """
    out, color = {"full": im}, None
    cut = cut_object(im)
    if cut is not None:
        obj, crop, color = cut
        out["obj"] = obj
        out["crop"] = crop
        if for_query:
            out["obj_flip"] = ImageOps.mirror(obj)
    return out, color
