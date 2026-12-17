"""Векторизация изображений.

DINOv2 обучена без подписей, на самоконтроле: её признаки хорошо различают
конкретный экземпляр (форму, детали), а не только «класс» объекта.
Вектор = [CLS-токен ; среднее по патчам], L2-нормированный.

SigLIP обучена на парах «картинка — текст» и лучше понимает, ЧТО изображено
(персонаж, раскраска). Вместе они дополняют друг друга.
"""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image

from .preprocess import square

IMAGENET = (np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32))
HALF = (np.array([0.5, 0.5, 0.5], np.float32), np.array([0.5, 0.5, 0.5], np.float32))


def device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


class Embedder:
    def __init__(self, hf_name: str):
        self.dev = device()
        self.dtype = torch.float16 if self.dev == "cuda" else torch.float32
        self.siglip = "siglip" in hf_name
        if self.siglip:
            from transformers import SiglipVisionModel

            self.model = SiglipVisionModel.from_pretrained(hf_name, dtype=self.dtype)
            self.size = self.model.config.image_size
            self.norm = HALF
        else:
            from transformers import AutoModel

            self.model = AutoModel.from_pretrained(hf_name, dtype=self.dtype)
            self.size = 336  # кратно 14 — размеру патча DINOv2
            self.norm = IMAGENET
        self.model = self.model.to(self.dev).eval()

    def _tensor(self, ims: list[Image.Image]) -> torch.Tensor:
        mean, std = self.norm
        arr = []
        for im in ims:
            im = square(im).resize((self.size, self.size), Image.BICUBIC)
            x = (np.asarray(im, dtype=np.float32) / 255.0 - mean) / std
            arr.append(x.transpose(2, 0, 1))
        return torch.from_numpy(np.stack(arr)).to(self.dev, self.dtype)

    @torch.inference_mode()
    def __call__(self, ims: list[Image.Image], batch: int = 16) -> np.ndarray:
        out = []
        for i in range(0, len(ims), batch):
            o = self.model(pixel_values=self._tensor(ims[i : i + batch]))
            if self.siglip:
                v = o.pooler_output.float()
            else:
                h = o.last_hidden_state
                v = torch.cat([h[:, 0], h[:, 1:].mean(1)], dim=1).float()
            out.append(torch.nn.functional.normalize(v, dim=1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 1), np.float32)
