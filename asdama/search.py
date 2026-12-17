"""Поиск по фото и решение «найдено / несколько вариантов / не найдено»."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import COLOR_WEIGHT, INDEX, MODELS, Thresholds
from .db import load_catalog
from .preprocess import color_similarity, load_rgb, views

FOUND, AMBIGUOUS, NOT_FOUND = "found", "ambiguous", "not_found"


@dataclass
class Candidate:
    nm: int
    name: str
    link: str
    score: float
    image: str        # фото карточки, которое совпало лучше всего
    view: str         # какой вид карточки совпал (full/obj/crop)
    query_view: str   # какой вид запроса совпал
    shape: float = 0.0  # сходство DINOv2 (форма, детали)
    color: float = float("nan")  # сходство цвета объекта


@dataclass
class Result:
    query: str
    status: str
    candidates: list[Candidate]          # то, что показываем пользователю (0–3)
    ranking: list[Candidate]             # top-5 для отладки и оценки
    query_views: dict = field(default_factory=dict)
    seconds: float = 0.0


class Engine:
    def __init__(self, thresholds: Thresholds | None = None):
        from .embed import Embedder

        self.th = thresholds or Thresholds.load()
        self.catalog = load_catalog()
        if not (INDEX / "rows.json").exists():
            raise SystemExit("Индекс не построен: запустите `python -m asdama index`.")
        self.rows = json.loads((INDEX / "rows.json").read_text(encoding="utf-8"))
        self.row_nm = np.array([r["nm"] for r in self.rows])
        self.models = {}
        for key, cfg in MODELS.items():
            emb = np.load(INDEX / f"{key}.npy").astype(np.float32)
            self.models[key] = (Embedder(cfg["hf"]), emb, cfg["weight"])
        self.colors = np.load(INDEX / "colors.npy")
        self.nms = np.unique(self.row_nm)

    def rank(self, path: str | Path, top: int = 5, color_weight: float = COLOR_WEIGHT) -> tuple[list[Candidate], dict]:
        qv, qcolor = views(load_rgb(path), for_query=True)
        qnames, qims = list(qv), list(qv.values())
        total_w = sum(w for _, _, w in self.models.values())
        sims = None
        for emb_model, emb, w in self.models.values():
            s = emb_model(qims) @ emb.T * (w / total_w)  # (виды запроса, строки индекса)
            sims = s if sims is None else sims + s

        best_q = sims.argmax(0)             # лучший вид запроса для каждой строки
        shape = sims.max(0)
        # Цвет: если у запроса или у фото карточки объект не выделился — нейтрально (0.5).
        color = np.full(len(self.rows), np.nan, np.float32)
        if qcolor is not None:
            color = color_similarity(qcolor, self.colors)
        row_score = shape - color_weight * (1 - np.nan_to_num(color, nan=0.5))

        out = []
        for nm in self.nms:
            idx = np.where(self.row_nm == nm)[0]
            j = idx[row_score[idx].argmax()]
            c = self.catalog[int(nm)]
            out.append(Candidate(int(nm), c["name"], c["link"], float(row_score[j]),
                                 self.rows[j]["image"], self.rows[j]["view"], qnames[best_q[j]],
                                 float(shape[j]), float(color[j])))
        out.sort(key=lambda c: -c.score)
        return out[:top], qv

    def decide(self, ranking: list[Candidate]) -> tuple[str, list[Candidate]]:
        th = self.th
        s1 = ranking[0].score
        s2 = ranking[1].score if len(ranking) > 1 else 0.0
        if s1 < th.low:
            return NOT_FOUND, []
        if s1 >= th.found and s1 - s2 >= th.margin:
            return FOUND, ranking[:1]
        close = [c for c in ranking if c.score >= max(th.low, s1 - th.window)]
        return AMBIGUOUS, close[:3]

    def search(self, path: str | Path) -> Result:
        t = time.perf_counter()
        ranking, qv = self.rank(path)
        status, cands = self.decide(ranking)
        return Result(str(path), status, cands, ranking, qv, time.perf_counter() - t)
