"""Пути, модели и пороги по умолчанию."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
IMAGES = DATA / "images"          # фото из карточек: data/images/<артикул>/<n>.webp
CROPS = DATA / "crops"            # кеш вырезанных объектов (для отладки и отчётов)
INDEX = DATA / "index"            # векторы и их описание
CATALOG = DATA / "catalog.json"   # артикул, точное название, ссылка, список фото
THRESHOLDS = DATA / "thresholds.json"
ARTICLES = ROOT / "articles.txt"
TEST_PHOTOS = ROOT / "test_photos"
REPORTS = ROOT / "reports"

# Модели векторизации и их вес в итоговом сходстве.
MODELS = {
    "dinov2": {"hf": "facebook/dinov2-large", "weight": 1.0},
    "siglip": {"hf": "google/siglip-base-patch16-384", "weight": 1.0},
}

# Штраф за несовпадение цвета: итог = сходство_формы − COLOR_WEIGHT × (1 − сходство_цвета).
# Выключен: на тестовых фото маска объекта захватывает фон (покрывало, ковёр),
# цвет получается шумным и ухудшал ранжирование. Сравнение цвета видно в --debug.
COLOR_WEIGHT = 0.0

# Модель вырезания объекта из фона (rembg).
REMBG_MODEL = "isnet-general-use"


@dataclass
class Thresholds:
    """Правила решения по сходству (косинус, 0..1)."""

    found: float = 0.75    # top-1 не ниже этого → кандидат на «найдено»
    margin: float = 0.05   # и отрыв от второго варианта не меньше этого
    low: float = 0.70      # ниже этого ничего не подходит → «не найдено»
    window: float = 0.05   # в «несколько вариантов» берём карточки не дальше window от лучшей

    @classmethod
    def load(cls) -> "Thresholds":
        if THRESHOLDS.exists():
            return cls(**json.loads(THRESHOLDS.read_text(encoding="utf-8")))
        return cls()

    def save(self) -> None:
        THRESHOLDS.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
