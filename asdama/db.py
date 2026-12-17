"""Сборка тестовой базы и индекса."""
from __future__ import annotations

import json
import re

import numpy as np
from rich.console import Console
from rich.progress import track

from .config import ARTICLES, CATALOG, CROPS, IMAGES, INDEX, MODELS
from .preprocess import HUE_BINS, load_rgb, views

COLOR_DIM = HUE_BINS * 2 + 3
from .wb import WBClient

console = Console()


def read_articles(path=ARTICLES) -> list[int]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"\s*(\d{5,})", line)
        if m:
            out.append(int(m.group(1)))
    return list(dict.fromkeys(out))


def load_catalog() -> dict[int, dict]:
    if not CATALOG.exists():
        raise SystemExit("База не собрана: запустите `python -m asdama build-db`.")
    return {c["nm"]: c for c in json.loads(CATALOG.read_text(encoding="utf-8"))}


def build_db(max_photos: int = 10) -> None:
    """Скачивает карточки из articles.txt: точное название, ссылку и фото."""
    nms = read_articles()
    wb = WBClient()
    catalog, failed = [], []
    for nm in track(nms, description=f"Карточки WB ({len(nms)})"):
        try:
            card = wb.card(nm)
            folder = IMAGES / str(nm)
            folder.mkdir(parents=True, exist_ok=True)
            paths = []
            for i in range(1, min(card["photo_count"], max_photos) + 1):
                p = folder / f"{i}.webp"
                if not p.exists():
                    p.write_bytes(wb.image(nm, i))
                paths.append(p.relative_to(IMAGES.parent).as_posix())
            card["images"] = paths
            catalog.append(card)
        except Exception as e:  # одна битая карточка не должна ронять сборку
            failed.append((nm, str(e)))
    CATALOG.write_text(json.dumps(catalog, ensure_ascii=False, indent=1), encoding="utf-8")
    n_img = sum(len(c["images"]) for c in catalog)
    console.print(f"[green]Готово:[/] {len(catalog)} карточек, {n_img} фото → {CATALOG}")
    for nm, err in failed:
        console.print(f"[red]Не загружено {nm}:[/] {err}")


def build_index() -> None:
    """Считает векторы всех видов всех фото каталога."""
    from .embed import Embedder

    catalog = load_catalog()
    rows, ims, colors = [], [], []
    items = [(nm, p) for nm, c in catalog.items() for p in c["images"]]
    for nm, rel in track(items, description="Вырезание объектов (rembg)"):
        im = load_rgb(IMAGES.parent / rel)
        vs, color = views(im, for_query=False)
        for vname, v in vs.items():
            rows.append({"nm": nm, "image": rel, "view": vname})
            ims.append(v)
            colors.append(color if color is not None else np.full(COLOR_DIM, np.nan, np.float32))
            if vname == "obj":
                out = CROPS / rel.replace("/", "_").replace(".webp", ".jpg")
                out.parent.mkdir(parents=True, exist_ok=True)
                v.save(out, quality=85)

    INDEX.mkdir(parents=True, exist_ok=True)
    np.save(INDEX / "colors.npy", np.stack(colors))
    for key, cfg in MODELS.items():
        with console.status(f"Векторы {cfg['hf']} для {len(ims)} изображений…"):
            emb = Embedder(cfg["hf"])(ims)
        np.save(INDEX / f"{key}.npy", emb.astype(np.float16))
    (INDEX / "rows.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    console.print(f"[green]Индекс готов:[/] {len(catalog)} карточек, {len(items)} фото, {len(rows)} видов → {INDEX}")
