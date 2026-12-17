"""Командная строка: python -m asdama <команда>."""
from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

import typer

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TQDM_DISABLE", "1")
warnings.filterwarnings("ignore")
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

app = typer.Typer(add_completion=False, help="Поиск игрушки ASDAMA по фото в тестовой базе карточек Wildberries.")


@app.command("build-db")
def build_db_cmd(max_photos: int = typer.Option(10, help="Сколько фото брать из карточки")):
    """Скачать карточки из articles.txt: точное название, артикул, ссылку и фото."""
    from .db import build_db

    build_db(max_photos)


@app.command("index")
def index_cmd():
    """Вырезать объекты на фото каталога и посчитать векторы."""
    from .db import build_index

    build_index()


@app.command("search")
def search_cmd(
    photos: list[Path] = typer.Argument(..., exists=True, help="Фото игрушки (можно несколько)"),
    no_open: bool = typer.Option(False, "--no-open", help="Не открывать HTML-отчёт"),
    debug: bool = typer.Option(False, "--debug", help="Показать top-5 со сходством"),
):
    """Найти игрушку по фото."""
    from PIL import UnidentifiedImageError

    from .report import console, print_error, print_result, write_html
    from .search import Engine

    with console.status("Загружаю модели и индекс…"):
        engine = Engine()
    for p in photos:
        try:
            with console.status(f"Ищу {p.name}…"):
                r = engine.search(p)
        except (UnidentifiedImageError, OSError, ValueError) as e:
            msg = "это не изображение или формат не поддерживается" if isinstance(e, UnidentifiedImageError) else str(e)
            print_error(p, msg)
            continue
        print_result(r, debug)
        out = write_html(r, open_browser=not no_open)
        console.print(f"[dim]Отчёт: {out}[/]")


@app.command("evaluate")
def evaluate_cmd(
    calibrate: bool = typer.Option(False, help="Подобрать пороги по тестовым фото"),
    save: bool = typer.Option(False, help="Сохранить подобранные пороги"),
):
    """Прогнать фото из test_photos/ и показать метрики."""
    from .evaluate import evaluate

    evaluate(calibrate, save)


if __name__ == "__main__":
    app()
