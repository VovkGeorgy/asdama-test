"""Проверка на фото из отзывов и подбор порогов.

test_photos/in_db/<артикул>_*.jpg     — игрушка есть в базе, правильный ответ — этот артикул;
test_photos/not_in_db/<артикул>_*.jpg — игрушки нет в базе, правильный ответ — «не найдено».
"""
from __future__ import annotations

import itertools
import re
from dataclasses import replace
from pathlib import Path

from rich.console import Console
from rich.table import Table

from .config import TEST_PHOTOS, Thresholds
from .search import AMBIGUOUS, FOUND, NOT_FOUND, Engine

console = Console()
EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _photos(sub: str) -> list[tuple[Path, int | None]]:
    out = []
    for p in sorted((TEST_PHOTOS / sub).glob("*")):
        if p.suffix.lower() in EXT:
            m = re.match(r"(\d{5,})", p.stem)
            out.append((p, int(m.group(1)) if m else None))
    return out


def outcome(in_db: bool, expected: int | None, status: str, cands) -> str:
    """Классификация ответа: верно / частично / ошибка."""
    nms = [c.nm for c in cands]
    if not in_db:
        return {NOT_FOUND: "верно", AMBIGUOUS: "частично"}.get(status, "ошибка")
    if status == FOUND:
        return "верно" if nms == [expected] else "ошибка"
    if status == AMBIGUOUS:
        return "частично" if expected in nms else "ошибка"
    return "ошибка"


def _score(rows, engine: Engine, th: Thresholds) -> float:
    """Польза набора порогов: верно +1, частично +0.4, ложное «найдено» −2, прочие ошибки −1."""
    total = 0.0
    for in_db, exp, ranking in rows:
        engine.th = th
        st, cands = engine.decide(ranking)
        o = outcome(in_db, exp, st, cands)
        wrong_found = st == FOUND and o == "ошибка"
        total += {"верно": 1.0, "частично": 0.4}.get(o, -2.0 if wrong_found else -1.0)
    return total


def evaluate(calibrate: bool = False, save: bool = False) -> None:
    engine = Engine()
    data = [(True, *x) for x in _photos("in_db")] + [(False, *x) for x in _photos("not_in_db")]
    if not data:
        raise SystemExit(f"Нет фото в {TEST_PHOTOS}/in_db и {TEST_PHOTOS}/not_in_db")

    rows = []
    with console.status("Прогоняю тестовые фото…"):
        for in_db, path, exp in data:
            ranking, _ = engine.rank(path)
            rows.append((in_db, exp, ranking, path))

    if calibrate:
        base = engine.th
        best, best_th = None, base
        for found, margin, low, window in itertools.product(
            [x / 100 for x in range(45, 86)], [0.0, 0.01, 0.02, 0.03, 0.05, 0.08],
            [x / 100 for x in range(35, 76)], [0.03, 0.05, 0.08],
        ):
            if low > found:
                continue
            th = replace(base, found=found, margin=margin, low=low, window=window)
            s = _score([r[:3] for r in rows], engine, th)
            # при равной пользе — пороги посередине «безопасной зоны»: строже на «найдено»
            key = (s, found, -low)
            if best is None or key > best:
                best, best_th = key, th
        engine.th = best_th
        console.print(f"[bold]Подобранные пороги:[/] {best_th}  (польза {best[0]:.1f} из {len(rows)})")
        if len(rows) < 20:
            console.print("[yellow]Мало тестовых фото: пороги подогнаны под этот набор, нужна проверка на новых фото.[/]")
        if save:
            best_th.save()
            console.print("[green]Пороги сохранены в data/thresholds.json[/]")

    t = Table(title=f"Проверка на {len(rows)} фото из отзывов")
    for col in ("Фото", "Ожидается", "Ответ", "Top-1 (сходство)", "Top-2", "Итог"):
        t.add_column(col)
    stats = {}
    top1 = top3 = n_in = 0
    for in_db, exp, ranking, path in rows:
        st, cands = engine.decide(ranking)
        o = outcome(in_db, exp, st, cands)
        stats[(in_db, o)] = stats.get((in_db, o), 0) + 1
        if in_db:
            n_in += 1
            top1 += ranking[0].nm == exp
            top3 += exp in [c.nm for c in ranking[:3]]
        ans = {FOUND: f"найдено {cands[0].nm}" if cands else "", AMBIGUOUS: f"{len(cands)} вар.: " + ", ".join(str(c.nm) for c in cands), NOT_FOUND: "не найдено"}[st]
        color = {"верно": "green", "частично": "yellow", "ошибка": "red"}[o]
        r1, r2 = ranking[0], ranking[1]
        mark = lambda c: ("✓ " if c.nm == exp else "") + f"{c.nm} ({c.score:.3f})"
        t.add_row(path.name, str(exp) if in_db else "не найдено", ans, mark(r1), mark(r2), f"[{color}]{o}[/]")
    console.print(t)

    if n_in:
        console.print(f"В базе ({n_in} фото): top-1 {top1}/{n_in}, в top-3 {top3}/{n_in}; "
                      f"верно {stats.get((True, 'верно'), 0)}, частично (среди вариантов) {stats.get((True, 'частично'), 0)}, "
                      f"ошибка {stats.get((True, 'ошибка'), 0)}")
    n_out = len(rows) - n_in
    if n_out:
        console.print(f"Не в базе ({n_out} фото): верно «не найдено» {stats.get((False, 'верно'), 0)}, "
                      f"варианты {stats.get((False, 'частично'), 0)}, ложное «найдено» {stats.get((False, 'ошибка'), 0)}")
    console.print(f"Пороги: {engine.th}")
