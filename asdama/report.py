"""Вывод результата: цветной текст в терминал и HTML-страница с фото."""
from __future__ import annotations

import base64
import io
import webbrowser
from pathlib import Path

from jinja2 import Template
from PIL import Image
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from .config import DATA, REPORTS
from .preprocess import load_rgb
from .search import AMBIGUOUS, FOUND, NOT_FOUND, Result

console = Console()

TITLES = {
    FOUND: ("Товар найден", "green"),
    AMBIGUOUS: ("Подходят несколько карточек — точный товар не определён", "yellow"),
    NOT_FOUND: ("Товар не найден в тестовой базе", "red"),
}


def title_for(r: Result) -> tuple[str, str]:
    """Заголовок ответа. Один неуверенный кандидат — не «несколько карточек»."""
    if r.status == AMBIGUOUS and len(r.candidates) == 1:
        return "Есть похожая карточка, но уверенности нет — точный товар не определён", "yellow"
    return TITLES[r.status]


def print_error(path: Path, err: str | Exception) -> None:
    console.print()
    console.print(Panel.fit(f"[bold red]Не удалось обработать файл[/]\n{err}", subtitle=Path(path).name))


def print_result(r: Result, debug: bool = False) -> None:
    title, color = title_for(r)
    console.print()
    console.print(f"[dim]Фото запроса: {Path(r.query).name} · поиск {r.seconds:.1f} с[/]")
    console.print(Panel.fit(f"[bold {color}]{title}[/]"))
    for i, c in enumerate(r.candidates, 1):
        prefix = "" if r.status == FOUND or len(r.candidates) == 1 else f"Вариант {i}. "
        console.print(f"[bold]{prefix}{c.name}[/]")
        console.print(f"  Артикул: [cyan]{c.nm}[/]")
        console.print(f"  Ссылка:  [link={c.link}]{c.link}[/link]")
        console.print(f"  Фото:    {(DATA / c.image).as_posix()}")
        console.print(f"  Сходство: {c.score:.3f}")
    if debug or r.status == NOT_FOUND:
        t = Table(title="Ближайшие карточки (для справки)", show_lines=False)
        for col in ("#", "Артикул", "Название", "Итог", "Форма", "Цвет", "Совпал вид"):
            t.add_column(col)
        for i, c in enumerate(r.ranking, 1):
            t.add_row(str(i), str(c.nm), c.name, f"{c.score:.3f}", f"{c.shape:.3f}",
                      "—" if c.color != c.color else f"{c.color:.2f}", f"{c.query_view} → {c.view}")
        console.print(t)


def _data_uri(im: Image.Image, side: int = 520) -> str:
    im = im.copy()
    im.thumbnail((side, side))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


HTML = Template("""<!DOCTYPE html>
<html lang="ru"><head><meta charset="utf-8"><title>{{ title }} — {{ qname }}</title>
<style>
 body{font-family:system-ui,Segoe UI,sans-serif;margin:24px;background:#f6f6f8;color:#1d1d1f}
 h1{font-size:22px;margin:0 0 4px} .st{padding:4px 10px;border-radius:6px;color:#fff;display:inline-block}
 .found{background:#1f9d55}.ambiguous{background:#c98a00}.not_found{background:#c0392b}
 .row{display:flex;gap:20px;align-items:flex-start;flex-wrap:wrap;margin-top:18px}
 .card{background:#fff;border-radius:12px;padding:12px;box-shadow:0 1px 4px #0001;width:230px}
 .card img{width:100%;height:260px;object-fit:contain;border-radius:8px;background:#eee} .q{width:230px;outline:2px solid #4a6cf7}
 .name{font-weight:600;margin:10px 0 6px} .meta{font-size:14px;color:#555;line-height:1.6;overflow-wrap:anywhere}
 .views img{width:64px;height:64px;margin:4px 4px 0 0;border-radius:6px} small{color:#888}
 table{border-collapse:collapse;margin-top:24px;background:#fff} td,th{padding:6px 10px;border-bottom:1px solid #eee;font-size:14px;text-align:left}
</style></head><body>
<h1>Поиск игрушки по фото</h1>
<div class="st {{ status }}">{{ title }}</div> <small>{{ seconds }} с</small>
<div class="row">
 <div class="card q"><div class="name">Фото запроса</div><img src="{{ query_img }}">
  <div class="views"><small>Что видит модель:</small><br>{% for n, v in qviews %}<img src="{{ v }}" title="{{ n }}">{% endfor %}</div>
 </div>
 {% for c in cands %}
 <div class="card">
  <img src="{{ c.img }}">
  <div class="name">{% if many %}Вариант {{ loop.index }}. {% endif %}{{ c.name }}</div>
  <div class="meta">Артикул: <b>{{ c.nm }}</b><br>
  <a href="{{ c.link }}" target="_blank">{{ c.link }}</a><br>Сходство: {{ "%.3f"|format(c.score) }}</div>
 </div>
 {% endfor %}
</div>
<table><tr><th>#</th><th>Артикул</th><th>Название из карточки</th><th>Сходство</th></tr>
{% for c in ranking %}<tr><td>{{ loop.index }}</td><td>{{ c.nm }}</td><td>{{ c.name }}</td><td>{{ "%.3f"|format(c.score) }}</td></tr>{% endfor %}
</table></body></html>""")


def write_html(r: Result, open_browser: bool = True) -> Path:
    REPORTS.mkdir(exist_ok=True)
    cands = [dict(vars(c), img=_data_uri(load_rgb(DATA / c.image))) for c in r.candidates]
    page = HTML.render(
        title=title_for(r)[0], status=r.status, qname=Path(r.query).name,
        seconds=f"{r.seconds:.1f}", query_img=_data_uri(load_rgb(r.query)),
        qviews=[(n, _data_uri(v, 200)) for n, v in r.query_views.items()],
        cands=cands, many=len(cands) > 1, ranking=r.ranking,
    )
    out = REPORTS / f"{Path(r.query).stem}.html"
    out.write_text(page, encoding="utf-8")
    if open_browser:
        webbrowser.open(out.resolve().as_uri())
    return out
