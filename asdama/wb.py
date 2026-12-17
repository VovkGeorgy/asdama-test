"""Загрузка карточек Wildberries по артикулу из открытого CDN.

Карточка лежит по адресу /vol{nm//100000}/part{nm//1000}/{nm}/info/ru/card.json,
фото — /images/big/{i}.webp. Гео-CDN (mow-basket-cdn-NN.geobasket.ru) отдаёт
любую карточку с любого номера хоста, поэтому перебирать хосты не нужно.
"""
from __future__ import annotations

import time

import httpx

HOSTS = [
    "https://mow-basket-cdn-01.geobasket.ru",
    "https://mow-basket-cdn-02.geobasket.ru",
    "https://mow-basket-cdn-03.geobasket.ru",
]
HEADERS = {"User-Agent": "Mozilla/5.0 (asdama-search prototype)"}


def product_link(nm: int) -> str:
    return f"https://www.wildberries.ru/catalog/{nm}/detail.aspx"


def _path(nm: int) -> str:
    return f"/vol{nm // 100000}/part{nm // 1000}/{nm}"


class WBClient:
    def __init__(self, timeout: float = 10.0, pause: float = 0.15):
        self.http = httpx.Client(timeout=timeout, headers=HEADERS, follow_redirects=True)
        self.pause = pause

    def _get(self, path: str) -> httpx.Response:
        last: Exception | None = None
        for attempt in range(3):
            for host in HOSTS:
                try:
                    r = self.http.get(host + path)
                    if r.status_code == 200:
                        time.sleep(self.pause)
                        return r
                    if r.status_code == 404:
                        last = FileNotFoundError(host + path)
                        continue
                    last = RuntimeError(f"HTTP {r.status_code}: {host + path}")
                except httpx.HTTPError as e:
                    last = e
            time.sleep(1.0 + attempt)
        raise RuntimeError(f"Не удалось загрузить {path}: {last}")

    def card(self, nm: int) -> dict:
        j = self._get(_path(nm) + "/info/ru/card.json").json()
        return {
            "nm": nm,
            "name": j["imt_name"],  # точное название из карточки
            "brand": (j.get("selling") or {}).get("brand_name"),
            "subject": j.get("subj_name"),
            "imt_id": j.get("imt_id"),
            "photo_count": (j.get("media") or {}).get("photo_count") or 0,
            "link": product_link(nm),
        }

    def image(self, nm: int, i: int) -> bytes:
        return self._get(f"{_path(nm)}/images/big/{i}.webp").content
