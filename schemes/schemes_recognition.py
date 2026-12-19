#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Распознавание комбинационных логических схем по растровым изображениям.

Вход:  PNG-файл со схемой (белый фон, чёрные тонкие линии, прямоугольные
       условные обозначения вентилей с символом «&» или «1» внутри).
Выход: восстановленный список соединений (netlist), логические выражения
       вентилей и выходов, таблицы истинности, минимальные ДНФ, размеченные
       изображения.

Используемые библиотеки: numpy, opencv-python (cv2), scikit-image
(скелетонизация), Pillow (шрифты для эталонных шаблонов символов).

Запуск:
    python schemes_recognition.py --outdir tests/results
(по умолчанию берутся tests/images/schem1.png и tests/images/schem2.png)

Важно: в программе нет заранее заданных логических функций. Она находит
корпуса вентилей, классифицирует символ внутри корпуса, находит кружки
инверсии, точки соединения и прослеживает проводники. Логические выражения
строятся уже по результатам этой обработки.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from skimage.morphology import skeletonize

# ---------------------------------------------------------------------------
# Пороговые параметры обработки изображения
# ---------------------------------------------------------------------------

INK_THRESHOLD = 160          # пиксель темнее -> «чернила»
GLYPH_THRESHOLD = 128        # порог для выделения символа внутри корпуса
DILATIONS = (1, 2, 3)        # радиусы морфологического утолщения
MIN_AREA_FRAC = 0.0005       # минимальная доля площади кадра для корпуса
ASPECT_RANGE = (1.15, 2.4)   # допустимое отношение высота/ширина корпуса
FILL_MIN = 0.80              # минимальная заполненность прямоугольника корпусом

# ---------------------------------------------------------------------------
# 1. Загрузка и бинаризация
# ---------------------------------------------------------------------------


def load_rgb(path: str | Path) -> np.ndarray:
    """Загрузить изображение как массив RGB uint8."""
    im = Image.open(path).convert("RGB")
    return np.asarray(im)


def make_ink_mask(rgb: np.ndarray, threshold: int = INK_THRESHOLD) -> np.ndarray:
    """Бинарная маска «чернил»: тёмные пиксели (линии, символы, рамки).

    Голубые точки соединения на схеме 2 в градациях серого тоже темнее
    порога, поэтому отдельная цветовая сегментация не нужна.
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return (gray < threshold).astype(np.uint8)


def runs_1d(values: Iterable[int]) -> list[tuple[int, int]]:
    """Непрерывные серии единиц в одномерном массиве: [(начало, конец), ...]."""
    out = []
    start = None
    vals = list(values)
    for i, v in enumerate(vals):
        if v and start is None:
            start = i
        elif not v and start is not None:
            out.append((start, i - 1))
            start = None
    if start is not None:
        out.append((start, len(vals) - 1))
    return out


# ---------------------------------------------------------------------------
# 2. Поиск корпусов вентилей
# ---------------------------------------------------------------------------


@dataclass
class GateBody:
    """Корпус вентиля: прямоугольник, найденный как «дырка» в утолщённой маске."""

    x: int
    y: int
    w: int
    h: int
    dil: int  # радиус утолщения, при котором область обнаружилась

    @property
    def interior(self) -> tuple[int, int, int, int]:
        """Приблизительные внутренние границы корпуса (x0, y0, x1, y1)."""
        return (self.x - self.dil, self.y - self.dil,
                self.x + self.w + self.dil - 1, self.y + self.h + self.dil - 1)

    @property
    def outer(self) -> tuple[int, int, int, int]:
        """Внешние границы рамки: внутренние границы плюс толщина линии."""
        x0, y0, x1, y1 = self.interior
        return (x0 - 2, y0 - 2, x1 + 2, y1 + 2)

    @property
    def center(self) -> tuple[float, float]:
        x0, y0, x1, y1 = self.outer
        return ((x0 + x1) / 2, (y0 + y1) / 2)


def _enclosed_white_regions(mask: np.ndarray, dil: int):
    """Белые связные области, полностью окружённые чернилами после утолщения.

    Утолщение (дилатация) замыкает разрывы рамок, которые появляются там, где
    к корпусу примыкают провода или кружок инверсии. Возвращает статистику
    связных компонент белого фона, не касающихся границы кадра.
    """
    k = 2 * dil + 1
    thick = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    background = (1 - thick).astype(np.uint8)
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(background, 4)
    exterior = labels[0, 0]
    out = []
    for i in range(1, n):
        if i == exterior:
            continue
        x, y, w, h, area = stats[i]
        out.append({"label": i, "x": int(x), "y": int(y), "w": int(w),
                    "h": int(h), "area": int(area),
                    "cx": float(centroids[i][0]), "cy": float(centroids[i][1])})
    return out


def detect_gate_candidates(mask: np.ndarray) -> list[GateBody]:
    """Найти кандидатов в корпуса вентилей среди замкнутых областей.

    Кандидат — крупная область, похожая на вытянутый вертикальный
    прямоугольник. Один и тот же корпус может обнаружиться при разных
    радиусах утолщения, поэтому кандидаты с совпадающим центром
    объединяются; остаётся вариант с наибольшей площадью.
    """
    H, W = mask.shape
    raw = []
    for r in DILATIONS:
        for reg in _enclosed_white_regions(mask, r):
            w, h, area = reg["w"], reg["h"], reg["area"]
            if area < MIN_AREA_FRAC * H * W:
                continue
            if w == 0 or not (ASPECT_RANGE[0] <= h / w <= ASPECT_RANGE[1]):
                continue
            if area / (w * h) < FILL_MIN:
                continue
            raw.append((reg["cx"], reg["cy"], GateBody(reg["x"], reg["y"],
                                                        w, h, r), area))

    raw.sort(key=lambda t: -t[3])
    chosen: list[tuple[float, float, GateBody, int]] = []
    for cx, cy, body, area in raw:
        duplicate = False
        for cx2, cy2, _body2, _area2 in chosen:
            if (abs(cx - cx2) < 0.25 * max(body.w, body.h)
                    and abs(cy - cy2) < 0.25 * max(body.w, body.h)):
                duplicate = True
                break
        if not duplicate:
            chosen.append((cx, cy, body, area))

    bodies = [b for _cx, _cy, b, _a in chosen]
    bodies.sort(key=lambda b: (b.y, b.x))
    return bodies


# ---------------------------------------------------------------------------
# 3. Классификация символа внутри корпуса по эталонным шаблонам
# ---------------------------------------------------------------------------

_GLYPH_TEMPLATES: Optional[dict[str, list[np.ndarray]]] = None
_FONT_PATHS: Optional[list[str]] = None


def _find_font_paths() -> list[str]:
    """Найти TTF-шрифты для эталонов (DejaVu/STIX из matplotlib и системные)."""
    paths: list[str] = []
    try:
        os.environ.setdefault(
            "MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "psrs-mplconfig"))
        import matplotlib

        fdir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
        for name in ("DejaVuSans.ttf", "DejaVuSans-Bold.ttf", "DejaVuSerif.ttf",
                     "STIXGeneral.ttf", "cmmi10.ttf"):
            p = fdir / name
            if p.exists():
                paths.append(str(p))
    except Exception:
        pass
    # запасной вариант: системные шрифты
    for cand in ("/System/Library/Fonts/Supplemental/Arial.ttf",
                 "/System/Library/Fonts/Helvetica.ttc",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                 "C:/Windows/Fonts/arial.ttf"):
        if os.path.exists(cand) and cand not in paths:
            paths.append(cand)
    if not paths:
        raise RuntimeError("Не найдены TTF-шрифты для эталонных шаблонов символов")
    return paths


def _normalize_bitmap(bitmap: np.ndarray, size: int = 32, pad: int = 2) -> np.ndarray:
    """Вписать бинарный символ в квадрат size x size, сохранив пропорции."""
    h, w = bitmap.shape
    scale = (size - 2 * pad) / max(h, w)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    resized = cv2.resize(bitmap.astype(np.uint8) * 255, (nw, nh),
                         interpolation=cv2.INTER_AREA)
    canvas = np.zeros((size, size), np.uint8)
    y0 = (size - nh) // 2
    x0 = (size - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = resized
    return canvas


def _make_glyph_templates() -> dict[str, list[np.ndarray]]:
    """Нарисовать эталоны «&» и «1» несколькими шрифтами и нормализовать их."""
    global _GLYPH_TEMPLATES, _FONT_PATHS
    if _GLYPH_TEMPLATES is not None:
        return _GLYPH_TEMPLATES
    font_paths = _find_font_paths()
    _FONT_PATHS = font_paths
    templates: dict[str, list[np.ndarray]] = {"&": [], "1": []}
    for font_path in font_paths:
        try:
            font = ImageFont.truetype(font_path, 200)
        except Exception:
            continue
        for ch in ("&", "1"):
            canvas = Image.new("L", (400, 400), 0)
            ImageDraw.Draw(canvas).text((50, 20), ch, fill=255, font=font)
            arr = np.asarray(canvas)
            ys, xs = np.where(arr > 50)
            if len(xs) == 0:
                continue
            crop = (arr[ys.min():ys.max() + 1, xs.min():xs.max() + 1] > 80).astype(np.uint8)
            templates[ch].append(_normalize_bitmap(crop))
    if not templates["&"] or not templates["1"]:
        raise RuntimeError("Не удалось построить эталонные шаблоны символов")
    _GLYPH_TEMPLATES = templates
    return templates


def extract_glyph(gray: np.ndarray, body: GateBody) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Выделить символ внутри корпуса.

    Берём все связные компоненты «чернил» внутри внутренней области корпуса,
    которые не касаются её границы (рамка и кружок инверсии касаются границы,
    а символ — нет). Из них выбираем самую крупную.
    """
    x0, y0, x1, y1 = body.interior
    sub = (gray[y0:y1 + 1, x0:x1 + 1] < GLYPH_THRESHOLD).astype(np.uint8)
    n, labels, stats, _cent = cv2.connectedComponentsWithStats(sub, 8)
    best = None
    for i in range(1, n):
        bx, by, bw, bh, area = stats[i]
        inside = bx > 0 and by > 0 and bx + bw < sub.shape[1] and by + bh < sub.shape[0]
        if inside and (best is None or area > best[0]):
            best = (int(area), i, int(bx), int(by), int(bw), int(bh))
    if best is None:
        raise RuntimeError("Внутри корпуса не найден символ вентиля")
    _area, i, bx, by, bw, bh = best
    glyph = (labels[by:by + bh, bx:bx + bw] == i).astype(np.uint8)
    return glyph, (x0 + bx, y0 + by, bw, bh)


def classify_glyph(glyph: np.ndarray) -> dict:
    """Сравнить символ с эталонами «&» и «1» (IoU после нормализации).

    Для каждого класса берётся максимум по шрифтам. Возвращает метку,
    оценки классов и запас (margin) между лучшим и вторым классом.
    """
    templates = _make_glyph_templates()
    norm = _normalize_bitmap(glyph).astype(bool)
    scores: dict[str, float] = {}
    details: dict[str, list[float]] = {}
    for ch, variants in templates.items():
        per_font = []
        for t in variants:
            tb = t.astype(bool)
            inter = int((norm & tb).sum())
            union = int((norm | tb).sum())
            per_font.append(inter / union if union else 0.0)
        details[ch] = [round(v, 4) for v in per_font]
        scores[ch] = round(max(per_font), 4)
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    label, best = ranked[0]
    margin = round(best - ranked[1][1], 4)
    return {"glyph": label, "scores": scores, "margin": margin,
            "scores_by_font": details}


# ---------------------------------------------------------------------------
# 4. Кружки инверсии (малые замкнутые области у правой границы корпуса)
# ---------------------------------------------------------------------------


def detect_bubbles(mask: np.ndarray, bodies: list[GateBody]) -> list[Optional[dict]]:
    """Найти кружок инверсии на выходе каждого вентиля.

    Внутренность кружка — маленькая замкнутая белая область, которая
    становится видимой как «дырка» после утолщения маски. Ищем такие
    области около правой границы корпуса, в пределах его высоты.
    """
    H, W = mask.shape
    small = []
    for r in DILATIONS:
        for reg in _enclosed_white_regions(mask, r):
            w, h, area = reg["w"], reg["h"], reg["area"]
            if not (3 <= w <= 40 and 3 <= h <= 40 and area >= 4):
                continue
            if area / (w * h) < 0.4:
                continue
            small.append({**reg, "r": r})

    result: list[Optional[dict]] = []
    used: set[int] = set()
    for body in bodies:
        ox0, oy0, ox1, oy1 = body.outer
        cands = []
        for i, s in enumerate(small):
            if i in used:
                continue
            if not (ox1 - 15 <= s["cx"] <= ox1 + 20):
                continue
            if not (oy0 <= s["cy"] <= oy1):
                continue
            cands.append((s["area"], i))
        if not cands:
            result.append(None)
            continue
        # самый крупный след (наименьшее утолщение) -> наиболее полный контур
        _area, idx = max(cands)
        used.add(idx)
        s = small[idx]
        cx, cy = s["cx"], s["cy"]
        radius = max(s["w"], s["h"]) / 2 + s["r"] + 3
        result.append({"cx": round(cx, 2), "cy": round(cy, 2),
                       "radius": round(float(radius), 2),
                       "hole_w": s["w"], "hole_h": s["h"], "sigma": s["r"]})
    return result


# ---------------------------------------------------------------------------
# 5. Точки соединения (утолщения-«кляксы» в местах разветвления)
# ---------------------------------------------------------------------------


def detect_junction_dots(mask: np.ndarray, bodies: list[GateBody]) -> list[dict]:
    """Найти утолщения-точки соединения через преобразование расстояний.

    У обычной линии расстояние до фона невелико; в точке соединения
    чернила образуют «кляксу», где расстояние существенно больше. Порог
    выбирается адаптивно от максимального значения.
    """
    dt = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    threshold = max(1.6, 0.3 * float(dt.max()))
    core = (dt > threshold).astype(np.uint8)
    n, _labels, stats, centroids = cv2.connectedComponentsWithStats(core, 8)

    outer_boxes = [b.outer for b in bodies]
    dots = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        cx, cy = centroids[i]
        if area < 8:
            continue
        inside_gate = any(x0 <= cx <= x1 and y0 <= cy <= y1
                          for x0, y0, x1, y1 in outer_boxes)
        if inside_gate:
            continue
        radius = int(max(w, h) // 2) + 4
        dots.append({"cx": round(float(cx), 2), "cy": round(float(cy), 2),
                     "radius": int(radius), "area": int(area)})
    dots.sort(key=lambda d: (d["cy"], d["cx"]))
    return dots


# ---------------------------------------------------------------------------
# 6. Проводная сеть: скелет, разрывы в точках соединения и пересечения
# ---------------------------------------------------------------------------


def _label_patch(labels: np.ndarray, cx: float, cy: float, rad: int) -> set[int]:
    H, W = labels.shape
    x0, x1 = max(0, int(math.floor(cx - rad))), min(W - 1, int(math.ceil(cx + rad)))
    y0, y1 = max(0, int(math.floor(cy - rad))), min(H - 1, int(math.ceil(cy + rad)))
    patch = labels[y0:y1 + 1, x0:x1 + 1]
    return set(int(v) for v in np.unique(patch) if v > 0)


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n + 1))

    def find(self, a: int) -> int:
        while self.parent[a] != a:
            self.parent[a] = self.parent[self.parent[a]]
            a = self.parent[a]
        return a

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra

    def roots(self) -> set[int]:
        return {self.find(i) for i in range(1, len(self.parent))}


@dataclass
class WireNetwork:
    wire: np.ndarray                 # маска проводников без корпусов/кружков/точек
    parts: np.ndarray                # метки после разрезов в пересечениях
    n_parts: int
    uf: UnionFind
    crossing_centers: list[tuple[float, float]]
    crossing_radii: list[int]
    dot_centers: list[tuple[float, float]]
    part_stats: np.ndarray

    def net_of_label(self, lab: int) -> int:
        return self.uf.find(lab)

    def sample_net(self, anchor: tuple[float, float], rad: int = 3) -> int:
        labels = _label_patch(self.parts, anchor[0], anchor[1], rad)
        if not labels:
            # немного расширим поиск, если якорь попал на антиалиасинговый край
            labels = _label_patch(self.parts, anchor[0], anchor[1], rad + 2)
        if not labels:
            raise RuntimeError(f"Не найден проводник около точки {anchor}")
        roots = defaultdict(int)
        for lab in labels:
            roots[self.uf.find(lab)] += int((self.parts == lab).sum())
        return max(roots.items(), key=lambda kv: kv[1])[0]


def _skeleton_junctions(wire: np.ndarray):
    """Скелет и центры его разветвлений (пикселей со степенью >= 3)."""
    sk = skeletonize(wire.astype(bool))
    deg = cv2.filter2D(sk.astype(np.uint8), -1, np.ones((3, 3), np.float32)) - sk.astype(np.int32)
    jmask = (sk & (deg >= 3)).astype(np.uint8)
    n, _lab, stats, cent = cv2.connectedComponentsWithStats(jmask, 8)
    junctions = []
    for i in range(1, n):
        junctions.append((float(cent[i][0]), float(cent[i][1])))
    return sk, junctions


def _directions_after_cut(wire: np.ndarray, center: tuple[float, float], rad: int):
    """Разрезать проводник диском и вернуть метки ветвей и их направления."""
    tmp = wire.copy()
    cv2.circle(tmp, (int(round(center[0])), int(round(center[1]))), rad, 0, -1)
    n, labels, stats, _cent = cv2.connectedComponentsWithStats(tmp, 8)
    H, W = wire.shape
    x0 = max(0, int(center[0] - rad - 2)); x1 = min(W - 1, int(center[0] + rad + 2))
    y0 = max(0, int(center[1] - rad - 2)); y1 = min(H - 1, int(center[1] + rad + 2))
    labs = set(int(v) for v in np.unique(labels[y0:y1 + 1, x0:x1 + 1]) if v > 0)

    dirs = {}
    for lab in labs:
        ys, xs = np.where((labels == lab) & ((np.indices(wire.shape)[0] - center[1]) ** 2
                                              + (np.indices(wire.shape)[1] - center[0]) ** 2
                                              <= (rad + 14) ** 2))
        if len(xs) == 0:
            continue
        dx = float(xs.mean() - center[0]); dy = float(ys.mean() - center[1])
        norm = math.hypot(dx, dy) or 1.0
        dirs[lab] = (dx / norm, dy / norm)
    return dirs


def find_crossing_cuts(wire: np.ndarray) -> list[tuple[tuple[float, float], int]]:
    """Для каждого разветвления скелета подобрать радиус разреза.

    После удаления круга радиуса r вокруг перекрестия должны остаться ровно
    четыре ветви. Это и есть пересечение двух независимых проводников:
    токопроводящего соединения здесь нет (оно отмечалось бы точкой).
    """
    _sk, junctions = _skeleton_junctions(wire)
    cuts = []
    for c in junctions:
        chosen = None
        for rad in range(3, 26):
            dirs = _directions_after_cut(wire, c, rad)
            if len(dirs) == 4:
                chosen = rad
                break
        if chosen is None:
            # необычная вершина: попробуем разумный минимум
            chosen = 4
        cuts.append((c, chosen))
    return cuts


def build_wire_network(mask: np.ndarray, bodies: list[GateBody],
                       bubbles: list[Optional[dict]], dots: list[dict],
                       anchors: list[tuple[float, float]]) -> WireNetwork:
    """Удалить корпуса, кружки и точки; разрезать пересечения; объединить ветви.

    Шаги:
      1) вырезаем прямоугольники корпусов, кружки инверсии и диски точек;
      2) оставляем только компоненты, примыкающие к выводам вентилей или к
         точкам соединения (этим отбрасываются подписи и надписи формул);
      3) скелетом находим пересечения (степень >= 3) и вырезаем в них круги;
      4) в каждой точке соединения объединяем все подходящие ветви;
      5) в каждом пересечении объединяем противоположные ветви (провод
         продолжается «насквозь»), соседние — не объединяем.
    """
    wire = mask.copy()
    for b in bodies:
        ox0, oy0, ox1, oy1 = b.outer
        cv2.rectangle(wire, (ox0 - 2, oy0 - 2), (ox1 + 2, oy1 + 2), 0, -1)
    for bub in bubbles:
        if bub is not None:
            cv2.circle(wire, (int(round(bub["cx"])), int(round(bub["cy"]))),
                       int(round(bub["radius"])), 0, -1)
    for d in dots:
        cv2.circle(wire, (int(round(d["cx"])), int(round(d["cy"]))),
                   int(d["radius"]), 0, -1)

    # На исходных растровых схемах встречаются ступенчатые стыки линий,
    # где провод визуально непрерывен, но между пикселями есть зазор в 1 px.
    # Замыкание 3x3 склеивает такие зазоры и не соединяет далёкие линии.
    wire = cv2.morphologyEx(wire, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    ncc, cc, stats, _cent = cv2.connectedComponentsWithStats(wire, 8)
    keep: set[int] = set()
    H, W = wire.shape

    # компоненты рядом с выводами вентилей
    for ax, ay in anchors:
        patch = cc[max(0, int(ay) - 3):int(ay) + 4, max(0, int(ax) - 3):int(ax) + 4]
        keep.update(int(v) for v in patch.ravel() if v > 0)

    # компоненты, подходящие к точкам соединения (ветвь могла потерять якорь)
    yy, xx = np.indices(wire.shape)
    for d in dots:
        rad = d["radius"] + 6
        m = ((xx - d["cx"]) ** 2 + (yy - d["cy"]) ** 2 <= rad * rad) & (cc > 0)
        keep.update(int(v) for v in np.unique(cc[m]))
    keep.discard(0)

    wire2 = np.isin(cc, list(keep)).astype(np.uint8)

    # пересечения (после удаления точек соединения)
    cuts = find_crossing_cuts(wire2)

    wire3 = wire2.copy()
    for (cx, cy), rad in cuts:
        cv2.circle(wire3, (int(round(cx)), int(round(cy))), rad, 0, -1)

    nparts, parts, pstats, _pc = cv2.connectedComponentsWithStats(wire3, 8)
    uf = UnionFind(nparts - 1)

    # --- точки соединения: объединить все ветви около одной точки ---
    for d in dots:
        rad = d["radius"] + 6
        yy, xx = np.indices(wire3.shape)
        m = ((xx - d["cx"]) ** 2 + (yy - d["cy"]) ** 2 <= rad * rad) & (parts > 0)
        labs = sorted(set(int(v) for v in np.unique(parts[m])))
        for lab in labs[1:]:
            uf.union(labs[0], lab)

    # --- пересечения: соединить только «продолжения по прямой» ---
    crossing_centers = []
    crossing_radii = []
    for (cx, cy), rad in cuts:
        crossing_centers.append((cx, cy)); crossing_radii.append(rad)
        labs = _labels_near_circle(parts, cx, cy, rad)
        vec = {}
        for lab in labs:
            m = (parts == lab) & ((xx - cx) ** 2 + (yy - cy) ** 2 <= (rad + 16) ** 2)
            ys_, xs_ = np.where(m)
            if len(xs_) == 0:
                continue
            dx = float(xs_.mean() - cx); dy = float(ys_.mean() - cy)
            nr = math.hypot(dx, dy) or 1.0
            vec[lab] = (dx / nr, dy / nr)
        if len(vec) == 4:
            # ищем самую «противоположную» пару, объединяем её и оставшуюся пару
            pairs = []
            labs4 = list(vec)
            for i in range(4):
                for j in range(i + 1, 4):
                    a, b = vec[labs4[i]], vec[labs4[j]]
                    pairs.append((a[0] * b[0] + a[1] * b[1], labs4[i], labs4[j]))
            pairs.sort()
            _cos, a, b = pairs[0]
            uf.union(a, b)
            rest = [l for l in labs4 if l not in (a, b)]
            uf.union(rest[0], rest[1])
        elif len(vec) == 3:
            # Т-образное ответвление без точки: электрически соединяет все ветви
            ls = list(vec)
            uf.union(ls[0], ls[1]); uf.union(ls[0], ls[2])
        elif len(vec) == 2:
            ls = list(vec); uf.union(ls[0], ls[1])

    return WireNetwork(wire=wire2, parts=parts, n_parts=nparts, uf=uf,
                       crossing_centers=crossing_centers,
                       crossing_radii=crossing_radii,
                       dot_centers=[(d["cx"], d["cy"]) for d in dots],
                       part_stats=pstats)


def _labels_near_circle(parts: np.ndarray, cx: float, cy: float, rad: int) -> list[int]:
    """Метки компонент, касающихся кольца сразу снаружи вырезанного круга."""
    H, W = parts.shape
    x0 = max(0, int(cx - rad - 3)); x1 = min(W - 1, int(cx + rad + 3))
    y0 = max(0, int(cy - rad - 3)); y1 = min(H - 1, int(cy + rad + 3))
    sub = parts[y0:y1 + 1, x0:x1 + 1]
    yy, xx = np.indices(sub.shape)
    dist = np.sqrt((xx + x0 - cx) ** 2 + (yy + y0 - cy) ** 2)
    ring = (dist >= rad - 0.5) & (dist <= rad + 3)
    return sorted(set(int(v) for v in np.unique(sub[ring & (sub > 0)])))


# ---------------------------------------------------------------------------
# 7. Логические выражения: AST, вывод, минимизация ДНФ
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Var:
    name: str


@dataclass(frozen=True)
class Not:
    x: object


@dataclass(frozen=True)
class And:
    args: tuple


@dataclass(frozen=True)
class Or:
    args: tuple


def expr_not(x):
    return Not(x)


def expr_and(*args):
    if len(args) == 1:
        return args[0]
    return And(tuple(args))


def expr_or(*args):
    if len(args) == 1:
        return args[0]
    return Or(tuple(args))


def eval_expr(e, env: dict[str, int]) -> int:
    if isinstance(e, Var):
        return int(env[e.name])
    if isinstance(e, Not):
        return 1 - eval_expr(e.x, env)
    if isinstance(e, And):
        v = 1
        for a in e.args:
            v &= eval_expr(a, env)
        return v
    if isinstance(e, Or):
        v = 0
        for a in e.args:
            v |= eval_expr(a, env)
        return v
    raise TypeError(f"Неизвестный узел выражения: {e!r}")


_PREC = {"OR": 1, "AND": 2, "NOT": 3, "ATOM": 4}


def _expr_prec(e) -> int:
    if isinstance(e, Var):
        return 4
    if isinstance(e, Not):
        return 3
    if isinstance(e, And):
        return 2
    if isinstance(e, Or):
        return 1
    return 4


def fmt_expr(e, parent_prec: int = 0) -> str:
    """Строка выражения в обозначениях ¬, ∧, ∨ с минимальными скобками."""
    if isinstance(e, Var):
        return e.name
    if isinstance(e, Not):
        inner = e.x
        s = fmt_expr(inner, 3)
        if _expr_prec(inner) < 3:
            s = "(" + s + ")"
        return "¬" + s
    if isinstance(e, And):
        parts = []
        for a in e.args:
            s = fmt_expr(a, 2)
            if _expr_prec(a) < 2:
                s = "(" + s + ")"
            parts.append(s)
        return " ∧ ".join(parts)
    if isinstance(e, Or):
        parts = []
        for a in e.args:
            s = fmt_expr(a, 1)
            if _expr_prec(a) < 1:
                s = "(" + s + ")"
            parts.append(s)
        return " ∨ ".join(parts)
    raise TypeError(e)


def minimal_sop(truth: dict[tuple, int], nvars: int, var_names: list[str]) -> dict:
    """Минимальная ДНФ перебором простых импликант (для n <= 4).

    Возвращает {"cubes": [[(i, val), ...], ...], "expr": "..."}.
    Куб задаётся набором литералов (i, val); отсутствие переменной = «—».
    """
    ones = {bits for bits, v in truth.items() if v == 1}
    if not ones:
        return {"cubes": [], "expr": "0"}
    if len(ones) == 2 ** nvars:
        return {"cubes": [()], "expr": "1"}

    # все допустимые импликанты: координата -1 (—), 0 или 1
    implicants = []
    for code in range(3 ** nvars):
        t = code
        pattern = []
        for _ in range(nvars):
            d = t % 3
            t //= 3
            pattern.append(d - 1)   # -1,0,1
        covered = set()
        ok = True
        for bits in truth:
            match = True
            for i in range(nvars):
                if pattern[i] == -1:
                    continue
                if bits[i] != pattern[i]:
                    match = False
                    break
            if match:
                if bits not in ones:
                    ok = False
                    break
                covered.add(bits)
        if ok and covered:
            implicants.append((tuple(pattern), covered))

    # простые импликанты: нельзя убрать ни одного литерала
    primes = []
    for pat, cov in implicants:
        prime = True
        for i, p in enumerate(pat):
            if p == -1:
                continue
            less = list(pat); less[i] = -1; less = tuple(less)
            for pat2, cov2 in implicants:
                if pat2 == less and cov2 >= cov:
                    prime = False
                    break
            if not prime:
                break
        if prime:
            primes.append((pat, frozenset(cov)))

    # точный минимальный набор покрытия (small search)
    ones_fs = frozenset(ones)
    best = {"n": 10 ** 9, "lits": 10 ** 9, "sol": None}

    def lits(pat):
        return sum(1 for p in pat if p != -1)

    # упорядочим простые импликанты
    primes = sorted(set((p, c) for p, c in primes),
                    key=lambda pc: (lits(pc[0]), pc[0]))

    def rec(uncovered: frozenset, chosen: list):
        if not uncovered:
            nterms = len(chosen)
            nl = sum(lits(p) for p in chosen)
            if (nterms, nl) < (best["n"], best["lits"]):
                best.update(n=nterms, lits=nl, sol=list(chosen))
            return
        if len(chosen) >= best["n"]:
            return
        # выберем первый непокрытый минтерм
        m = next(iter(uncovered))
        options = [(p, c) for p, c in primes if m in c]
        options.sort(key=lambda pc: (lits(pc[0]), -len(pc[1])))
        for p, c in options:
            rec(uncovered - c, chosen + [p])

    rec(ones_fs, [])
    sol = best["sol"] or []
    cubes = [sorted([(i, p) for i, p in enumerate(pat) if p != -1]) for pat in sol]
    # сортируем термы для устойчивой записи
    cubes.sort(key=lambda c: (len(c), c))
    text = " ∨ ".join(
        " ∧ ".join(var_names[i] if val == 1 else "¬" + var_names[i]
                   for i, val in cube)
        for cube in cubes
    ) if cubes else "0"
    return {"cubes": cubes, "expr": text}


# ---------------------------------------------------------------------------
# 8. Сборка netlist и выражений
# ---------------------------------------------------------------------------


def _sort_sources(nets: dict[int, dict]) -> list[int]:
    def key(nid):
        bb = nets[nid]["bbox"]
        return (bb[0], bb[1], bb[2], bb[3])
    return sorted([n for n in nets if nets[n]["kind"] == "source"], key=key)


def _sort_sinks(nets: dict[int, dict]) -> list[int]:
    def key(nid):
        bb = nets[nid]["bbox"]
        return (bb[1], bb[0], bb[3], bb[2])
    return sorted([n for n in nets if nets[n]["kind"] == "sink"], key=key)


def analyse_scheme(image_path: str | Path, input_names: list[str],
                   output_names: list[str], threshold: int = INK_THRESHOLD) -> dict:
    """Полный цикл распознавания одной схемы."""
    rgb = load_rgb(image_path)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    mask = make_ink_mask(rgb, threshold)
    H, W = mask.shape

    bodies = detect_gate_candidates(mask)
    if not bodies:
        raise RuntimeError(f"Корпуса вентилей не найдены в {image_path}")

    # --- символы ---
    for b in bodies:
        glyph, gbox = extract_glyph(gray, b)
        cls = classify_glyph(glyph)
        b.glyph = cls["glyph"]
        b.glyph_scores = cls["scores"]
        b.glyph_margin = cls["margin"]
        b.glyph_bbox = gbox

    bubbles = detect_bubbles(mask, bodies)
    dots = detect_junction_dots(mask, bodies)

    # --- выводы (строки, по которым проводник примыкает к корпусу) ---
    ports = []
    anchors: list[tuple[float, float]] = []
    for b in bodies:
        ox0, oy0, ox1, oy1 = b.outer
        xin = ox0 - 4
        ins = []
        for a, bb in runs_1d(mask[oy0:oy1 + 1, xin]):
            yc = (a + bb) / 2 + oy0
            ins.append(float(yc))
            anchors.append((float(xin), float(yc)))
        xout = ox1 + 10
        outs = []
        for a, bb in runs_1d(mask[oy0:oy1 + 1, xout]):
            yc = (a + bb) / 2 + oy0
            outs.append((xout, float(yc)))
            anchors.append((float(xout), float(yc)))
        b.inputs_y = ins
        b.output_y = [p[1] for p in outs]
        ports.append({"inputs": ins, "outputs": [p[1] for p in outs]})

    network = build_wire_network(mask, bodies, bubbles, dots, anchors)

    # --- якоря -> номера электрических цепей ---
    net_counter = 0
    net_id: dict[int, int] = {}
    # соберём bbox для каждой цепи по меткам parts
    root_labels: dict[int, list[int]] = defaultdict(list)
    for lab in range(1, network.n_parts):
        root_labels[network.uf.find(lab)].append(lab)

    for i, (ax, ay) in enumerate(anchors):
        root = network.sample_net((ax, ay))
        if root not in net_id:
            net_counter += 1
            net_id[root] = net_counter

    # --- первичный список вентилей ---
    gate_records = []
    for gi, b in enumerate(bodies):
        ins = [net_id[network.sample_net((b.outer[0] - 4, y))] for y in b.inputs_y]
        outx = b.outer[2] + 10
        outs = [net_id[network.sample_net((outx, y))] for y in b.output_y]
        if len(outs) != 1:
            raise RuntimeError(f"У вентиля {gi} найдено {len(outs)} выходов")
        inv = bubbles[gi] is not None
        op = "AND" if b.glyph == "&" else "OR" if b.glyph == "1" else None
        gate_records.append({
            "temp": gi,
            "body": b,
            "glyph": b.glyph,
            "glyph_scores": b.glyph_scores,
            "glyph_margin": b.glyph_margin,
            "glyph_bbox": list(b.glyph_bbox),
            "bbox": list(b.outer),
            "inputs": ins,
            "output": outs[0],
            "inverted": inv,
            "op": op,
            "bubble": bubbles[gi],
            "inputs_y": b.inputs_y,
            "output_y": b.output_y[0],
            "port_data": ports[gi],
        })

    # --- какие цепи кто ведёт / потребляет ---
    drivers: dict[int, list[int]] = defaultdict(list)   # net -> temp ids
    consumers: dict[int, list[int]] = defaultdict(list)  # net -> temp ids
    for rec in gate_records:
        drivers[rec["output"]].append(rec["temp"])
        for n in rec["inputs"]:
            consumers[n].append(rec["temp"])

    all_nets = set(drivers) | set(consumers)
    sources = [n for n in all_nets if n in consumers and n not in drivers]
    sinks = [n for n in all_nets if n in drivers and n not in consumers]

    # --- bbox и статистика цепей ---
    comp_stats = network.part_stats
    net_stats = {}
    for root, ls in root_labels.items():
        # bbox по компонентам: используем pstats
        xs0 = [int(comp_stats[l][0]) for l in ls]
        ys0 = [int(comp_stats[l][1]) for l in ls]
        xs1 = [int(comp_stats[l][0] + comp_stats[l][2]) for l in ls]
        ys1 = [int(comp_stats[l][1] + comp_stats[l][3]) for l in ls]
        net_stats[root] = (min(xs0), min(ys0), max(xs1), max(ys1))

    # сопоставим net_id (по возрастанию появления у якорей) с root
    root_to_id = {root: nid for root, nid in net_id.items()}
    id_to_root = {v: k for k, v in root_to_id.items()}

    # source/sink списки в терминах root
    src_roots = {id_to_root[n] for n in sources}
    sink_roots = {id_to_root[n] for n in sinks}

    input_order = sorted(src_roots, key=lambda r: (net_stats[r][0], net_stats[r][1]))
    output_order = sorted(sink_roots, key=lambda r: (net_stats[r][1], net_stats[r][0]))

    if len(input_order) != len(input_names):
        raise RuntimeError(
            f"Найдено {len(input_order)} входных цепей, а имён входов {len(input_names)}")
    if len(output_order) != len(output_names):
        raise RuntimeError(
            f"Найдено {len(output_order)} выходных цепей, а имён выходов {len(output_names)}")

    root_name = {}
    for r, nm in zip(input_order, input_names):
        root_name[r] = nm
    for r, nm in zip(output_order, output_names):
        root_name[r] = nm

    # --- топологическая глубина вентилей и перенумерация G1..Gk ---
    temp_by_id = {rec["temp"]: rec for rec in gate_records}
    depth_cache: dict[int, int] = {}

    def gate_depth(t: int) -> int:
        if t in depth_cache:
            return depth_cache[t]
        rec = temp_by_id[t]
        ds = []
        for n in rec["inputs"]:
            if n in drivers:
                ds.append(gate_depth(drivers[n][0]))
        depth_cache[t] = (max(ds) + 1) if ds else 0
        return depth_cache[t]

    for t in temp_by_id:
        gate_depth(t)

    def center(rec):
        b = rec["body"]
        cx, cy = b.center
        return (cy, cx)

    ordered = sorted(gate_records, key=lambda r: (depth_cache[r["temp"]],) + center(r))
    for i, rec in enumerate(ordered, start=1):
        rec["id"] = f"G{i}"

    # имена выходных цепей: выходное имя, если цепь — сток; иначе n<i>
    for i, rec in enumerate(ordered, start=1):
        outroot = id_to_root[rec["output"]]
        if outroot in root_name:
            rec["output_name"] = root_name[outroot]
        else:
            rec["output_name"] = f"n{i}"

    # переназначаем имена промежуточных цепей и запоминаем соответствие
    for i, rec in enumerate(ordered, start=1):
        outroot = id_to_root[rec["output"]]
        if outroot not in root_name:
            root_name[outroot] = f"n{i}"

    # --- выражения вентилей ---
    for i, rec in enumerate(ordered, start=1):
        arg_exprs = []
        for n in rec["inputs"]:
            r = id_to_root[n]
            arg_exprs.append(Var(root_name[r]))
        if rec["op"] == "AND":
            e = expr_and(*arg_exprs) if len(arg_exprs) > 1 else arg_exprs[0]
        elif rec["op"] == "OR":
            e = expr_or(*arg_exprs) if len(arg_exprs) > 1 else arg_exprs[0]
        else:
            raise RuntimeError("Не удалось классифицировать символ вентиля")
        if rec["inverted"]:
            e = expr_not(e)
        rec["expr_rhs"] = e
        rec["expr_text"] = fmt_expr(e)
        rec["equation"] = f"{rec['output_name']} = {rec['expr_text']}"
        rec["output_net"] = rec["output"]

    # --- полностью подставленные выражения выходов ---
    driver_by_root = {id_to_root[rec["output"]]: rec for rec in ordered}

    def expand_root(root, seen=None):
        if seen is None:
            seen = set()
        if root in seen:
            raise RuntimeError("Обнаружен цикл в схеме")
        rec = driver_by_root.get(root)
        if rec is None:
            return Var(root_name[root])
        seen = seen | {root}
        args = []
        for n in rec["inputs"]:
            r = id_to_root[n]
            args.append(expand_root(r, seen))
        if rec["op"] == "AND":
            e = expr_and(*args) if len(args) > 1 else args[0]
        elif rec["op"] == "OR":
            e = expr_or(*args) if len(args) > 1 else args[0]
        if rec["inverted"]:
            e = expr_not(e)
        return e

    output_exprs = {}
    for r, nm in zip(output_order, output_names):
        output_exprs[nm] = expand_root(r)

    # --- таблица истинности (все 2^k наборов) ---
    ordered_inputs = input_names
    k = len(ordered_inputs)
    rows = []
    for masknum in range(1 << k):
        env = {}
        for j, nm in enumerate(ordered_inputs):
            env[nm] = (masknum >> (k - 1 - j)) & 1
        # вентили в топологическом порядке
        for rec in ordered:
            vals = []
            for n in rec["inputs"]:
                r = id_to_root[n]
                driver = driver_by_root.get(r)
                if driver is None:
                    vals.append(env[root_name[r]])
                else:
                    vals.append(env[driver["output_name"]])
            if rec["op"] == "AND":
                v = 1
                for x in vals:
                    v &= x
            else:
                v = 0
                for x in vals:
                    v |= x
            if rec["inverted"]:
                v = 1 - v
            env[rec["output_name"]] = v
        rows.append(env)

    # --- проверка минимальной ДНФ через таблицу истинности ---
    truth = {}
    for row in rows:
        bits = tuple(row[nm] for nm in ordered_inputs)
        val = row[output_names[0]] if len(output_names) == 1 else None
        truth[bits] = val

    sop_info = {}
    for nm in output_names:
        tv = {tuple(row[x] for x in ordered_inputs): row[nm] for row in rows}
        sop = minimal_sop(tv, k, ordered_inputs)
        # проверка ДНФ на всех наборах
        ok = True
        for bits, v in tv.items():
            vv = 0
            for cube in sop["cubes"]:
                good = True
                for i, val in cube:
                    if bits[i] != val:
                        good = False
                        break
                if good:
                    vv = 1
                    break
            if vv != v:
                ok = False
                break
        sop_info[nm] = {"expr": sop["expr"], "cubes": sop["cubes"],
                        "verified": bool(ok)}
        if not ok:
            raise RuntimeError(f"Минимальная ДНФ для {nm} не прошла проверку таблицей")

    # --- именованные «человеческие» формулы (по результатам) ---
    # (без подстановки ответа: просто описание найденной функции словами)
    named = {}
    if k == 2:
        cols = [tuple(row[x] for x in ordered_inputs) for row in rows]
        for nm in output_names:
            vals = [row[nm] for row in rows]
            if vals == [0, 1, 1, 0]:
                named[nm] = f"{ordered_inputs[0]} ⊕ {ordered_inputs[1]} (XOR)"
            elif vals == [1, 0, 0, 1]:
                named[nm] = f"{ordered_inputs[0]} ↔ {ordered_inputs[1]} (XNOR)"
            elif vals == [0, 0, 0, 1]:
                named[nm] = f"{ordered_inputs[0]} ∧ {ordered_inputs[1]} (AND)"
            elif vals == [0, 1, 1, 1]:
                named[nm] = f"{ordered_inputs[0]} ∨ {ordered_inputs[1]} (OR)"

    try:
        shown_path = str(Path(image_path).resolve().relative_to(Path(__file__).resolve().parent))
    except ValueError:
        shown_path = Path(image_path).name

    return {
        "image": shown_path,
        "size": [W, H],
        "threshold": threshold,
        "glyph_templates": "DejaVuSans / DejaVuSans-Bold / DejaVuSerif / STIXGeneral / cmmi10",
        "bodies_found": len(bodies),
        "dots": [{"cx": d["cx"], "cy": d["cy"], "radius": d["radius"]} for d in dots],
        "bubbles": bubbles,
        "gates": ordered,
        "net_stats": net_stats,
        "id_to_root": id_to_root,
        "root_to_name": root_name,
        "input_order": input_names,
        "output_order": output_names,
        "output_exprs": output_exprs,
        "sop": sop_info,
        "named": named,
        "rows": rows,
        "ordered_inputs": ordered_inputs,
        "network": network,
    }


def _clean_for_json(obj):
    if isinstance(obj, dict):
        return {str(k): _clean_for_json(v) for k, v in obj.items()
                if k not in ("body", "network")}
    if isinstance(obj, (list, tuple)):
        return [_clean_for_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


# ---------------------------------------------------------------------------
# 9. Визуализация и сохранение результатов
# ---------------------------------------------------------------------------


def draw_annotated(rgb: np.ndarray, res: dict, out_path: str | Path) -> None:
    """Нарисовать разметку: корпуса, символы, кружки, точки, цвета цепей."""
    im = Image.fromarray(rgb.copy()).convert("RGB")
    overlay = Image.new("RGBA", im.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(overlay)
    try:
        font = ImageFont.truetype(_find_font_paths()[0], 14)
        font_small = ImageFont.truetype(_find_font_paths()[0], 12)
    except Exception:
        font = ImageFont.load_default(); font_small = font

    network = res["network"]
    palette = [(230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48),
               (145, 30, 180), (70, 240, 240), (240, 50, 230), (210, 245, 60),
               (0, 128, 128), (170, 110, 40), (128, 0, 0), (128, 128, 0)]
    # раскрасить пиксели проводов цветом сети
    ys, xs = np.where(network.parts > 0)
    roots = np.array([network.uf.find(int(v)) for v in range(network.n_parts)])
    uniq = {}
    for r in np.unique(roots[network.parts[ys, xs]]):
        uniq.setdefault(int(r), len(uniq) % len(palette))
    for y, x in zip(ys.tolist(), xs.tolist()):
        r = int(roots[network.parts[y, x]])
        c = palette[uniq[r]]
        overlay.putpixel((x, y), (*c, 180))

    for rec in res["gates"]:
        x0, y0, x1, y1 = rec["bbox"]
        col = (0, 160, 0, 230) if rec["op"] == "AND" else (30, 80, 220, 230)
        dr.rectangle([x0 - 2, y0 - 2, x1 + 2, y1 + 2], outline=col, width=2)
        s = rec["id"] + " " + ("NAND" if rec["op"] == "AND" and rec["inverted"] else
                              "NOR" if rec["op"] == "OR" and rec["inverted"] else
                              "AND" if rec["op"] == "AND" else "OR")
        if rec["inverted"]:
            bub = rec["bubble"]
            dr.ellipse([bub["cx"] - bub["radius"], bub["cy"] - bub["radius"],
                        bub["cx"] + bub["radius"], bub["cy"] + bub["radius"]],
                       outline=(255, 140, 0, 255), width=1)
        dr.rectangle([x0, y0 - 15, x0 + 8 * len(s) + 2, y0 - 1], fill=(255, 255, 255, 220))
        dr.text((x0 + 1, y0 - 15), s, fill=col, font=font_small)
        # выводы
        for i, yy in enumerate(rec["inputs_y"]):
            dr.ellipse([x0 - 4 - 3, yy - 3, x0 - 4 + 3, yy + 3], fill=(0, 150, 0, 255))
        dr.text((x1 + 12, rec["output_y"] - 8), rec["output_name"],
                fill=(0, 0, 0, 255), font=font_small)

    for d in res["dots"]:
        cx, cy, rad = d["cx"], d["cy"], d["radius"]
        dr.ellipse([cx - rad, cy - rad, cx + rad, cy + rad],
                   outline=(255, 0, 255, 255), width=2)

    out = Image.alpha_composite(im.convert("RGBA"), overlay).convert("RGB")
    out.save(out_path)


def save_results(res: dict, outdir: str | Path, scheme_id: str) -> None:
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    # чистый json без numpy-объектов и без внутренних объектов
    gates_json = []
    for rec in res["gates"]:
        gates_json.append({
            "id": rec["id"], "glyph": rec["glyph"], "op": rec["op"],
            "inverted": rec["inverted"], "inputs": rec["inputs"],
            "output": rec["output"], "output_name": rec["output_name"],
            "bbox": rec["bbox"], "glyph_bbox": rec["glyph_bbox"],
            "glyph_scores": rec["glyph_scores"], "glyph_margin": rec["glyph_margin"],
            "bubble": rec["bubble"],
            "input_nets_named": [res["root_to_name"][res["id_to_root"][n]] for n in rec["inputs"]],
            "equation": f"{rec['output_name']} = {rec['expr_text']}",
        })
    out = {
        "image": res["image"], "size": res["size"], "threshold": res["threshold"],
        "bodies_found": res["bodies_found"], "dots": res["dots"],
        "bubbles": res["bubbles"], "gates": gates_json,
        "inputs": res["ordered_inputs"], "outputs": res["output_order"],
        "expressions": {nm: fmt_expr(res["output_exprs"][nm]) for nm in res["output_order"]},
        "sop": res["sop"], "named": res["named"],
    }
    with open(outdir / f"{scheme_id}_netlist.json", "w", encoding="utf-8") as f:
        json.dump(_clean_for_json(out), f, ensure_ascii=False, indent=2)

    # таблица истинности
    cols = list(res["ordered_inputs"]) + [rec["output_name"] for rec in res["gates"]]
    # убрать дубли имён (если выходное имя совпадает с уже добавленным)
    seen = []
    for c in cols:
        if c not in seen:
            seen.append(c)
    with open(outdir / f"{scheme_id}_truth_table.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(seen)
        for row in res["rows"]:
            w.writerow([row.get(c, "") for c in seen])

    # текстовый итог
    lines = [f"Схема: {scheme_id} ({res['image']})",
             f"размер: {res['size'][0]}x{res['size'][1]}, найдено вентилей: {res['bodies_found']}",
             ""]
    for rec in res["gates"]:
        lines.append(f"{rec['id']}: {rec['output_name']} = {rec['expr_text']}   "
                     f"[{rec['op']}{', инверсия' if rec['inverted'] else ''}]")
    lines.append("")
    lines.append("Выходы:")
    for nm in res["output_order"]:
        lines.append(f"  {nm} = {fmt_expr(res['output_exprs'][nm])}")
    lines.append("")
    lines.append("Минимальная ДНФ:")
    for nm in res["output_order"]:
        lines.append(f"  {nm} = {res['sop'][nm]['expr']}   (проверено: {res['sop'][nm]['verified']})")
    if res["named"]:
        lines.append("")
        lines.append("Узнаваемая функция:")
        for nm, s in res["named"].items():
            lines.append(f"  {nm} = {s}")
    lines.append("")
    lines.append(f"Точек соединения: {len(res['dots'])}; кружков инверсии: "
                 f"{sum(1 for b in res['bubbles'] if b)}")
    with open(outdir / f"{scheme_id}_result.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def run_all(images_dir: str | Path, outdir: str | Path) -> None:
    images_dir = Path(images_dir); outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    configs = [
        ("scheme1", images_dir / "schem1.png", ["a", "b"], ["S", "P"]),
        ("scheme2", images_dir / "schem2.png", ["X1", "X2", "X3"], ["Y"]),
    ]
    summary = {}
    for sid, path, ins, outs in configs:
        print(f"[{sid}] анализирую {path} ...")
        res = analyse_scheme(path, ins, outs)
        save_results(res, outdir, sid)
        rgb = load_rgb(path)
        draw_annotated(rgb, res, outdir / f"{sid}_annotated.png")
        print(f"[{sid}] вентилей: {len(res['gates'])}; выходы: "
              + "; ".join(f"{nm} = {fmt_expr(res['output_exprs'][nm])}"
                          for nm in res["output_order"]))
        summary[sid] = {
            "gates": [{"id": g["id"], "type": (g["op"] + ("+NOT" if g["inverted"] else "")),
                       "inputs": g["inputs"], "output": g["output"],
                       "output_name": g["output_name"], "glyph": g["glyph"],
                       "glyph_scores": g["glyph_scores"], "glyph_margin": g["glyph_margin"],
                       "bbox": g["bbox"], "equation": g["equation"]} for g in res["gates"]],
            "dots": res["dots"], "bubbles": res["bubbles"],
            "crossings": [{"cx": round(c[0], 1), "cy": round(c[1], 1), "radius": r}
                          for c, r in zip(res["network"].crossing_centers,
                                          res["network"].crossing_radii)],
            "expressions": {nm: fmt_expr(res["output_exprs"][nm])
                            for nm in res["output_order"]},
            "sop": res["sop"], "named": res["named"],
            "truth_table_columns": list(res["ordered_inputs"]) + [g["output_name"] for g in res["gates"]],
            "verified_rows": len(res["rows"]),
        }
    with open(outdir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(_clean_for_json(summary), f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description="Распознавание логических схем по изображениям")
    ap.add_argument("--images", default=str(here / "tests" / "images"),
                    help="каталог с schem1.png и schem2.png")
    ap.add_argument("--outdir", default=str(here / "tests" / "results"))
    args = ap.parse_args()
    run_all(args.images, args.outdir)
