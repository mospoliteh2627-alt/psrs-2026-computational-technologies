"""Задание 3 PSRS: разбор записи партии го, взятия по ходам и подсчёт по § 3.

CLI:
  python analyze_games.py FILE.sgf [--move N] [--json]
  python analyze_games.py --batch DIR --json

По умолчанию партия воспроизводится по основной линии SGF, затем считаются
территории/нейтральные пункты/пленные/коми и выводится итог. Для мёртвых
камней, не снятых в ходе партии, есть эвристика: при наличии нейтральных
пунктов перебираются группы противника; группа считается мёртвой, только если
её снятие (как после согласования окончания партии) убирает все нейтральные
пункты и не уменьшает территорию снимающей стороны. Для трёх партий набора
это выделяет единственный мёртвый камень game02 — gc (см. пояснение в
games_reference.md). В общем случае эвристика не заменяет соглашение игроков.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import go_engine as ge

KOMI = {9: 4.5, 13: 5.5, 19: 6.5}


@dataclass
class GameRecord:
    path: str
    size: int
    board: list[list[int]]
    moves: list[tuple[int, Optional[tuple[int, int]]]]
    captured: list[list[tuple[int, int]]] = field(default_factory=list)
    prisoners: dict[int, int] = field(default_factory=lambda: {1: 0, 2: 0})
    illegal: Optional[dict] = None


def replay(info: ge.SGFInfo, path: str = "") -> GameRecord:
    b = ge.board_from_info(info)
    seen = {ge.board_key(b)}
    moves: list[tuple[int, Optional[tuple[int, int]]]] = []
    captured: list[list[tuple[int, int]]] = []
    prisoners = {1: 0, 2: 0}
    illegal = None
    for i, (col, pt) in enumerate(info.moves):
        ok, nb, cap, why = ge.apply_move(b, col, pt, seen)
        if not ok:
            illegal = {"move": i + 1, "color": col, "point": ge.point_to_sgf(pt) if pt else "pass", "reason": why}
            break
        moves.append((col, pt))
        captured.append(list(cap))
        if cap:
            # пленные: камни противника сняты этим ходом; они принадлежат цвету хода
            prisoners[col] += len(cap)
        b = nb
        seen.add(ge.board_key(b))
    return GameRecord(path, info.size, b, moves, captured, prisoners, illegal)


def territory_regions(board: list[list[int]]) -> dict[str, set[tuple[int, int]]]:
    """Пустые связные области: territory_b, territory_w, neutral."""
    n = len(board)
    seen = set()
    out = {"black": set(), "white": set(), "neutral": set()}
    for y in range(n):
        for x in range(n):
            if board[y][x] != 0 or (x, y) in seen:
                continue
            st = [(x, y)]
            seen.add((x, y))
            reg = []
            adj = set()
            while st:
                p = st.pop()
                reg.append(p)
                for q in ge.neighbors(p, n):
                    v = board[q[1]][q[0]]
                    if v == 0 and q not in seen:
                        seen.add(q)
                        st.append(q)
                    elif v:
                        adj.add(v)
            if adj == {1}:
                out["black"] |= set(reg)
            elif adj == {2}:
                out["white"] |= set(reg)
            else:
                out["neutral"] |= set(reg)
    return out


def _score_counts(terr: dict[str, set], prisoners: dict[int, int], komi: float):
    tb, tw, tn = len(terr["black"]), len(terr["white"]), len(terr["neutral"])
    sb = tb + prisoners[1]
    sw = tw + prisoners[2] + komi
    if sb > sw:
        winner, margin = "черные", sb - sw
    elif sw > sb:
        winner, margin = "белые", sw - sb
    else:
        winner, margin = "ничья", 0.0
    return {
        "territory_black": tb, "territory_white": tw, "neutral": tn,
        "prisoners_black": prisoners[1], "prisoners_white": prisoners[2],
        "komi": komi, "score_black": sb, "score_white": sw,
        "winner": winner, "margin": margin,
        "territory_black_points": sorted(ge.point_to_sgf(p) for p in terr["black"]),
        "territory_white_points": sorted(ge.point_to_sgf(p) for p in terr["white"]),
        "neutral_points": sorted(ge.point_to_sgf(p) for p in terr["neutral"]),
    }


def resolve_dead_by_neutral(rec: GameRecord):
    """Эвристика: если есть нейтральные области, ищем мёртвые группы белых,
    снятие которых убирает все нейтральные пункты. Возвращает (список камней, результаты-кандидаты)."""
    base = territory_regions(rec.board)
    if not base["neutral"]:
        return [], {"base": _score_counts(base, rec.prisoners, KOMI.get(rec.size, 0.0))}
    candidates = []
    for g in ge.all_groups(rec.board, 2):
        b = [row[:] for row in rec.board]
        for x, y in g:
            b[y][x] = 0
        t = territory_regions(b)
        if not t["neutral"] and len(t["black"]) >= len(base["black"]):
            candidates.append({"points": sorted(ge.point_to_sgf(p) for p in g),
                               "size": len(g),
                               "territory_after": {"black": len(t["black"]), "white": len(t["white"]), "neutral": len(t["neutral"])}})
    if len(candidates) == 1:
        # снова находим камни по координатам
        pts = set()
        for s in candidates[0]["points"]:
            pts.add(ge.sgf_to_point(s, rec.size))
        return sorted(pts), {"base": _score_counts(base, rec.prisoners, KOMI.get(rec.size, 0.0)), "candidates": candidates}
    return [], {"base": _score_counts(base, rec.prisoners, KOMI.get(rec.size, 0.0)), "candidates": candidates}


def analyze_file(path: str, move_no: Optional[int] = None, resolve_dead: bool = True) -> dict:
    info = ge.parse_sgf(Path(path).read_text(encoding="utf-8", errors="replace"))
    rec = replay(info, path)
    out = {"file": Path(path).name, "size": rec.size, "moves": len(rec.moves)}
    out["captures_by_move"] = [
        {"move": i + 1, "color": "B" if c == 1 else "W", "point": (ge.point_to_sgf(p) if p else "pass"),
         "captured": [ge.point_to_sgf(q) for q in cap]}
        for i, ((c, p), cap) in enumerate(zip(rec.moves, rec.captured))
    ]
    out["prisoners_in_play"] = {"black": rec.prisoners[1], "white": rec.prisoners[2]}
    if rec.illegal:
        out["illegal"] = rec.illegal
    if move_no is not None:
        if 1 <= move_no <= len(rec.captured):
            out["requested_move"] = move_no
            out["captured_at_move"] = [ge.point_to_sgf(q) for q in rec.captured[move_no - 1]]
        else:
            out["requested_move"] = move_no
            out["captured_at_move"] = None
    base = territory_regions(rec.board)
    out["base"] = _score_counts(base, rec.prisoners, KOMI.get(rec.size, 0.0))
    dead = []
    if resolve_dead:
        dead, extra = resolve_dead_by_neutral(rec)
        out["dead_resolution"] = extra
    # после снятия мёртвых: к пленным снимающей стороны добавляются эти камни
    if dead:
        b2 = [row[:] for row in rec.board]
        for x, y in dead:
            if b2[y][x] == 2:
                b2[y][x] = 0
                out.setdefault("dead_black", [])
                rec.prisoners[1] += 1
            elif b2[y][x] == 1:
                b2[y][x] = 0
                rec.prisoners[2] += 1
        terr = territory_regions(b2)
        out["after_dead_removal"] = _score_counts(terr, rec.prisoners, KOMI.get(rec.size, 0.0))
        out["dead_points"] = sorted(ge.point_to_sgf(p) for p in dead)
    else:
        out["after_dead_removal"] = out["base"]
    out["result"] = out["after_dead_removal"]
    return out


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", nargs="?")
    p.add_argument("--move", type=int, help="номер хода (1-based), для которого вывести снятые камни")
    p.add_argument("--no-dead", action="store_true", help="не разрешать мёртвые камни эвристикой")
    p.add_argument("--json", action="store_true")
    args = p.parse_args(argv)
    if not args.file:
        p.error("нужен FILE.sgf")
    out = analyze_file(args.file, args.move, resolve_dead=not args.no_dead)
    if args.json:
        print(json.dumps(out, ensure_ascii=False, indent=1))
    else:
        print(f"Файл: {out['file']}; размер: {out['size']}; ходов: {out['moves']}")
        print(f"Взятия по ходам: {out['prisoners_in_play']}")
        print(f"Территории до снятия мёртвых: чёрные {out['base']['territory_black']}, белые {out['base']['territory_white']}, нейтральные {out['base']['neutral']}")
        if out.get("dead_points"):
            print(f"Мёртвые камни (сняты после партии): {' '.join(out['dead_points'])}")
        r = out["result"]
        print(f"Территория: чёрные {r['territory_black']} {r['territory_black_points']}")
        print(f"           белые {r['territory_white']} {r['territory_white_points']}")
        print(f"Нейтральные: {r['neutral']} {r['neutral_points']}")
        print(f"Пленные (чёрных/белых): {r['prisoners_black']}/{r['prisoners_white']}; коми: {r['komi']}")
        print(f"Счёт: чёрные {r['score_black']} — белые {r['score_white']}; победитель: {r['winner']} с разницей {r['margin']}")
        if out.get("captured_at_move") is not None:
            print(f"Ход {out['requested_move']}: снято {out['captured_at_move']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
