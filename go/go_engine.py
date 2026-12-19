"""Petropolitan Science (Re)Search — «Вычислительные технологии», задания по Го.

Небольшой самодостаточный движок: SGF -> позиция -> группы/дамэ -> ход/взятие -> SGF.
Только стандартная библиотека. Ориентация SGF: 'aa' — левый верхний пункт.

CLI:
  python go_engine.py dame FILE.sgf
  python go_engine.py capture FILE.sgf [--color B] [--all]
  python go_engine.py legal FILE.sgf --move ce [--color B]
  python go_engine.py apply FILE.sgf --move ce [--color B]
  python go_engine.py roundtrip FILE.sgf

Входной SGF может содержать начальные AB/AW, ходы B/W, SQ (целевая группа) и
LB[aa:Q] (проверяемый ход). Если SQ нет, целевой считается крупнейшая группа
цвета, который задан --target-color (по умолчанию белый для задач 7–12;
для задач 1–6 там единственная группа чёрных).
"""
from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

EMPTY, BLACK, WHITE = 0, 1, 2
COL = {"B": BLACK, "W": WHITE}
COLNAME = {BLACK: "B", WHITE: "W"}
OPP = {BLACK: WHITE, WHITE: BLACK}
Point = tuple[int, int]


def sgf_to_point(s: str, size: int) -> Optional[Point]:
    """SGF 'aa' -> (x,y), где (0,0) — левый верхний пункт. pass/пусто -> None."""
    if s is None:
        return None
    s = s.strip()
    if not s or s.lower() in {"tt", "pass"}:
        return None
    if len(s) < 2:
        raise ValueError(f"Некорректная координата SGF: {s!r}")
    x, y = ord(s[0]) - 97, ord(s[1]) - 97
    if not (0 <= x < size and 0 <= y < size):
        raise ValueError(f"Точка {s!r} вне доски {size}x{size}")
    return x, y


def point_to_sgf(pt: Point) -> str:
    x, y = pt
    return chr(97 + x) + chr(97 + y)


def _parse_properties(text: str) -> list[tuple[str, list[str]]]:
    """Простой SGF-парсер свойств (без вариаций): возвращает (IDENT, [value,...])."""
    out: list[tuple[str, list[str]]] = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c in "(); \t\r\n":
            i += 1
            continue
        if c.isalpha():
            j = i
            while j < n and text[j].isalpha():
                j += 1
            ident = text[i:j].upper()
            i = j
            vals: list[str] = []
            while True:
                while i < n and text[i].isspace():
                    i += 1
                if i < n and text[i] == "[":
                    i += 1
                    buf: list[str] = []
                    while i < n and text[i] != "]":
                        if text[i] == "\\" and i + 1 < n:
                            buf.append(text[i + 1])
                            i += 2
                        else:
                            buf.append(text[i])
                            i += 1
                    if i >= n:
                        raise ValueError("Незакрытая скобка свойства SGF")
                    i += 1
                    vals.append("".join(buf))
                else:
                    break
            out.append((ident, vals))
        else:
            # чужие символы (комментарии и т.п.) пропускаем
            i += 1
    return out


@dataclass
class SGFInfo:
    size: int = 19
    setup: dict[Point, int] = field(default_factory=dict)
    moves: list[tuple[int, Optional[Point]]] = field(default_factory=list)
    sq: set[Point] = field(default_factory=set)
    labels: dict[Point, str] = field(default_factory=dict)
    pl: Optional[int] = None
    raw: str = ""


def parse_sgf(text: str) -> SGFInfo:
    props = _parse_properties(text)
    # Размер доски ищем первым: в нормальном SGF он стоит в корневом узле.
    size = 19
    for ident, vals in props:
        if ident == "SZ" and vals:
            try:
                size = int(str(vals[0]).split(":")[0])
            except ValueError:
                pass
            break
    info = SGFInfo(size=size, raw=text)
    for ident, vals in props:
        if ident == "AB":
            for v in vals:
                pt = sgf_to_point(v, size)
                if pt is not None:
                    info.setup[pt] = BLACK
        elif ident == "AW":
            for v in vals:
                pt = sgf_to_point(v, size)
                if pt is not None:
                    info.setup[pt] = WHITE
        elif ident == "SQ":
            for v in vals:
                pt = sgf_to_point(v, size)
                if pt is not None:
                    info.sq.add(pt)
        elif ident == "LB":
            for v in vals:
                if ":" in v:
                    c, lab = v.split(":", 1)
                    pt = sgf_to_point(c, size)
                    if pt is not None:
                        info.labels[pt] = lab
        elif ident in ("B", "W"):
            # В SQ и прочих нет одиночных B/W без значений; здесь это ход.
            color = COL[ident]
            for v in vals:
                info.moves.append((color, sgf_to_point(v, size)))
        elif ident == "PL" and vals:
            v = str(vals[0]).strip().upper()
            if v.startswith("B"):
                info.pl = BLACK
            elif v.startswith("W"):
                info.pl = WHITE
    return info


def empty_board(size: int) -> list[list[int]]:
    return [[EMPTY] * size for _ in range(size)]


def neighbors(pt: Point, size: int) -> Iterable[Point]:
    x, y = pt
    if x > 0:
        yield x - 1, y
    if x + 1 < size:
        yield x + 1, y
    if y > 0:
        yield x, y - 1
    if y + 1 < size:
        yield x, y + 1


def board_from_info(info: SGFInfo) -> list[list[int]]:
    b = empty_board(info.size)
    for (x, y), c in info.setup.items():
        b[y][x] = c
    return b


def board_key(board: list[list[int]]) -> bytes:
    return bytes(v for row in board for v in row)


def group(board: list[list[int]], pt: Point) -> tuple[set[Point], set[Point]]:
    """Вернуть (камни группы, дамэ группы). Пустая точка -> пустые множества."""
    size = len(board)
    x, y = pt
    c = board[y][x]
    if c == EMPTY:
        return set(), set()
    seen = {pt}
    stack = [pt]
    libs: set[Point] = set()
    while stack:
        p = stack.pop()
        for q in neighbors(p, size):
            qx, qy = q
            v = board[qy][qx]
            if v == EMPTY:
                libs.add(q)
            elif v == c and q not in seen:
                seen.add(q)
                stack.append(q)
    return seen, libs


def all_groups(board: list[list[int]], color: Optional[int] = None) -> list[set[Point]]:
    size = len(board)
    seen: set[Point] = set()
    out = []
    for y in range(size):
        for x in range(size):
            c = board[y][x]
            if c == EMPTY or (color is not None and c != color) or (x, y) in seen:
                continue
            g, _ = group(board, (x, y))
            seen |= g
            out.append(g)
    return out


def apply_move(
    board: list[list[int]],
    color: int,
    pt: Optional[Point],
    forbidden_keys: Optional[set[bytes]] = None,
) -> tuple[bool, list[list[int]], list[Point], str]:
    """Применить ход. Возвращает (legal, новая доска, снятые камни, причина).

    forbidden_keys — множество закодированных ранее встречавшихся позиций
    (позиционное суперко). Для простой задачи без истории передайте None.
    pass всегда допустим (и не проверяется на повтор позиции).
    """
    size = len(board)
    if pt is None:  # pass
        return True, [row[:] for row in board], [], "pass"
    x, y = pt
    if not (0 <= x < size and 0 <= y < size):
        return False, board, [], "out_of_board"
    if board[y][x] != EMPTY:
        return False, board, [], "occupied"
    b = [row[:] for row in board]
    b[y][x] = color
    opp = OPP[color]
    # Все смежные группы противника, у которых после постановки камня 0 дамэ.
    to_remove: set[Point] = set()
    checked: set[Point] = set()
    for q in neighbors(pt, size):
        qx, qy = q
        if b[qy][qx] != opp or q in checked:
            continue
        g, libs = group(b, q)
        checked |= g
        if not libs:
            to_remove |= g
    for x0, y0 in to_remove:
        b[y0][x0] = EMPTY
    # Самоубийство: своя группа после взятий должна иметь хотя бы одно дамэ.
    own, libs = group(b, pt)
    if not libs:
        return False, board, [], "suicide"
    captured = sorted(to_remove, key=point_to_sgf)
    if forbidden_keys is not None and board_key(b) in forbidden_keys:
        return False, board, [], "ko/repetition"
    return True, b, captured, "ok"


def load_position(info: SGFInfo) -> tuple[list[list[int]], Optional[int], list[list[int]], set[bytes]]:
    """Начальная позиция + прогон ходов из SGF.

    Возвращает (доска после всех ходов, чья очередь по PL, доска после setup,
    множество встреченных позиций). Для файлов задач из комплекта ходов обычно нет.
    """
    board = board_from_info(info)
    base = [row[:] for row in board]
    seen = {board_key(board)}
    last_color: Optional[int] = None
    for i, (color, pt) in enumerate(info.moves):
        legal, nb, cap, why = apply_move(board, color, pt, seen if i > 0 else None)
        if not legal:
            # Для реконструкции партии оставляем диагностику, но не падаем.
            print(f"WARN: ход {i+1} {COLNAME[color]}{point_to_sgf(pt) if pt else 'pass'} нелегален: {why}", file=sys.stderr)
            break
        board = nb
        seen.add(board_key(board))
        last_color = color
    if info.pl is not None:
        to_move = info.pl
    elif last_color is not None:
        to_move = OPP[last_color]
    else:
        to_move = None
    return board, to_move, base, seen


def target_group(board: list[list[int]], info: SGFInfo, target_color: Optional[int] = None) -> set[Point]:
    """SQ, если есть; иначе крупнейшая группа цвета target_color (по умолчанию W)."""
    if info.sq:
        # SQ может состоять из нескольких групп; для дамэ берём те, что связаны.
        return set(info.sq)
    color = target_color or WHITE
    gs = all_groups(board, color)
    if not gs:
        return set()
    return max(gs, key=lambda g: (len(g), sorted(point_to_sgf(p) for p in g)))


def sgf_position(size: int, board: list[list[int]], to_move: Optional[int] = None) -> str:
    ab = [point_to_sgf((x, y)) for y in range(size) for x in range(size) if board[y][x] == BLACK]
    aw = [point_to_sgf((x, y)) for y in range(size) for x in range(size) if board[y][x] == WHITE]
    parts = ["FF[4]", "GM[1]", f"SZ[{size}]"]
    if ab:
        parts.append("AB" + "".join(f"[{p}]" for p in ab))
    if aw:
        parts.append("AW" + "".join(f"[{p}]" for p in aw))
    if to_move is not None:
        parts.append(f"PL[{COLNAME[to_move]}]")
    return "(;" + "".join(parts) + ")"


def describe_move(board: list[list[int]], color: int, pt: Optional[Point]) -> str:
    ok, nb, cap, why = apply_move(board, color, pt)
    c = "pass" if pt is None else point_to_sgf(pt)
    if not ok:
        return f"{c}: illegal ({why})"
    return f"{c}: legal; captured={len(cap)}" + (f" [{ ' '.join(point_to_sgf(p) for p in cap) }]" if cap else "")


def cmd_dame(args: argparse.Namespace) -> int:
    info = parse_sgf(Path(args.file).read_text(encoding="utf-8", errors="replace"))
    board, to_move, _, _ = load_position(info)
    # Для §1 №1–6 SQ нет; там единственная группа чёрных. По умолчанию: SQ или
    # крупнейшая группа цвета, указанного --target-color.
    tcolor = COL[args.target_color] if args.target_color else None
    if info.sq:
        # объединяем SQ-группы в одно множество; дамэ — объединение соседних пустых
        libs: set[Point] = set()
        for p in info.sq:
            g, ls = group(board, p)
            libs |= ls
    else:
        if args.target_color:
            tcolor = COL[args.target_color]
        else:
            # Если на доске только один цвет — он и есть цель (задачи 1–6).
            colors = {c for row in board for c in row if c}
            tcolor = next(iter(colors)) if len(colors) == 1 else WHITE
        g = target_group(board, info, tcolor)
        libs = set()
        for p in g:
            _, ls = group(board, p)
            libs |= ls
    print(len(libs))
    return 0


def _moves_for_capture(board, color, target, seen=None) -> list[tuple[Point, list[Point]]]:
    size = len(board)
    ans = []
    for y in range(size):
        for x in range(size):
            if board[y][x] != EMPTY:
                continue
            ok, nb, cap, _ = apply_move(board, color, (x, y), seen)
            if ok and cap and (target & set(cap)):
                ans.append(((x, y), cap))
    ans.sort(key=lambda z: point_to_sgf(z[0]))
    return ans


def cmd_capture(args: argparse.Namespace) -> int:
    info = parse_sgf(Path(args.file).read_text(encoding="utf-8", errors="replace"))
    board, to_move, _, seen = load_position(info)
    color = COL[args.color] if args.color else (to_move or BLACK)
    target = target_group(board, info, OPP[color])
    moves = _moves_for_capture(board, color, target, seen)
    if args.all:
        for pt, cap in moves:
            print(point_to_sgf(pt), " ".join(point_to_sgf(p) for p in cap))
    elif moves:
        print(point_to_sgf(moves[0][0]))
    else:
        print("no")
    return 0


def cmd_legal(args: argparse.Namespace) -> int:
    info = parse_sgf(Path(args.file).read_text(encoding="utf-8", errors="replace"))
    board, to_move, _, seen = load_position(info)
    color = COL[args.color] if args.color else (to_move or BLACK)
    if args.move:
        m = args.move
    else:
        # Q из LB (обычно LB[aa:Q]).
        qs = [p for p, lab in info.labels.items() if str(lab).upper() == "Q"]
        if not qs:
            print("no Q move in SGF", file=sys.stderr)
            return 2
        m = point_to_sgf(qs[0])
    pt = sgf_to_point(m, info.size)
    ok, nb, cap, why = apply_move(board, color, pt, seen)
    print("legal" if ok else f"illegal ({why})")
    if ok:
        print(" ".join(point_to_sgf(p) for p in cap))
        print(sgf_position(info.size, nb, OPP[color]))
    return 0


def cmd_apply(args: argparse.Namespace) -> int:
    info = parse_sgf(Path(args.file).read_text(encoding="utf-8", errors="replace"))
    board, to_move, _, seen = load_position(info)
    color = COL[args.color] if args.color else (to_move or BLACK)
    pt = sgf_to_point(args.move, info.size)
    ok, nb, cap, why = apply_move(board, color, pt, seen)
    print("legal" if ok else f"illegal ({why})")
    print(" ".join(point_to_sgf(p) for p in cap))
    if ok:
        print(sgf_position(info.size, nb, OPP[color]))
    return 0


def cmd_roundtrip(args: argparse.Namespace) -> int:
    info = parse_sgf(Path(args.file).read_text(encoding="utf-8", errors="replace"))
    board, to_move, _, _ = load_position(info)
    s = sgf_position(info.size, board, to_move)
    # Проверка: распарсить обратно и сравнить доску.
    info2 = parse_sgf(s)
    board2 = board_from_info(info2)
    if board2 != board:
        print("roundtrip FAIL")
        return 1
    print("roundtrip OK")
    print(s)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    pd = sub.add_parser("dame")
    pd.add_argument("file")
    pd.add_argument("--target-color", choices=["B", "W"])
    pd.set_defaults(func=cmd_dame)

    pc = sub.add_parser("capture")
    pc.add_argument("file")
    pc.add_argument("--color", choices=["B", "W"])
    pc.add_argument("--all", action="store_true")
    pc.set_defaults(func=cmd_capture)

    pl = sub.add_parser("legal")
    pl.add_argument("file")
    pl.add_argument("--move")
    pl.add_argument("--color", choices=["B", "W"])
    pl.set_defaults(func=cmd_legal)

    pa = sub.add_parser("apply")
    pa.add_argument("file")
    pa.add_argument("--move", required=True)
    pa.add_argument("--color", choices=["B", "W"])
    pa.set_defaults(func=cmd_apply)

    pr = sub.add_parser("roundtrip")
    pr.add_argument("file")
    pr.set_defaults(func=cmd_roundtrip)
    return p


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
