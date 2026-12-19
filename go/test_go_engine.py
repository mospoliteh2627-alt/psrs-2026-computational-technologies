"""Проверки движка по открытым задачам комплекта (без изменения данных)."""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import go_engine as ge  # noqa: E402
import analyze_games as ag  # noqa: E402

TASKS = ROOT / "testdata" / "sgf_testing_tasks"
GAMES = ROOT / "testdata" / "sgf_games"


def read(n):
    return ge.parse_sgf((TASKS / f"task{n:03d}.sgf").read_text())


def test_dame_1_6():
    expected = {1: 10, 2: 8, 3: 8, 4: 9, 5: 7, 6: 7}
    for n, want in expected.items():
        info = read(n); b = ge.board_from_info(info)
        g = max(ge.all_groups(b, ge.BLACK), key=len)
        libs = set()
        for p in g:
            libs |= ge.group(b, p)[1]
        assert len(libs) == want, (n, len(libs), want)


def test_first_answer_move_legal_for_13_24():
    checked = 0
    for n in range(13, 25):
        ans_path = TASKS / f"task{n:03d}_answer.sgf"
        if not ans_path.exists():
            continue
        ans = ans_path.read_text()
        m = re.search(r";(B|W)\[([a-z]+)\]", ans)
        if not m:
            continue  # в комплекте 15–17 без позиций/ответов
        info = read(n); b = ge.board_from_info(info)
        color = ge.COL[m.group(1)]; pt = ge.sgf_to_point(m.group(2), info.size)
        ok, nb, cap, why = ge.apply_move(b, color, pt, {ge.board_key(b)})
        assert ok, (n, why)
        checked += 1
    assert checked == 9, checked  # 13,14,18..24 (15-17 пустые)


def test_game_scores_match_reference():
    refs = {
        "game01.sgf": (16, 15, 0, 0, 0, 16.0, 19.5, "белые", 3.5),
        "game02.sgf": (18, 15, 0, 1, 0, 19.0, 19.5, "белые", 0.5),
        "game03.sgf": (19, 15, 2, 0, 0, 19.0, 19.5, "белые", 0.5),
    }
    for name, (tb, tw, tn, pb, pw, sb, sw, winner, margin) in refs.items():
        out = ag.analyze_file(str(GAMES / name))
        r = out["result"]
        got = (r["territory_black"], r["territory_white"], r["neutral"], r["prisoners_black"],
               r["prisoners_white"], r["score_black"], r["score_white"], r["winner"], r["margin"])
        assert got == (tb, tw, tn, pb, pw, sb, sw, winner, margin), (name, got)


def test_no_captures_in_games():
    for name in ("game01.sgf", "game02.sgf", "game03.sgf"):
        out = ag.analyze_file(str(GAMES / name))
        assert out["prisoners_in_play"] == {"black": 0, "white": 0}


def test_game02_dead_stone():
    out = ag.analyze_file(str(GAMES / "game02.sgf"))
    assert out["dead_points"] == ["gc"]
    assert out["result"]["prisoners_black"] == 1





def _board_from_rows(rows):
    m = {'#': ge.BLACK, 'O': ge.WHITE, '.': ge.EMPTY}
    return [[m[c] for c in row] for row in rows]


def test_capture_two_groups_by_one_move():
    b = _board_from_rows([
        ".O#..",
        "O##..",
        "#....",
        ".....",
        ".....",
    ])  # O: (1,0), (0,1); #: (2,0),(1,1),(2,1),(0,2)
    # Проверяем именно две отдельные белые группы до хода.
    assert len(ge.all_groups(b, ge.WHITE)) == 2
    ok, nb, cap, why = ge.apply_move(b, ge.BLACK, (0, 0), None)
    assert ok, why
    assert set(cap) == {(1, 0), (0, 1)}, cap


def test_suicide_is_illegal():
    b = _board_from_rows([
        ".....",
        "..#..",
        ".#.#.",
        "..#..",
        ".....",
    ])
    # центр окружён чёрными, у белого нет дамэ и он ничего не снимает
    assert b[2][2] == ge.EMPTY
    ok, nb, cap, why = ge.apply_move(b, ge.WHITE, (2, 2), None)
    assert not ok and why == "suicide" and cap == []


def test_ko_positional_repetition():
    # Простой ко: A=(2,2) белый; B=(2,1) пуст; три соседа A чёрные,
    # три соседа B белые. Чёрный ход B снимает A, но белый A запрещён ко.
    b = ge.empty_board(5)
    b[2][2] = ge.WHITE  # A
    for x, y in [(1, 2), (3, 2), (2, 3)]:
        b[y][x] = ge.BLACK
    for x, y in [(1, 1), (2, 0), (3, 1)]:
        b[y][x] = ge.WHITE
    seen = {ge.board_key(b)}
    ok, nb, cap, why = ge.apply_move(b, ge.BLACK, (2, 1), seen)
    assert ok, why
    assert set(cap) == {(2, 2)}, cap
    seen.add(ge.board_key(nb))
    # Белый немедленно возвращает исходную позицию — это ко, запрещено.
    ok2, nb2, cap2, why2 = ge.apply_move(nb, ge.WHITE, (2, 2), seen)
    assert not ok2 and why2 == "ko/repetition", (ok2, why2)


def test_roundtrip_all_tasks():
    count = 0
    for f in sorted(TASKS.glob("task[0-9][0-9][0-9].sgf")):
        info = ge.parse_sgf(f.read_text())
        b = ge.board_from_info(info)
        s = ge.sgf_position(info.size, b, info.pl)
        info2 = ge.parse_sgf(s)
        assert ge.board_from_info(info2) == b, f.name
        count += 1
    assert count == 36


if __name__ == "__main__":
    import traceback
    funcs = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for k, f in funcs:
        try:
            f(); print("PASS", k)
        except Exception:
            failed += 1; traceback.print_exc(); print("FAIL", k)
    print(f"{len(funcs)-failed}/{len(funcs)} PASS")
    sys.exit(1 if failed else 0)