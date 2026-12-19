# -*- coding: utf-8 -*-
"""Проверки распознавания двух схем.

Запуск из каталога solution/schemes:
    python -m pytest tests -q
"""

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

import schemes_recognition as sr  # noqa: E402

IMAGES = HERE / "images"
RESULTS = HERE / "results"


@pytest.fixture(scope="module")
def s1():
    return sr.analyse_scheme(IMAGES / "schem1.png", ["a", "b"], ["S", "P"])


@pytest.fixture(scope="module")
def s2():
    return sr.analyse_scheme(IMAGES / "schem2.png", ["X1", "X2", "X3"], ["Y"])


# ---------------------------------------------------------------------------
# Геометрия и классификация элементов
# ---------------------------------------------------------------------------


def test_gate_count(s1, s2):
    assert len(s1["gates"]) == 5
    assert len(s2["gates"]) == 5


def test_scheme1_all_nand(s1):
    assert [g["glyph"] for g in s1["gates"]] == ["&"] * 5
    assert all(g["op"] == "AND" and g["inverted"] for g in s1["gates"])
    assert all(g["bubble"] is not None for g in s1["gates"])


def test_scheme2_glyphs_and_inverter(s2):
    # 4 вентиля ИЛИ (символ «1») и один И (символ «&»)
    assert [g["glyph"] for g in s2["gates"]].count("1") == 4
    assert [g["glyph"] for g in s2["gates"]].count("&") == 1
    inverted = [g for g in s2["gates"] if g["inverted"]]
    assert len(inverted) == 1
    assert inverted[0]["op"] == "OR"
    assert inverted[0]["inputs"] == [inverted[0]["inputs"][0]]
    assert len(inverted[0]["inputs"]) == 1  # NOR с одним входом = инвертор


def test_glyph_confidence(s1, s2):
    for res in (s1, s2):
        for g in res["gates"]:
            assert g["glyph_margin"] > 0.05
            assert g["glyph_scores"][g["glyph"]] > 0.5


def test_dots_and_bubbles(s1, s2):
    assert len(s1["dots"]) == 3
    assert len(s2["dots"]) == 5
    assert sum(1 for b in s1["bubbles"] if b) == 5
    assert sum(1 for b in s2["bubbles"] if b) == 1


def test_crossings_without_dots(s1, s2):
    # На схеме 1 — одно пересечение без точки, на схеме 2 — четыре.
    assert len(s1["network"].crossing_centers) == 1
    assert len(s2["network"].crossing_centers) == 4


# ---------------------------------------------------------------------------
# Список соединений (netlist)
# ---------------------------------------------------------------------------


def test_scheme1_netlist(s1):
    eq = {g["output_name"]: g["equation"] for g in s1["gates"]}
    assert eq["n1"] == "n1 = ¬(a ∧ b)"
    assert eq["n2"] == "n2 = ¬(a ∧ n1)"
    assert eq["n3"] == "n3 = ¬(n1 ∧ b)"
    assert eq["P"] == "P = ¬n1"
    assert eq["S"] == "S = ¬(n2 ∧ n3)"
    assert s1["output_order"] == ["S", "P"]


def test_scheme2_netlist(s2):
    eq = {g["output_name"]: g["equation"] for g in s2["gates"]}
    assert eq["n1"] == "n1 = X2 ∨ X3"
    assert eq["n2"] == "n2 = X2 ∨ X1"
    assert eq["n3"] == "n3 = ¬n1"
    assert eq["n4"] == "n4 = X3 ∧ n2"
    assert eq["Y"] == "Y = n3 ∨ n4"


# ---------------------------------------------------------------------------
# Таблицы истинности: независимая проверка по определениям функций
# ---------------------------------------------------------------------------


def _table(res, out_name):
    cols = res["ordered_inputs"] + [out_name]
    return [tuple(int(row[c]) for c in cols) for row in res["rows"]]


def test_scheme1_is_half_adder(s1):
    # Независимое ожидание: S = a XOR b, P = a AND b.
    expected = []
    for a in (0, 1):
        for b in (0, 1):
            expected.append((a, b, a ^ b, a & b))
    got = [(row["a"], row["b"], row["S"], row["P"]) for row in s1["rows"]]
    assert got == expected


def test_scheme2_expected_truth_table(s2):
    # Y = NOT(X2 OR X3) OR (X3 AND (X1 OR X2))
    got = [(row["X1"], row["X2"], row["X3"], row["Y"]) for row in s2["rows"]]
    expected = []
    for x1 in (0, 1):
        for x2 in (0, 1):
            for x3 in (0, 1):
                y = int((not (x2 or x3)) or (x3 and (x1 or x2)))
                expected.append((x1, x2, x3, y))
    assert got == expected
    # явно перечисленные единичные наборы
    ones = [(t[0], t[1], t[2]) for t in expected if t[3]]
    assert ones == [(0, 0, 0), (0, 1, 1), (1, 0, 0), (1, 0, 1), (1, 1, 1)]


def test_expressions_match_truth_tables(s1, s2):
    for res in (s1, s2):
        for nm in res["output_order"]:
            e = res["output_exprs"][nm]
            for row in res["rows"]:
                env = {k: row[k] for k in res["ordered_inputs"]}
                assert sr.eval_expr(e, env) == row[nm]


def test_minimal_sop_matches_table(s1, s2):
    for res in (s1, s2):
        for nm in res["output_order"]:
            cubes = res["sop"][nm]["cubes"]
            for row in res["rows"]:
                bits = tuple(row[x] for x in res["ordered_inputs"])
                val = 0
                for cube in cubes:
                    if all(bits[i] == v for i, v in cube):
                        val = 1
                        break
                assert val == row[nm]
            assert res["sop"][nm]["verified"] is True


def test_named_functions(s1):
    assert s1["named"]["S"].startswith("a ⊕ b")
    assert s1["named"]["P"].startswith("a ∧ b")


def test_minimal_sop_is_really_minimal():
    # XOR двух переменных: два двухлитерных терма
    truth = {(0, 0): 0, (0, 1): 1, (1, 0): 1, (1, 1): 0}
    sop = sr.minimal_sop(truth, 2, ["a", "b"])
    assert len(sop["cubes"]) == 2
    assert all(len(c) == 2 for c in sop["cubes"])
    # Константная единица
    t = {(0, 0): 1, (0, 1): 1, (1, 0): 1, (1, 1): 1}
    assert sr.minimal_sop(t, 2, ["a", "b"])["expr"] == "1"
    # Константный ноль
    t = {(0, 0): 0, (0, 1): 0, (1, 0): 0, (1, 1): 0}
    assert sr.minimal_sop(t, 2, ["a", "b"])["expr"] == "0"


# ---------------------------------------------------------------------------
# Файлы результатов
# ---------------------------------------------------------------------------


def test_result_files_exist():
    expected = [
        "summary.json",
        "scheme1_netlist.json", "scheme1_truth_table.csv",
        "scheme1_annotated.png", "scheme1_result.txt",
        "scheme2_netlist.json", "scheme2_truth_table.csv",
        "scheme2_annotated.png", "scheme2_result.txt",
    ]
    for name in expected:
        p = RESULTS / name
        assert p.exists(), f"нет файла {p}"
        assert p.stat().st_size > 0


def test_results_are_anonymous():
    # В сохранённых результатах не должно быть абсолютных путей с именем
    # пользователя и других персональных данных.
    for p in RESULTS.glob("*"):
        if p.is_file() and p.suffix in {".json", ".csv", ".txt", ".md"}:
            text = p.read_text(encoding="utf-8")
            assert ("/" + "Users" + "/") not in text, f"абсолютный путь найден в {p}"
            assert ("guvan" + "ch") not in text.lower(), f"имя пользователя найдено в {p}"


def test_saved_summary_contains_expressions():
    j = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    assert j["scheme1"]["expressions"]["P"] == "¬¬(a ∧ b)"
    assert j["scheme1"]["sop"]["S"]["expr"] == "¬a ∧ b ∨ a ∧ ¬b"
    assert j["scheme2"]["sop"]["Y"]["verified"] is True
