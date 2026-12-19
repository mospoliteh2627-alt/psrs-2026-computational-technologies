# Распознавание логических схем по изображениям

Решение задания «Изображения схем»: программа восстанавливает по PNG-рисункам
корпуса вентилей, символы, кружки инверсии, точки соединения и провода, строит
netlist, логические выражения и таблицы истинности.

## Запуск

Из этого каталога:

```bash
python schemes_recognition.py --outdir tests/results
python -m pytest tests -q
```

Требования: Python 3.10+, пакеты из `requirements.txt` (`numpy`, `opencv-python`,
`scikit-image`, `Pillow`, `matplotlib`; для тестов — `pytest`). Шрифты нужны
только для шаблонов символов «&» и «1».

## Файлы

- `schemes_recognition.py` — весь алгоритм обработки и визуализации.
- `REPORT.md` — описание подхода, обозначения, вывод выражений, проверка,
  ограничения.
- `tests/images/` — исходные изображения (копии `schem1.png`, `schem2.png`).
- `tests/test_recognition.py` — 17 проверок.
- `tests/results/` — netlist (`*_netlist.json`), таблицы истинности
  (`*_truth_table.csv`), размеченные изображения (`*_annotated.png`), сводка
  `summary.json` и логи.

Результаты распознавания:

- Схема 1: `S = a ⊕ b = ā·b ∨ a·b̄`, `P = a ∧ b`.
- Схема 2: `Y = ¬(X2 ∨ X3) ∨ X3·(X1 ∨ X2) = X1X3 ∨ ¬X2¬X3 ∨ X2X3`.
