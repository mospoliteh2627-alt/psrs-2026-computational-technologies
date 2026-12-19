# Petropolitan Science (Re)Search 2026/27 — «Вычислительные технологии»

Анонимная работа отборочного этапа. Выбраны три задания:

1. **Модуль правил: дамэ, взятие, легальность хода** — `go/go_engine.py`,
   описание в `go/REPORT.md`.
3. **Модуль разбора записи партии: реконструкция, взятия, подсчёт очков** —
   `go/analyze_games.py`, описание в `go/REPORT_3.md`.
**Изображения схем** — `schemes/schemes_recognition.py`, описание в
   `schemes/REPORT.md`.

Общий отчёт: `REPORT.pdf` (та же версия в `REPORT.docx` и `REPORT.md`).

## Быстрый запуск

```bash
cd go
python3 test_go_engine.py
python3 go_engine.py dame testdata/sgf_testing_tasks/task001.sgf --target-color B
python3 analyze_games.py testdata/sgf_games/game02.sgf

cd ../schemes
pip install -r requirements.txt
python3 schemes_recognition.py --outdir tests/results
python3 -m pytest tests -q
```

Go-часть использует только стандартную библиотеку Python 3.12; для части со схемами
нужны numpy, opencv-python, scikit-image, Pillow, matplotlib, pytest.

## Краткие результаты

- Задание 1: дамэ на № 1–6 совпали с эталоном (10, 8, 8, 9, 7, 7); первые ходы
  эталонных решений № 13–24 легальны; проверены взятие двух групп, запрет
  самоубийства и ко. `test_go_engine.py`: 9/9 PASS.
- Задание 3: три партии дали эталонный счёт белых: 19.5–16.0, 19.5–19.0 и
  19.5–19.0. В game02 автоматически найден мёртвый камень `gc`; в game03
  сохранены два нейтральных пункта сэки.
- Схемы: S = a ⊕ b, P = a·b; Y = ¬(X2∨X3) ∨ X3·(X1∨X2) =
  X1·X3 ∨ ¬X2·¬X3 ∨ X2·X3. Таблицы истинности проверены; 17 тестов проходят.

## Примечание о комплекте

В выданных SGF для задач 15–17, 29–30, 32–34 отсутствуют позиции (файлы содержат
только заголовок SZ[13]); это отмечено в отчёте. Никакие позиции не подменялись
выдуманными данными.
