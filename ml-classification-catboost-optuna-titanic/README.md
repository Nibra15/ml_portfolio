# Titanic: предсказание выживания пассажиров (CatBoost + Optuna)

Бинарная классификация на данных соревнования Kaggle [Titanic](https://www.kaggle.com/competitions/titanic).
Цель — предсказать `Survived` (1 — выжил, 0 — погиб) по признакам пассажира.

## Результаты

| Метрика | Значение |
|---|---|
| Лучшая accuracy на кросс-валидации (5 фолдов, Optuna) | 0.845 |
| Accuracy на отложенной тестовой выборке (20%) | 0.804 |

Лучшие параметры CatBoost, найденные Optuna:
`iterations=592, depth=6, learning_rate=0.191, l2_leaf_reg=8.45, random_strength=1.44`.

Подробный разбор (EDA, classification report, матрица ошибок, SHAP) — в ноутбуке.

## Структура

```
ml-classification-catboost-optuna-titanic/
├── titanic_catboost_optuna.ipynb   # основной ноутбук
├── README.md
├── requirements.txt
└── .gitignore
```

## Ход работы

1. **Импорт библиотек и загрузка данных** (`train.csv`, `test.csv`).
2. **EDA** — пропуски, распределение классов, выживаемость по полу, классу, порту, возрасту и стоимости билета.
3. **Признаки** — `FamilySize`, `IsAlone`, `Title` (из имени), `Deck` (из номера каюты), `TicketGroupSize`.
4. **Подготовка** — удаление `PassengerId`, `Name`, `Ticket`, `Cabin`; пропуски в категориальных признаках заполняются значением `Unknown`.
5. **Разбиение** — 80/20 со стратификацией по `Survived`.
6. **Подбор гиперпараметров** — Optuna (TPE), 30 попыток, 5-фолдовая кросс-валидация, метрика — accuracy.
7. **Оценка** — accuracy, classification report и матрица ошибок на тесте.
8. **Интерпретация** — SHAP (`TreeExplainer`): summary plot и средний вклад признаков.
9. **Финальная модель** — переобучение на всей обучающей выборке и сохранение `submission.csv`.

## Запуск

Ноутбук рассчитан на среду Kaggle. Данные ожидаются в `/kaggle/input/competitions/titanic/`,
файл для отправки сохраняется в `/kaggle/working/submission.csv`.

Локально:
1. Скачать `train.csv` и `test.csv` с соревнования и поправить пути в ячейках загрузки и сохранения.
2. Установить зависимости: `pip install -r requirements.txt`.
3. Запустить `titanic_catboost_optuna.ipynb`.

## Примечания

- Random seed зафиксирован (42) в разбиении, CatBoost и Optuna.
- В ноутбуке сохранены выводы выполнения (логи обучения CatBoost и Optuna).
