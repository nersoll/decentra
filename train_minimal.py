import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader


# ---------------------------
# 0) Фиксируем случайность
# ---------------------------
def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------
# 1) Простая MLP-модель
# ---------------------------
class MLP(nn.Module):
    def __init__(self, in_features: int, out_classes: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_classes),
        )

    def forward(self, x):
        return self.net(x)  # логиты


# ---------------------------
# 2) Построение препроцессора
# ---------------------------
def build_preprocessor(df: pd.DataFrame, target_col: str, drop_cols: list[str]):
    """
    Возвращает sklearn ColumnTransformer:
      - числовые -> стандартизировать
      - категориальные -> one-hot (с объединением редких категорий)
    """
    feat_cols = [c for c in df.columns if c not in drop_cols + [target_col]]
    # Определим типы
    num_cols = [c for c in feat_cols if pd.api.types.is_numeric_dtype(df[c])]
    cat_cols = [c for c in feat_cols if not pd.api.types.is_numeric_dtype(df[c])]

    # Стандартизация числовых
    num_t = Pipeline(steps=[
        ("scaler", StandardScaler())
    ])

    # One-Hot с защитой от взрыва кардинальности:
    # - infrequent_if_exist объединит редкие категории в один "infrequent" столбец
    # - min_frequency можно задавать числом (например, >= 20 наблюдений)
    #   или долей (например, >= 1% строк)
    cat_t = Pipeline(steps=[
        ("ohe", OneHotEncoder(
            handle_unknown="infrequent_if_exist",
            min_frequency=0.01,           # >=1% выборки → отдельная колонка
            sparse_output=False
        ))
    ])

    pre = ColumnTransformer(
        transformers=[
            ("num", num_t, num_cols),
            ("cat", cat_t, cat_cols),
        ],
        remainder="drop"
    )

    return pre, num_cols, cat_cols


# ---------------------------
# 3) Обучение на одном grouped-фолде
# ---------------------------
def train_one_fold(
    X_tr: np.ndarray, y_tr: np.ndarray,
    X_va: np.ndarray, y_va: np.ndarray,
    num_classes: int,
    epochs: int = 10,
    batch_size: int = 64,
    lr: float = 1e-3,
    device: str = "cpu",
    hidden: int = 64,
):
    model = MLP(in_features=X_tr.shape[1], out_classes=num_classes, hidden=hidden).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # DataLoaders
    X_tr_t = torch.tensor(X_tr, dtype=torch.float32)
    y_tr_t = torch.tensor(y_tr, dtype=torch.long)
    X_va_t = torch.tensor(X_va, dtype=torch.float32)
    y_va_t = torch.tensor(y_va, dtype=torch.long)

    train_loader = DataLoader(TensorDataset(X_tr_t, y_tr_t), batch_size=batch_size, shuffle=True)
    valid_loader = DataLoader(TensorDataset(X_va_t, y_va_t), batch_size=batch_size, shuffle=False)

    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            running += loss.item() * xb.size(0)

        # Валидация
        model.eval()
        all_logits, all_true = [], []
        with torch.no_grad():
            for xb, yb in valid_loader:
                xb = xb.to(device)
                logits = model(xb)
                all_logits.append(logits.cpu().numpy())
                all_true.append(yb.numpy())
        y_scores = np.concatenate(all_logits, axis=0)
        y_pred = y_scores.argmax(axis=1)
        y_true = np.concatenate(all_true, axis=0)

        acc = accuracy_score(y_true, y_pred)
        avg_loss = running / len(X_tr)
        print(f"Эпоха {epoch:02d}: loss={avg_loss:.4f} | val_acc={acc:.4f}")

    return model, y_scores


# ---------------------------
# 4) Главная функция
# ---------------------------
def main(args):
    set_seed(42)

    # Читаем исходный train.csv (должен содержать client_code и прочее)
    df_full = pd.read_csv(args.train_csv)

    # Проверим наличие ключевых колонок
    must_have = {"client_code", args.target}
    missing = must_have - set(df_full.columns)
    if missing:
        raise ValueError(f"В файле нет обязательных колонок: {missing}")

    # Сохраним группы заранее (до выбрасывания колонок из признаков)
    groups = df_full["client_code"].values

    # Какие столбцы НЕ подавать в признаки (течные/идентификаторы/цель)
    drop_leaky = {"client_code", "name", args.target}
    # По умолчанию убираем и 'date' — её добавим позже как аккуратные фичи (месяц, день недели и т.п.)
    if "date" in df_full.columns and not args.keep_date:
        drop_leaky.add("date")

    # Строим препроцессор на очищенном наборе колонок
    pre, num_cols, cat_cols = build_preprocessor(df_full, args.target, list(drop_leaky))

    # Стратифицированная ГРУППОВАЯ разбивка: сохраняем доли классов и не пересекаем клиентов
    y_all_raw = df_full[args.target].values
    sgkf = StratifiedGroupKFold(n_splits=args.n_splits, shuffle=True, random_state=42)
    first_split = next(iter(sgkf.split(df_full, y_all_raw, groups=groups)))
    tr_idx, va_idx = first_split

    df_tr = df_full.iloc[tr_idx].reset_index(drop=True)
    df_va = df_full.iloc[va_idx].reset_index(drop=True)

    # Фитим препроцессор на train, трансформим и train, и valid
    X_tr = pre.fit_transform(df_tr.drop(columns=[args.target] + list(drop_leaky & set(df_tr.columns))))
    X_va = pre.transform(df_va.drop(columns=[args.target] + list(drop_leaky & set(df_va.columns))))

    # Кодируем метки в 0..C-1 по train
    classes, y_tr = np.unique(df_tr[args.target].values, return_inverse=True)
    class_to_idx = {c: i for i, c in enumerate(classes)}
    y_va = np.array([class_to_idx[c] for c in df_va[args.target].values], dtype=np.int64)
    num_classes = len(classes)

    # Устройство
    device = "cuda" if (args.cuda and torch.cuda.is_available()) else "cpu"
    print(f"Устройство: {device}")
    print(f"Числовых фич: {len(num_cols)} | Категориальных фич: {len(cat_cols)}")
    print(f"Итого признаков после препроцессинга: {X_tr.shape[1]} | Классов: {num_classes}")

    # Обучение
    model, y_va_scores = train_one_fold(
        X_tr, y_tr, X_va, y_va,
        num_classes=num_classes,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=device,
        hidden=args.hidden,
    )

    # Итоговая метрика на валидации
    y_va_pred = y_va_scores.argmax(axis=1)
    acc = accuracy_score(y_va, y_va_pred)
    print(f"\nИтоговая точность (grouped, один фолд): {acc:.4f}")

    # Сохранения
    np.save(args.out_scores, y_va_scores)
    pd.Series(classes).to_csv(args.out_classes, index=False, header=False)
    print(f"Сохранено: логиты вал. → {Path(args.out_scores).resolve()}")
    print(f"Сохранено: порядок классов → {Path(args.out_classes).resolve()}")

    # (опционально) быстрый sanity-check: обучить на перемешанных метках — должно быть близко к случайному
    if args.sanity_check:
        rng = np.random.default_rng(0)
        y_perm = rng.permutation(y_tr.copy())
        _model, _scores = train_one_fold(
            X_tr, y_perm, X_va, y_va,
            num_classes=num_classes,
            epochs=max(2, args.epochs // 2),
            batch_size=args.batch_size,
            lr=args.lr,
            device=device,
            hidden=args.hidden,
        )
        acc_perm = accuracy_score(y_va, _scores.argmax(axis=1))
        print(f"[Sanity-check] Точность при перемешанных ярлыках (должна быть ~1/C): {acc_perm:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Тренер с защитой от утечек (StratifiedGroupKFold + anti-leak)")
    parser.add_argument("--train_csv", type=str, required=True, help="Путь к train.csv")
    parser.add_argument("--target", type=str, required=True, help="Имя целевой колонки (класс/продукт)")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, default=64, help="Размер скрытого слоя MLP")
    parser.add_argument("--n_splits", type=int, default=5, help="Число фолдов для StratifiedGroupKFold (берём первый)")
    parser.add_argument("--cuda", action="store_true", help="Использовать GPU, если доступен")
    parser.add_argument("--keep_date", action="store_true", help="Оставить столбец date в признаках (по умолчанию выкинут)")
    parser.add_argument("--sanity_check", action="store_true", help="Быстрый прогон с перемешанными метками")
    parser.add_argument("--out_scores", type=str, default="valid_logits.npy")
    parser.add_argument("--out_classes", type=str, default="classes.csv")
    args = parser.parse_args()
    main(args)