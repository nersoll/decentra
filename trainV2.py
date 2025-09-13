# train_grouped_v2.py
# Требования: pandas, numpy, scikit-learn>=1.1, torch
# pip install pandas numpy scikit-learn torch

import argparse
from pathlib import Path
from copy import deepcopy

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
# 0) reproducibility
# ---------------------------
def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------
# 1) MLP модель
# ---------------------------
class MLP(nn.Module):
    def __init__(self, in_features: int, out_classes: int, hidden: int = 128, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, out_classes),
        )

    def forward(self, x):
        return self.net(x)  # логиты


# ---------------------------
# 2) Метрики под задачу
# ---------------------------
def topk_accuracy(y_true: np.ndarray, y_scores: np.ndarray, k: int = 4) -> float:
    topk = np.argsort(-y_scores, axis=1)[:, :k]
    return (topk == y_true[:, None]).any(axis=1).mean()

def leaderboard_top4_score(y_true: np.ndarray, y_scores: np.ndarray) -> float:
    # Баллы: 1-е=20, 2-е=15, 3-е=10, 4-е=5, вне топ-4=0
    points = np.array([20, 15, 10, 5])
    top4 = np.argsort(-y_scores, axis=1)[:, :4]
    ranks = np.full(len(y_true), -1, dtype=int)
    mask = (top4 == y_true[:, None])
    hit_rows = np.where(mask.any(axis=1))[0]
    ranks[hit_rows] = mask[hit_rows].argmax(axis=1)
    return np.where(ranks == -1, 0, points[ranks]).mean()


# ---------------------------
# 3) Дата-фичи (без утечки)
# ---------------------------
def add_date_features(df: pd.DataFrame) -> pd.DataFrame:
    if "date" not in df.columns:
        return df
    d = pd.to_datetime(df["date"], errors="coerce")
    # компактные фичи; исходную колонку 'date' не оставляем в признаках
    df = df.copy()
    max_d = d.max()
    df["date_month_cat"] = d.dt.month.astype("Int64").astype(str).radd("M_")
    df["date_dow_cat"] = d.dt.dayofweek.astype("Int64").astype(str).radd("D_")  # 0=Mon..6=Sun
    # "давность" транзакции в днях (числовая)
    df["recency_days"] = (max_d - d).dt.days.astype("float32")
    return df


# ---------------------------
# 4) Препроцессор
# ---------------------------
def build_preprocessor(df: pd.DataFrame, target_col: str, drop_cols: list[str]):
    feat_cols = [c for c in df.columns if c not in drop_cols + [target_col]]

    # числовые / категориальные (по типам)
    num_cols = [c for c in feat_cols if pd.api.types.is_numeric_dtype(df[c])]
    cat_cols = [c for c in feat_cols if not pd.api.types.is_numeric_dtype(df[c])]

    num_t = Pipeline(steps=[("scaler", StandardScaler())])

    # OneHot с объединением редких категорий:
    # min_frequency=0.01 -> отдельная колонка только если категория >=1% train-строк
    # handle_unknown="infrequent_if_exist" -> неизвестные/редкие валидационные уйдут в "infrequent"
    cat_t = Pipeline(steps=[
        ("ohe", OneHotEncoder(
            handle_unknown="infrequent_if_exist",
            min_frequency=0.01,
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


def print_ohe_details(pre: ColumnTransformer, num_cols: list[str], cat_cols: list[str]):
    """Аккуратно печатаем one-hot столбцы и их разбиение по исходным колонкам."""
    print("\n[One-Hot разбиение]")
    # 1) список итоговых имён только для категориальных
    try:
        ohe = pre.named_transformers_["cat"].named_steps["ohe"]
    except Exception:
        print("Не удалось получить OneHotEncoder из пайплайна.")
        return

    # Имена всех one-hot признаков
    ohe_feature_names = ohe.get_feature_names_out(cat_cols)  # например: status_A, city_infrequent_sklearn, ...
    print(f"Всего one-hot колонок: {len(ohe_feature_names)}")
    # 2) разбиение по исходным колонкам
    cats_per_col = ohe.categories_  # список массивов категорий по каждому исходному столбцу
    idx = 0
    for col, cats in zip(cat_cols, cats_per_col):
        # Для каждой категории у данного столбца OneHot создаёт по колонке
        # имена идут в том же порядке
        col_names = ohe_feature_names[idx: idx + len(cats)]
        idx += len(cats)
        print(f"  - {col}: {len(col_names)} колонок")
        for name in col_names:
            print(f"      • {name}")

    # 3) короткая сводка по блокам
    print("\n[Сводка признаков]")
    print(f"Числовых (после scaler): {len(num_cols)} -> {', '.join(num_cols) if num_cols else '(нет)'}")
    print(f"Категориальных (сырьё): {len(cat_cols)} -> {', '.join(cat_cols) if cat_cols else '(нет)'}")
    # Итоговый размер (числовые + one-hot)
    total_features = len(num_cols) + len(ohe_feature_names)
    print(f"Итого признаков после препроцессинга: {total_features}\n")


# ---------------------------
# 5) Обучение 1 фолда с early stopping
# ---------------------------
def train_one_fold(
    X_tr: np.ndarray, y_tr: np.ndarray,
    X_va: np.ndarray, y_va: np.ndarray,
    num_classes: int,
    epochs: int = 50,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    hidden: int = 128,
    dropout: float = 0.1,
    device: str = "cpu",
    patience: int = 10,
):
    model = MLP(in_features=X_tr.shape[1], out_classes=num_classes, hidden=hidden, dropout=dropout).to(device)

    # Веса классов по инверсии частот
    class_counts = np.bincount(y_tr, minlength=num_classes)
    weights = class_counts.sum() / (class_counts + 1e-6)
    weights = weights / weights.mean()
    weights_t = torch.tensor(weights, dtype=torch.float32, device=device)

    criterion = nn.CrossEntropyLoss(weight=weights_t)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    # DataLoaders
    X_tr_t = torch.tensor(X_tr, dtype=torch.float32)
    y_tr_t = torch.tensor(y_tr, dtype=torch.long)
    X_va_t = torch.tensor(X_va, dtype=torch.float32)
    y_va_t = torch.tensor(y_va, dtype=torch.long)

    train_loader = DataLoader(TensorDataset(X_tr_t, y_tr_t), batch_size=batch_size, shuffle=True)
    valid_loader = DataLoader(TensorDataset(X_va_t, y_va_t), batch_size=batch_size, shuffle=False)

    best_state = None
    best_val_loss = float("inf")
    stalled = 0

    for epoch in range(1, epochs + 1):
        # ---- train
        model.train()
        running = 0.0
        for xb, yb in train_loader:
            xb = xb.to(device); yb = yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            running += loss.item() * xb.size(0)
        avg_loss = running / len(X_tr)

        # ---- valid
        model.eval()
        all_logits, all_true = [], []
        val_loss_sum = 0.0
        with torch.no_grad():
            for xb, yb in valid_loader:
                xb = xb.to(device); yb = yb.to(device)
                logits = model(xb)
                loss = criterion(logits, yb)
                val_loss_sum += loss.item() * xb.size(0)
                all_logits.append(logits.cpu().numpy())
                all_true.append(yb.cpu().numpy())

        y_scores = np.concatenate(all_logits, axis=0)
        y_true = np.concatenate(all_true, axis=0)
        y_pred = y_scores.argmax(axis=1)

        val_loss = val_loss_sum / len(y_va)
        acc = accuracy_score(y_true, y_pred)
        t4 = topk_accuracy(y_true, y_scores, k=4)
        lb = leaderboard_top4_score(y_true, y_scores)

        print(f"Эпоха {epoch:02d}: loss={avg_loss:.4f} | val_loss={val_loss:.4f} | "
              f"val_acc={acc:.4f} | top4={t4:.4f} | LB={lb:.2f}/20")

        # early stopping по val_loss
        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_state = deepcopy(model.state_dict())
            stalled = 0
        else:
            stalled += 1
            if stalled >= patience:
                print(f"Early stopping на эпохе {epoch:02d}. Лучшая val_loss={best_val_loss:.4f}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    # финальные логиты на валидации лучшей моделью
    model.eval()
    all_logits = []
    with torch.no_grad():
        for xb, _ in valid_loader:
            xb = xb.to(device)
            logits = model(xb)
            all_logits.append(logits.cpu().numpy())
    y_scores = np.concatenate(all_logits, axis=0)

    return model, y_scores


# ---------------------------
# 6) main
# ---------------------------
def main(args):
    set_seed(42)

    # читаем таблицу
    df_full = pd.read_csv(args.train_csv)

    # проверки
    if args.target not in df_full.columns:
        raise ValueError(f"Целевая колонка '{args.target}' отсутствует в файле.")
    if "client_code" not in df_full.columns:
        raise ValueError("Ожидается колонка 'client_code' для групповой валидации.")

    # группы по клиенту
    groups = df_full["client_code"].values

    # безопасные фичи из даты при --keep_date
    if args.keep_date and "date" in df_full.columns:
        df_full = add_date_features(df_full)
        print("[info] Добавлены дата-фичи: date_month_cat, date_dow_cat, recency_days")

    # какие столбцы не подавать в признаки
    drop_leaky = {"client_code", "name", args.target, "date"}  # 'date' как сырьё не используем
    # строим препроцессор
    pre, num_cols, cat_cols = build_preprocessor(df_full, args.target, list(drop_leaky))

    # стратифицированная групповая разбивка
    y_all_raw = df_full[args.target].values
    sgkf = StratifiedGroupKFold(n_splits=args.n_splits, shuffle=True, random_state=42)
    tr_idx, va_idx = next(iter(sgkf.split(df_full, y_all_raw, groups=groups)))

    df_tr = df_full.iloc[tr_idx].reset_index(drop=True)
    df_va = df_full.iloc[va_idx].reset_index(drop=True)

    # fit/transform
    X_tr = pre.fit_transform(df_tr.drop(columns=[args.target] + list(drop_leaky & set(df_tr.columns))))
    X_va = pre.transform(df_va.drop(columns=[args.target] + list(drop_leaky & set(df_va.columns))))

    # печать деталей one-hot (после fit!)
    print_ohe_details(pre, num_cols, cat_cols)

    # кодируем метки по train
    classes, y_tr = np.unique(df_tr[args.target].values, return_inverse=True)
    class_to_idx = {c: i for i, c in enumerate(classes)}
    y_va = np.array([class_to_idx[c] for c in df_va[args.target].values], dtype=np.int64)
    num_classes = len(classes)

    # устройство
    device = "cuda" if (args.cuda and torch.cuda.is_available()) else "cpu"
    print(f"Устройство: {device}")
    print(f"Классов: {num_classes}")

    # обучение
    model, y_va_scores = train_one_fold(
        X_tr, y_tr, X_va, y_va,
        num_classes=num_classes,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        hidden=args.hidden,
        dropout=args.dropout,
        device=device,
        patience=args.patience,
    )

    # итоговые метрики
    top1 = accuracy_score(y_va, y_va_scores.argmax(axis=1))
    top4 = topk_accuracy(y_va, y_va_scores, k=4)
    lb   = leaderboard_top4_score(y_va, y_va_scores)

    print("\nИтоговые метрики (лучший снапшот):")
    print(f"Top-1 accuracy: {top1:.4f}")
    print(f"Top-4 accuracy: {top4:.4f}")
    print(f"Лидерборд-скор (средний балл за топ-4): {lb:.2f} / 20")

    # сохранения
    np.save(args.out_scores, y_va_scores)
    pd.Series(classes).to_csv(args.out_classes, index=False, header=False)
    print(f"\nСохранено: логиты вал. → {Path(args.out_scores).resolve()}")
    print(f"Сохранено: порядок классов → {Path(args.out_classes).resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Тренер с защитой от утечек + one-hot отчёт + дата-фичи")
    parser.add_argument("--train_csv", type=str, required=True, help="Путь к train.csv")
    parser.add_argument("--target", type=str, required=True, help="Имя целевой колонки (класс/продукт)")

    # обучение
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=10)

    # валидация
    parser.add_argument("--n_splits", type=int, default=5, help="Число фолдов для StratifiedGroupKFold (берём первый)")

    # флаги
    parser.add_argument("--cuda", action="store_true", help="Использовать GPU, если доступен")
    parser.add_argument("--keep_date", action="store_true",
                        help="Добавить безопасные фичи из даты (month/dayofweek/recency_days)")

    # вывод
    parser.add_argument("--out_scores", type=str, default="valid_logits.npy")
    parser.add_argument("--out_classes", type=str, default="classes.csv")

    args = parser.parse_args()
    main(args)
