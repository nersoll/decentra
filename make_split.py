# make_split.py
# Создаёт train/test из пачки транзакций + файла клиентов.
# Зависимости: pandas, numpy

import argparse
from pathlib import Path
import sys
import pandas as pd
import numpy as np

def load_fx(path: str | None):
    # Словарь курс -> KZT. По умолчанию все 1.0, KZT=1.0
    fx = {"KZT": 1.0}
    if path is None:
        print("[WARN] fx_csv не задан. Буду считать все валюты как KZT (коэффициент 1.0).", file=sys.stderr)
        return fx
    df = pd.read_csv(path)
    if not {"currency", "rate_to_KZT"}.issubset(df.columns):
        raise ValueError("fx_csv должен содержать столбцы: currency, rate_to_KZT")
    for _, r in df.iterrows():
        fx[str(r["currency"]).strip()] = float(r["rate_to_KZT"])
    return fx

def main():
    parser = argparse.ArgumentParser(description="Сборка train/test из транзакций и клиентов")
    parser.add_argument("--tx_glob", type=str, default="client_*_transactions_3m.csv",
                        help="Глоб-шаблон для файлов транзакций (по умолчанию client_*_transactions_3m.csv)")
    parser.add_argument("--clients_csv", type=str, required=True,
                        help="CSV с клиентами: client_code,name,status,age,city,avg_monthly_balance_KZT")
    parser.add_argument("--fx_csv", type=str, default=None,
                        help="(опц.) CSV с курсами валют: currency,rate_to_KZT")
    parser.add_argument("--train_out", type=str, default="train.csv")
    parser.add_argument("--test_out", type=str, default="test.csv")
    parser.add_argument("--test_size", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # 1) читаем транзакции
    tx_files = sorted(Path(".").glob(args.tx_glob))
    if not tx_files:
        raise FileNotFoundError(f"Не найдено файлов по шаблону: {args.tx_glob}")
    tx_list = []
    for p in tx_files:
        df = pd.read_csv(p)
        # ожидаемые колонки: client_code,name,product,status,city,date,category,amount,currency
        need = {"client_code","name","product","status","city","date","category","amount","currency"}
        if not need.issubset(df.columns):
            missing = need - set(df.columns)
            raise ValueError(f"{p}: отсутствуют столбцы: {missing}")
        tx_list.append(df)
    tx = pd.concat(tx_list, ignore_index=True)

    # 2) читаем клиентов
    clients = pd.read_csv(args.clients_csv)
    need_c = {"client_code","name","status","age","city","avg_monthly_balance_KZT"}
    if not need_c.issubset(clients.columns):
        missing = need_c - set(clients.columns)
        raise ValueError(f"{args.clients_csv}: отсутствуют столбцы: {missing}")

    # 3) мерж по client_code (берём профильные поля из clients)
    merged = tx.merge(
        clients[["client_code","name","status","age","city","avg_monthly_balance_KZT"]],
        on="client_code",
        suffixes=("_tx", "")
    )

    # 4) курсы валют и преобразование суммы в тенге
    fx = load_fx(args.fx_csv)
    merged["currency"] = merged["currency"].astype(str).str.strip()
    merged["rate_to_KZT"] = merged["currency"].map(fx).fillna(1.0)
    if merged["rate_to_KZT"].isna().any():
        print("[WARN] Есть валюты без курса — они будут приравнены к 1.0", file=sys.stderr)
        merged["rate_to_KZT"] = merged["rate_to_KZT"].fillna(1.0)

    merged["amount_relative_to_tenge"] = merged["amount"].astype(float) * merged["rate_to_KZT"]

    # 5) доля платежа от среднего баланса (с защитой от нуля/NaN)
    bal = pd.to_numeric(merged["avg_monthly_balance_KZT"], errors="coerce")
    amt = pd.to_numeric(merged["amount_relative_to_tenge"], errors="coerce")
    merged["payment_percent_of_avg_balance"] = np.where(
        (bal > 0) & np.isfinite(bal),
        amt / bal,
        0.0
    )

    # 6) финальный порядок столбцов
    final_cols = [
        "client_code",
        "name",
        "status",
        "age",
        "city",
        "product",
        "date",
        "category",
        "amount_relative_to_tenge",
        "currency",
        "payment_percent_of_avg_balance",
        "avg_monthly_balance_KZT",
    ]
    # Некоторые поля дублируются из tx и clients — убедимся, что есть все нужные
    for c in final_cols:
        if c not in merged.columns:
            raise ValueError(f"В итоговой таблице отсутствует ожидаемый столбец: {c}")

    final_df = merged[final_cols].copy()

    # 7) перемешиваем и делим 90/10
    final_df = final_df.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    n = len(final_df)
    n_test = max(1, int(round(n * args.test_size)))
    n_train = n - n_test

    train_df = final_df.iloc[:n_train].reset_index(drop=True)
    test_df  = final_df.iloc[n_train:].reset_index(drop=True)

    # 8) сохраняем
    train_df.to_csv(args.train_out, index=False)
    test_df.to_csv(args.test_out, index=False)

    print(f"Готово ✅  Строк: {n} → train: {len(train_df)} | test: {len(test_df)}")
    print(f"train → {Path(args.train_out).resolve()}")
    print(f"test  → {Path(args.test_out).resolve()}")

if __name__ == "__main__":
    main()
