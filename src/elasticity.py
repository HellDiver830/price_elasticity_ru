
import pandas as pd
import numpy as np
from pathlib import Path
from dateutil.relativedelta import relativedelta
import math
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
REPORTS = ROOT / "reports"
FIG = REPORTS / "figures"
REPORTS.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

def _read_data() -> pd.DataFrame:
    # Пытаемся прочитать CSV или Excel
    # Ожидаемые имена: online_retail_II.csv / Online Retail.xlsx и т.п.
    candidates = list(RAW.glob("*.csv")) + list(RAW.glob("*.xlsx"))
    if not candidates:
        raise SystemExit("[elasticity] Не найдено файлов в data/raw/. Положите CSV или Excel Online Retail II.")
    path = candidates[0]
    print(f"[elasticity] читаем файл: {path.name}")
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path, encoding="utf-8", low_memory=False)
    else:
        # Excel может содержать несколько листов; берём первый ненулевой
        xls = pd.ExcelFile(path)
        sheet = xls.sheet_names[0]
        df = pd.read_excel(path, sheet_name=sheet)
    return df

def _prepare(df: pd.DataFrame) -> pd.DataFrame:
    # Приводим имена колонок к стандартным, если нужно
    cols = {c.lower(): c for c in df.columns}
    rename = {}
    for std, variants in {
        "InvoiceNo": ["InvoiceNo","Invoice","invoice","Invoice ID"],
        "StockCode": ["StockCode","Stock Code","stockcode","SKU"],
        "Description": ["Description","Desc","Product Name"],
        "Quantity": ["Quantity","Qty","quantity"],
        "InvoiceDate": ["InvoiceDate","Invoice Date","date","Date"],
        "UnitPrice": ["UnitPrice","Price","Unit Price","price"],
        "CustomerID": ["CustomerID","Customer ID","Customer","customerid"],
        "Country": ["Country","country"],
    }.items():
        for v in variants:
            if v in df.columns:
                rename[v] = std
                break
    df = df.rename(columns=rename)

    need = ["InvoiceNo","StockCode","Quantity","InvoiceDate","UnitPrice"]
    for n in need:
        if n not in df.columns:
            raise SystemExit(f"[elasticity] не найдена колонка {n} в данных")

    # Удаляем возвраты (InvoiceNo начинается с 'C')
    df = df[~df["InvoiceNo"].astype(str).str.startswith("C")]
    # Положительные количество и цена
    df = df[(pd.to_numeric(df["Quantity"], errors="coerce") > 0) & (pd.to_numeric(df["UnitPrice"], errors="coerce") > 0)].copy()

    # Дата и YearMonth
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["YearMonth"] = df["InvoiceDate"].dt.to_period("M").astype(str)

    # Нормализуем типы
    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
    df["UnitPrice"] = pd.to_numeric(df["UnitPrice"], errors="coerce")

    # Фильтр по разумным ценам/количествам (обрежем экстремальные топ-0.5%)
    for col in ["Quantity","UnitPrice"]:
        q_hi = df[col].quantile(0.995)
        df = df[df[col] <= q_hi]
    return df

def _aggregate(df: pd.DataFrame) -> pd.DataFrame:
    # Агрегаты по товару и месяцу
    agg = (df
        .groupby(["StockCode","YearMonth"], as_index=False)
        .agg(qty=("Quantity","sum"),
             price=("UnitPrice","mean"))
    )
    # убираем нули и NaN
    agg = agg.replace([np.inf,-np.inf], np.nan).dropna(subset=["qty","price"])
    agg = agg[(agg["qty"] > 0) & (agg["price"] > 0)]
    return agg

def _fit_per_sku(agg: pd.DataFrame, min_periods: int = 5) -> pd.DataFrame:
    rows = []
    for sku, g in agg.groupby("StockCode"):
        if len(g) < min_periods:
            continue
        X = np.log(g["price"].values).reshape(-1,1)
        y = np.log(g["qty"].values)
        if np.isinf(X).any() or np.isinf(y).any():
            continue
        # простая линейная регрессия
        model = LinearRegression().fit(X, y)
        beta = float(model.coef_[0])  # эластичность
        r2 = float(model.score(X, y))
        rows.append({"StockCode": sku, "periods": int(len(g)), "beta_elasticity": beta, "r2": r2})
    return pd.DataFrame(rows).sort_values("beta_elasticity")

def _plot_hist(df_res: pd.DataFrame):
    if df_res.empty:
        print("[elasticity] недостаточно данных для построения гистограммы")
        return
    plt.figure(figsize=(8,5))
    df_res["beta_elasticity"].plot(kind="hist", bins=40, edgecolor="black")
    plt.title("Распределение оценок ценовой эластичности (β)")
    plt.xlabel("β в модели log(qty) ~ log(price)")
    plt.ylabel("Частота")
    (FIG / "elasticity_hist.png").parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(FIG / "elasticity_hist.png", dpi=120)
    plt.close()

def main():
    df = _read_data()
    df = _prepare(df)
    agg = _aggregate(df)
    print(f"[elasticity] агрегатов SKU×месяц: {len(agg)} (уникальных SKU: {agg['StockCode'].nunique()})")
    res = _fit_per_sku(agg, min_periods=5)
    out_csv = REPORTS / "elasticities.csv"
    res.to_csv(out_csv, index=False)
    print(f"[elasticity] сохранено: {out_csv} | строк: {len(res)}")
    # несколько сводных
    if not res.empty:
        med = res["beta_elasticity"].median()
        share_elastic = (res["beta_elasticity"].abs() > 1).mean()
        print(f"[elasticity] медиана β: {med:.3f} | доля |β|>1: {share_elastic:.2%}")
    _plot_hist(res)

if __name__ == "__main__":
    main()
