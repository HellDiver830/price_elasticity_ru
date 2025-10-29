
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"

def main(k: int = 15):
    path = REPORTS / "elasticities.csv"
    if not path.exists():
        raise SystemExit("[top_items] не найден reports/elasticities.csv. Сначала запустите: python -m src.elasticity")
    df = pd.read_csv(path)
    # Самые эластичные (по модулю)
    top_elastic = df.reindex(df["beta_elasticity"].abs().sort_values(ascending=False).index).head(k)
    # Наименее эластичные
    top_inelastic = df.reindex(df["beta_elasticity"].abs().sort_values(ascending=True).index).head(k)

    print("\n=== ТОП эластичных товаров (|β| наибольшие) ===")
    print(top_elastic[["StockCode","periods","beta_elasticity","r2"]].to_string(index=False))

    print("\n=== ТОП неэластичных товаров (|β| наименьшие) ===")
    print(top_inelastic[["StockCode","periods","beta_elasticity","r2"]].to_string(index=False))

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=15)
    args = ap.parse_args()
    main(k=args.k)
