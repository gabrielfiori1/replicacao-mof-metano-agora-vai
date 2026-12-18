from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, cross_val_predict, train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, root_mean_squared_error

# Caminhos e colunas
DATA_PATH = Path("data/raw/Dados de 300 MOFs para Rede Neural.xlsx")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SHEET_NAME = "trabalho_MOFs"
FEATURE_COLUMNS = [
    "void fraction",
    "pore volume (cm3/g)",
    "Density (g/cm3)",
    "GSA (m2/g)",
    "PLD",
    "LCD",
]
TARGET_COLUMN = "Adsorcao (5.8bar e 280K)"


def compute_wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calcula WAPE (%) conforme Eq. 9 do artigo de Fanourgakis et al. (2019)."""
    return float(np.sum(np.abs(y_true - y_pred)) / np.sum(y_true) * 100.0)


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "R2": round(float(r2_score(y_true, y_pred)), 4),
        "RMSE": round(float(root_mean_squared_error(y_true, y_pred)), 4),
        "MAE": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "WAPE_percent": round(compute_wape(y_true, y_pred), 4),
    }


def main() -> None:
    # 1. Leitura dos dados (tenta a aba 'trabalho_MOFs'; se não existir, lê a primeira)
    excel_file = pd.ExcelFile(DATA_PATH)
    sheet = SHEET_NAME if SHEET_NAME in excel_file.sheet_names else excel_file.sheet_names[0]
    df = pd.read_excel(DATA_PATH, sheet_name=sheet)

    # Normaliza nomes de colunas caso haja 'cm³/g' vs 'cm3/g'
    df.columns = [col.replace("³", "3").strip() for col in df.columns]
    df = df.dropna(subset=FEATURE_COLUMNS + [TARGET_COLUMN])

    X = df[FEATURE_COLUMNS].to_numpy(dtype=float)
    y = df[TARGET_COLUMN].to_numpy(dtype=float)

    # 2. Validação cruzada 10-fold (metodologia da Tabela 2 do artigo)
    kf = KFold(n_splits=10, shuffle=True, random_state=42)
    rf_cv = RandomForestRegressor(n_estimators=500, random_state=42, n_jobs=-1)
    y_cv_pred = cross_val_predict(rf_cv, X, y, cv=kf)
    cv_metrics = evaluate_predictions(y, y_cv_pred)

    # 3. Divisão Treino/Teste (80/20) para gráfico de dispersão (estilo Fig. 4 do artigo)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    rf_split = RandomForestRegressor(n_estimators=500, random_state=42, n_jobs=-1)
    rf_split.fit(X_train, y_train)

    y_train_pred = rf_split.predict(X_train)
    y_test_pred = rf_split.predict(X_test)

    train_metrics = evaluate_predictions(y_train, y_train_pred)
    test_metrics = evaluate_predictions(y_test, y_test_pred)

    results = {
        "dataset_rows": len(df),
        "10_fold_cross_validation": cv_metrics,
        "train_split": train_metrics,
        "test_split": test_metrics,
    }

    (RESULTS_DIR / "metrics.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(results, indent=2, ensure_ascii=False))

    # 4. Gráfico de dispersão (Exact vs Machine Learning)
    plt.figure(figsize=(6.5, 6))
    plt.scatter(y_train, y_train_pred, color="green", alpha=0.6, label=f"Treino (N={len(y_train)})")
    plt.scatter(y_test, y_test_pred, color="red", alpha=0.7, label=f"Teste (N={len(y_test)})")

    max_val = max(y.max(), y_train_pred.max(), y_test_pred.max()) * 1.05
    plt.plot([0, max_val], [0, max_val], color="steelblue", linewidth=1.2)
    plt.xlim(0, max_val)
    plt.ylim(0, max_val)
    plt.xlabel("exact method (vSTP/v)")
    plt.ylabel("Machine Learning method (vSTP/v)")
    plt.title("std. struc.  T=280 K  P=5.8 bar")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "std_structures_280K_5_8bar.png", dpi=300)
    plt.close()


if __name__ == "__main__":
    main()