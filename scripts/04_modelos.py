"""
04_modelos.py
Preprocesamiento, entrenamiento y evaluación de modelos de regresión para predecir el KDA.

Se comparan dos escenarios (sin fuga de datos):
  - Escenario A (previo): solo información conocida antes de la partida.
  - Escenario B (minuto 10): lo anterior + estadísticas al minuto 10 del timeline.

Modelos evaluados:
  1. Regresión Lineal (baseline)
  2. Random Forest
  3. Gradient Boosting
  4. Red Neuronal sencilla (PyTorch)

La división entrenamiento/test y la validación cruzada se hacen agrupando por match_id
para que los 10 jugadores de una misma partida no se mezclen entre conjuntos.
"""
import os
import random

import matplotlib
matplotlib.use("Agg")  # permite guardar gráficos sin abrir ventanas
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch.utils.data import DataLoader, TensorDataset

# ------------------------------------------------------------------
# Configuración y semilla para reproducibilidad
# ------------------------------------------------------------------
SEMILLA = 42
random.seed(SEMILLA)
np.random.seed(SEMILLA)
torch.manual_seed(SEMILLA)

sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 120

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUTA_DATASET = os.path.join(RAIZ, "data", "processed", "dataset_kda.csv")
CARPETA_OUTPUTS = os.path.join(RAIZ, "outputs")
os.makedirs(CARPETA_OUTPUTS, exist_ok=True)

# Variables por escenario (parche es constante "16.23" en todo el dataset, no aporta señal)
CAT_PREVIAS = ["campeon", "rol", "lado"]
NUM_PREVIAS = [
    "rango_num", "lp", "partidas_temporada", "winrate_temporada",
    "racha", "veterano", "nuevo_en_division",
]
NUM_MINUTO_10 = [
    "oro_10", "dif_oro_10", "xp_10", "nivel_10", "cs_10",
    "kills_10", "deaths_10", "assists_10", "kda_10",
]


# ------------------------------------------------------------------
# Funciones auxiliares
# ------------------------------------------------------------------
def crear_preprocesador(cols_num, cols_cat):
    """Prepara las variables numéricas (imputación + escalado) y categóricas (One-Hot)."""
    pipe_num = Pipeline([
        ("imputar", SimpleImputer(strategy="median")),
        ("escalar", StandardScaler()),
    ])
    pipe_cat = Pipeline([
        ("imputar", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", pipe_num, cols_num),
        ("cat", pipe_cat, cols_cat),
    ])


def calcular_metricas(y_real_kda, y_pred_log):
    """Deshace log1p y calcula MAE, RMSE y R² en la escala real del KDA."""
    y_pred_kda = np.clip(np.expm1(y_pred_log), 0, None)
    return {
        "MAE": mean_absolute_error(y_real_kda, y_pred_kda),
        "RMSE": root_mean_squared_error(y_real_kda, y_pred_kda),
        "R2": r2_score(y_real_kda, y_pred_kda),
        "pred_kda": y_pred_kda,
    }


def entrenar_red_pytorch(X_train, y_train_log, X_test, epocas=40, batch_size=256):
    """Entrena un perceptrón multicapa sencillo (2 capas ocultas) en CPU."""
    torch.manual_seed(SEMILLA)
    n_entradas = X_train.shape[1]

    modelo = nn.Sequential(
        nn.Linear(n_entradas, 64),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(64, 32),
        nn.ReLU(),
        nn.Linear(32, 1),
    )

    optimizador = torch.optim.Adam(modelo.parameters(), lr=0.001)
    criterio = nn.MSELoss()

    ds_train = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train_log, dtype=torch.float32).unsqueeze(1),
    )
    loader = DataLoader(ds_train, batch_size=batch_size, shuffle=True)

    modelo.train()
    for _ in range(epocas):
        for xb, yb in loader:
            optimizador.zero_grad()
            salida = modelo(xb)
            loss = criterio(salida, yb)
            loss.backward()
            optimizador.step()

    modelo.eval()
    with torch.no_grad():
        pred_log = modelo(torch.tensor(X_test, dtype=torch.float32)).squeeze(1).numpy()
    return pred_log


def validacion_cruzada_sklearn(modelo, preprocesador, X, y_log, y_kda, grupos):
    """Validación cruzada de 5 pliegues agrupada por match_id."""
    gkf = GroupKFold(n_splits=5)
    maes, r2s = [], []
    for idx_tr, idx_val in gkf.split(X, y_log, grupos):
        pipe = Pipeline([("prep", preprocesador), ("modelo", modelo)])
        pipe.fit(X.iloc[idx_tr], y_log.iloc[idx_tr])
        pred_log = pipe.predict(X.iloc[idx_val])
        m = calcular_metricas(y_kda.iloc[idx_val].values, pred_log)
        maes.append(m["MAE"])
        r2s.append(m["R2"])
    return np.mean(maes), np.std(maes), np.mean(r2s), np.std(r2s)


# ------------------------------------------------------------------
# Entrenamiento y evaluación de un escenario
# ------------------------------------------------------------------
def evaluar_escenario(nombre_escenario, df, cols_num, cols_cat, idx_train, idx_test):
    print(f"\n================ {nombre_escenario} ================")
    X = df[cols_num + cols_cat]
    y_kda = df["kda"]
    y_log = np.log1p(y_kda)  # transformación logarítmica justificada en el EDA
    grupos = df["match_id"]

    X_train, X_test = X.iloc[idx_train], X.iloc[idx_test]
    y_train_log, y_test_kda = y_log.iloc[idx_train], y_kda.iloc[idx_test].values

    modelos_sklearn = {
        "Regresion Lineal": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, max_depth=12, random_state=SEMILLA, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=150, max_depth=4, learning_rate=0.05, random_state=SEMILLA
        ),
    }

    resultados = []
    predicciones_test = {}
    pipelines_entrenados = {}

    for nombre, modelo in modelos_sklearn.items():
        prep = crear_preprocesador(cols_num, cols_cat)
        pipe = Pipeline([("prep", prep), ("modelo", modelo)])
        pipe.fit(X_train, y_train_log)
        pred_log = pipe.predict(X_test)
        m = calcular_metricas(y_test_kda, pred_log)

        cv_mae, cv_mae_std, cv_r2, cv_r2_std = validacion_cruzada_sklearn(
            modelo, crear_preprocesador(cols_num, cols_cat), X, y_log, y_kda, grupos
        )

        print(f"  {nombre:18s} | Test MAE: {m['MAE']:.3f} | RMSE: {m['RMSE']:.3f} | "
              f"R2: {m['R2']:.3f} | CV5 R2: {cv_r2:.3f} ± {cv_r2_std:.3f}")

        resultados.append({
            "escenario": nombre_escenario,
            "modelo": nombre,
            "MAE": round(m["MAE"], 4),
            "RMSE": round(m["RMSE"], 4),
            "R2": round(m["R2"], 4),
            "CV5_MAE": f"{cv_mae:.3f} ± {cv_mae_std:.3f}",
            "CV5_R2": f"{cv_r2:.3f} ± {cv_r2_std:.3f}",
        })
        predicciones_test[nombre] = m["pred_kda"]
        pipelines_entrenados[nombre] = pipe

    # Red neuronal en PyTorch usando el mismo preprocesador
    prep_nn = crear_preprocesador(cols_num, cols_cat)
    X_train_np = prep_nn.fit_transform(X_train)
    X_test_np = prep_nn.transform(X_test)
    pred_nn_log = entrenar_red_pytorch(X_train_np, y_train_log.values, X_test_np)
    m_nn = calcular_metricas(y_test_kda, pred_nn_log)

    print(f"  {'Red Neuronal (PT)':18s} | Test MAE: {m_nn['MAE']:.3f} | RMSE: {m_nn['RMSE']:.3f} | "
          f"R2: {m_nn['R2']:.3f}")

    resultados.append({
        "escenario": nombre_escenario,
        "modelo": "Red Neuronal (PyTorch)",
        "MAE": round(m_nn["MAE"], 4),
        "RMSE": round(m_nn["RMSE"], 4),
        "R2": round(m_nn["R2"], 4),
        "CV5_MAE": "-",
        "CV5_R2": "-",
    })
    predicciones_test["Red Neuronal (PyTorch)"] = m_nn["pred_kda"]

    return resultados, predicciones_test, pipelines_entrenados


# ------------------------------------------------------------------
# Gráficos de evaluación y análisis de errores
# ------------------------------------------------------------------
def guardar_graficos(df_res, df_test, y_test_kda, pred_mejor, pipe_gb_b):
    # 1. Comparación de modelos (MAE y R2) entre Escenario A y B
    fig, ejes = plt.subplots(1, 2, figsize=(13, 4.5))
    sns.barplot(data=df_res, x="modelo", y="MAE", hue="escenario", ax=ejes[0])
    ejes[0].set_title("Error medio absoluto (MAE) — menor es mejor")
    ejes[0].set_xlabel("")
    ejes[0].tick_params(axis="x", rotation=15)

    sns.barplot(data=df_res, x="modelo", y="R2", hue="escenario", ax=ejes[1])
    ejes[1].set_title("Coeficiente R² — mayor es mejor")
    ejes[1].set_xlabel("")
    ejes[1].tick_params(axis="x", rotation=15)

    plt.tight_layout()
    plt.savefig(os.path.join(CARPETA_OUTPUTS, "comparacion_modelos.png"))
    plt.close()

    # 2. Predicción vs Real y residuos del mejor modelo (Escenario B)
    residuos = y_test_kda - pred_mejor
    fig, ejes = plt.subplots(1, 2, figsize=(12, 4.5))
    ejes[0].scatter(y_test_kda, pred_mejor, alpha=0.25, s=12, color="steelblue")
    limite = min(20, max(y_test_kda.max(), pred_mejor.max()))
    ejes[0].plot([0, limite], [0, limite], "r--", label="Predicción perfecta")
    ejes[0].set_xlim(0, limite)
    ejes[0].set_ylim(0, limite)
    ejes[0].set_title("KDA real vs predicho (mejor modelo, Escenario B)")
    ejes[0].set_xlabel("KDA real")
    ejes[0].set_ylabel("KDA predicho")
    ejes[0].legend()

    sns.histplot(residuos, bins=40, kde=True, ax=ejes[1], color="darkorange")
    ejes[1].axvline(0, color="black", linestyle="--")
    ejes[1].set_title("Distribución de residuos (Real - Predicho)")
    ejes[1].set_xlabel("Error en KDA")

    plt.tight_layout()
    plt.savefig(os.path.join(CARPETA_OUTPUTS, "prediccion_vs_real.png"))
    plt.close()

    # 3. Importancia de variables (Gradient Boosting en Escenario B)
    nombres_vars = pipe_gb_b.named_steps["prep"].get_feature_names_out()
    importancias = pipe_gb_b.named_steps["modelo"].feature_importances_
    df_imp = (
        pd.DataFrame({"variable": nombres_vars, "importancia": importancias})
        .sort_values("importancia", ascending=False)
        .head(15)
    )
    # Limpiar prefijos "num__" y "cat__" para que el gráfico se lea mejor
    df_imp["variable"] = df_imp["variable"].str.replace("num__", "").str.replace("cat__", "")

    plt.figure(figsize=(8, 5))
    sns.barplot(data=df_imp, x="importancia", y="variable", color="steelblue")
    plt.title("Top 15 variables más importantes (Gradient Boosting, Escenario B)")
    plt.xlabel("Importancia")
    plt.ylabel("")
    plt.tight_layout()
    plt.savefig(os.path.join(CARPETA_OUTPUTS, "importancia_variables.png"))
    plt.close()

    # 4. Análisis de errores por tier y por rol
    df_err = df_test.copy()
    df_err["error_abs"] = np.abs(y_test_kda - pred_mejor)
    orden_tiers = ["IRON", "BRONZE", "SILVER", "GOLD", "PLATINUM"]

    print("\n--- ANÁLISIS DE ERRORES (mejor modelo, Escenario B) ---")
    print("MAE por tier:")
    print(df_err.groupby("tier")["error_abs"].mean().reindex(orden_tiers).round(3))
    print("\nMAE por rol:")
    print(df_err.groupby("rol")["error_abs"].mean().sort_values(ascending=False).round(3))

    fig, ejes = plt.subplots(1, 2, figsize=(12, 4))
    sns.barplot(data=df_err, x="tier", y="error_abs", order=orden_tiers, ax=ejes[0], color="steelblue")
    ejes[0].set_title("Error medio absoluto (MAE) por tier")
    ejes[0].set_ylabel("MAE en KDA")

    sns.barplot(data=df_err, x="rol", y="error_abs", ax=ejes[1], color="seagreen")
    ejes[1].set_title("Error medio absoluto (MAE) por rol")
    ejes[1].set_ylabel("MAE en KDA")

    plt.tight_layout()
    plt.savefig(os.path.join(CARPETA_OUTPUTS, "errores_por_tier_y_rol.png"))
    plt.close()


def main():
    df = pd.read_csv(RUTA_DATASET)
    print(f"Dataset cargado: {len(df)} filas, {df['match_id'].nunique()} partidas.")

    # División 80 % entrenamiento / 20 % test agrupando por match_id
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEMILLA)
    idx_train, idx_test = next(splitter.split(df, groups=df["match_id"]))
    print(f"Train: {len(idx_train)} filas | Test: {len(idx_test)} filas")

    res_a, _, _ = evaluar_escenario(
        "A. Antes de la partida", df, NUM_PREVIAS, CAT_PREVIAS, idx_train, idx_test
    )
    res_b, preds_b, pipes_b = evaluar_escenario(
        "B. Minuto 10", df, NUM_PREVIAS + NUM_MINUTO_10, CAT_PREVIAS, idx_train, idx_test
    )

    df_res = pd.DataFrame(res_a + res_b)
    ruta_tabla = os.path.join(CARPETA_OUTPUTS, "resultados_modelos.csv")
    df_res.to_csv(ruta_tabla, index=False)
    print(f"\nTabla de resultados guardada en: {ruta_tabla}")

    # Seleccionar el mejor modelo del Escenario B (menor MAE) para los gráficos de detalle
    mejor_b = min(res_b, key=lambda r: r["MAE"])["modelo"]
    print(f"Mejor modelo en Escenario B: {mejor_b}")

    y_test_kda = df["kda"].iloc[idx_test].values
    guardar_graficos(
        df_res,
        df.iloc[idx_test],
        y_test_kda,
        preds_b[mejor_b],
        pipes_b["Gradient Boosting"],
    )
    print("Gráficos guardados en outputs/.")


if __name__ == "__main__":
    main()
