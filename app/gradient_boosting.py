# Detección de cáncer de mama (WDBC) con Gradient Boosting
# Reproducible y listo para el informe (tiempo de entrenamiento, métricas, gráficos)

import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, GridSearchCV
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, ConfusionMatrixDisplay,
    classification_report
)
from sklearn.pipeline import Pipeline

RANDOM_STATE = 42

def main():
    # 1) Carga del conjunto de datos (scikit-learn contiene la versión "Diagnostic")
    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target, name="target")  # 0 = maligno, 1 = benigno en este dataset

    print("Tamaño del conjunto de datos:", X.shape)
    print("Clases (0=maligno, 1=benigno):", np.bincount(y))

    # 2) División entrenamiento/prueba (estratificada para mantener el equilibrio de clases)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    # 3) Modelo: Gradient Boosting
    # ----------------------------------------------------------------------------
    # El Gradient Boosting es un método de *ensamble* basado en árboles de decisión.
    # Construye el modelo de manera secuencial: cada nuevo árbol trata de corregir
    # los errores (residuos) cometidos por el conjunto de árboles anteriores.
    #
    # La idea es minimizar una función de pérdida (por ejemplo, el error logístico)
    # usando el descenso de gradiente, donde los árboles son los “pasos” del descenso.
    #
    # Ventajas:
    #  - Alto rendimiento en clasificación y regresión.
    #  - Capacidad de capturar relaciones no lineales.
    #  - Control del sobreajuste con learning_rate y n_estimators.
    #
    # Inconvenientes:
    #  - Entrenamiento más lento que los métodos simples.
    #  - Muchos hiperparámetros a ajustar.
    #
    # Complejidad computacional aproximada:
    #  - Entrenamiento: O(M * N * log N), donde
    #       M = número de árboles (n_estimators),
    #       N = número de muestras.
    #    Cada árbol se entrena sobre los residuos del anterior.
    #  - Predicción: O(M * D), donde D es la profundidad media de los árboles.
    # ----------------------------------------------------------------------------
    gb = GradientBoostingClassifier(
        random_state=RANDOM_STATE,
        n_estimators=200,
        learning_rate=0.05,
        max_depth=3,
        subsample=1.0
    )

    model = Pipeline(steps=[
        # No se necesita escalado: los árboles no lo requieren
        ("clf", gb)
    ])

    # 4) Entrenamiento (se mide el tiempo)
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    train_time = time.perf_counter() - t0

    # 5) Evaluación sobre el conjunto de prueba
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, pos_label=1)
    rec = recall_score(y_test, y_pred, pos_label=1)
    f1 = f1_score(y_test, y_pred, pos_label=1)
    roc_auc = roc_auc_score(y_test, y_proba)

    print("\n=== Resultados en Test ===")
    print(f"Tiempo de entrenamiento: {train_time:.3f} s")
    print(f"Exactitud (Accuracy):   {acc:.4f}")
    print(f"Precisión:              {prec:.4f}")
    print(f"Sensibilidad (Recall):  {rec:.4f}")
    print(f"F1-score:               {f1:.4f}")
    print(f"ROC-AUC:                {roc_auc:.4f}")
    print("\nInforme de clasificación:\n")
    print(classification_report(y_test, y_pred, target_names=data.target_names))

    # Matriz de confusión
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=data.target_names)
    disp.plot(values_format="d")
    plt.title("Matriz de confusión - Gradient Boosting (Test)")
    plt.tight_layout()
    plt.show()

    # Curva ROC
    fpr, tpr, thresholds = roc_curve(y_test, y_proba)
    plt.figure()
    plt.plot(fpr, tpr, label=f"GradientBoosting (AUC = {roc_auc:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("Tasa de falsos positivos (FPR)")
    plt.ylabel("Tasa de verdaderos positivos (TPR)")
    plt.title("Curva ROC - Gradient Boosting")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.show()

    # 6) Validación cruzada (promedios + tiempos)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_results = cross_validate(
        model, X, y,
        scoring=["accuracy", "f1", "roc_auc"],
        cv=cv, n_jobs=-1, return_train_score=False
    )

    print("\n=== Validación Cruzada (5-fold) ===")
    for metric in ["test_accuracy", "test_f1", "test_roc_auc", "fit_time", "score_time"]:
        mean = cv_results[metric].mean()
        std = cv_results[metric].std()
        print(f"{metric}: {mean:.4f} ± {std:.4f}")

    # 7) Importancia de las características (features)
    gb_fitted = model.named_steps["clf"]
    importances = pd.Series(gb_fitted.feature_importances_, index=X.columns)
    topk = importances.sort_values(ascending=False).head(15)

    plt.figure()
    topk[::-1].plot(kind="barh")  # orden ascendente para barras horizontales
    plt.xlabel("Importancia")
    plt.title("Top 15 de características más importantes (Gradient Boosting)")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
