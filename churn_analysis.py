import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

DATA_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)
LOCAL_DATA_PATH = Path("Telco-Customer-Churn.csv")


def load_data() -> pd.DataFrame:
    if LOCAL_DATA_PATH.exists():
        df = pd.read_csv(LOCAL_DATA_PATH)
    else:
        df = pd.read_csv(DATA_URL)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.drop(columns=["customerID"], errors="ignore")
    df["target"] = (df["Churn"].astype(str).str.strip() == "Yes").astype(int)
    return df.drop(columns=["Churn"])


def build_preprocessor(X_train: pd.DataFrame) -> ColumnTransformer:
    numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in X_train.columns if c not in numeric_cols]

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_cols),
            ("cat", categorical_pipe, categorical_cols),
        ]
    )


def main() -> None:
    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_data()
    X = df.drop(columns=["target"])
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=42),
        "kNN": KNeighborsClassifier(n_neighbors=7),
    }

    rows = []
    cms = {}

    for name, clf in models.items():
        pipe = Pipeline(
            steps=[
                ("prep", build_preprocessor(X_train)),
                ("model", clf),
            ]
        )
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        probs = pipe.predict_proba(X_test)[:, 1]

        rows.append(
            {
                "Model": name,
                "Accuracy": round(accuracy_score(y_test, preds), 4),
                "Precision": round(precision_score(y_test, preds, zero_division=0), 4),
                "Recall": round(recall_score(y_test, preds, zero_division=0), 4),
                "F1": round(f1_score(y_test, preds, zero_division=0), 4),
                "ROC_AUC": round(roc_auc_score(y_test, probs), 4),
            }
        )
        cms[name] = confusion_matrix(y_test, preds)

    results_df = pd.DataFrame(rows).sort_values(by="F1", ascending=False)
    sorted_rows = results_df.to_dict(orient="records")

    results_df.to_csv(out_dir / "model_comparison.csv", index=False)
    (out_dir / "model_comparison.json").write_text(
        json.dumps(sorted_rows, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    md_lines = [
        "| Model | Accuracy | Precision | Recall | F1 | ROC_AUC |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in sorted_rows:
        md_lines.append(
            f"| {r['Model']} | {r['Accuracy']} | {r['Precision']} | "
            f"{r['Recall']} | {r['F1']} | {r['ROC_AUC']} |"
        )
    (out_dir / "model_comparison.md").write_text("\n".join(md_lines), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(9, 5))
    plot_df = results_df.set_index("Model")[
        ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]
    ]
    plot_df.plot(kind="bar", ax=ax)
    ax.set_ylim(0, 1.05)
    ax.set_title("Model Karsilastirma Metrikleri")
    ax.set_ylabel("Skor")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(out_dir / "metrics_comparison.png", dpi=150)
    plt.close()

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, (name, cm) in zip(axes, cms.items()):
        ax.imshow(cm, cmap="Blues")
        ax.set_title(name)
        ax.set_xlabel("Tahmin")
        ax.set_ylabel("Gercek")
        thresh = cm.max() / 2.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                text_color = "white" if cm[i, j] > thresh else "black"
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=text_color)
    plt.tight_layout()
    plt.savefig(out_dir / "confusion_matrices.png", dpi=150)
    plt.close()

    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()
