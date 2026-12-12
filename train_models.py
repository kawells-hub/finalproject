
import numpy as np
import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    GridSearchCV
)
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

RANDOM_STATE = 42

# Load the constructed datasets.
X_acoustic = pd.read_pickle("X_acoustic.pkl")
X_trill = pd.read_pickle("X_trill.pkl")
metadata = pd.read_csv("metadata.csv")

X_demographic = metadata[["AGE", "SEX"]]
y = metadata["label"].to_numpy()

assert len(X_acoustic) == len(X_trill) == len(y)

# Use the same speaker indices for every experiment.
train_idx, test_idx = train_test_split(
    np.arange(len(y)),
    test_size=0.2,
    stratify=y,
    random_state=RANDOM_STATE
)

y_train = y[train_idx]
y_test = y[test_idx]

print("===== DATASET SPLIT =====")
print("Training:", np.bincount(y_train))
print("Testing:", np.bincount(y_test))

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)

results = []
predictions = pd.DataFrame({
    "speaker": metadata.iloc[test_idx]["SPEAKER_CODE"].to_numpy(),
    "actual": y_test
})


def evaluate(name, model, X, params=None):
    print(f"\n===== {name} =====", flush=True)

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    if params is not None:
        search = GridSearchCV(
            model,
            params,
            cv=cv,
            scoring="balanced_accuracy",
            n_jobs=2,
            refit=True
        )

        search.fit(X_train, y_train)

        model = search.best_estimator_
        cv_score = search.best_score_
        best_params = search.best_params_

        print("Best parameters:", best_params)
        print("CV balanced accuracy:", cv_score)

    else:
        model.fit(X_train, y_train)
        cv_score = np.nan
        best_params = {}

    y_pred = model.predict(X_test)

    if hasattr(model, "decision_function"):
        y_score = model.decision_function(X_test)
    else:
        y_score = model.predict_proba(X_test)[:, 1]

    tn, fp, fn, tp = confusion_matrix(
        y_test, y_pred, labels=[0, 1]
    ).ravel()

    result = {
        "Model": name,
        "CV Balanced Accuracy": cv_score,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Balanced Accuracy": balanced_accuracy_score(
            y_test, y_pred
        ),
        "Precision": precision_score(
            y_test, y_pred, zero_division=0
        ),
        "Recall": recall_score(y_test, y_pred),
        "Specificity": tn / (tn + fp),
        "F1": f1_score(y_test, y_pred),
        "ROC-AUC": roc_auc_score(y_test, y_score),
        "Average Precision": average_precision_score(
            y_test, y_score
        ),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "Parameters": str(best_params)
    }

    results.append(result)
    predictions[name] = y_pred
    predictions[f"{name} Score"] = y_score

    print(pd.Series(result).to_string())

    # Save intermediate results after each experiment.
    pd.DataFrame(results).to_csv(
        "model_results.csv", index=False
    )
    predictions.to_csv(
        "model_predictions.csv", index=False
    )


def logistic():
    return LogisticRegression(
        class_weight="balanced",
        max_iter=5000,
        random_state=RANDOM_STATE
    )


def svm():
    return SVC(
        kernel="rbf",
        class_weight="balanced",
        random_state=RANDOM_STATE
    )


def speech_pipeline(classifier, use_pca=False):
    steps = [
        ("scaler", StandardScaler())
    ]

    if use_pca:
        steps.append((
            "pca",
            PCA(
                svd_solver="randomized",
                random_state=RANDOM_STATE
            )
        ))

    steps.append(("classifier", classifier))

    return Pipeline(steps)


lr_params = {
    "classifier__C": [0.001, 0.01, 0.1, 1, 10]
}

svm_params = {
    "classifier__C": [0.1, 1, 10, 100],
    "classifier__gamma": ["scale", 0.001, 0.01]
}

lr_pca_params = {
    **lr_params,
    "pca__n_components": [25, 50, 100, 200]
}

svm_pca_params = {
    **svm_params,
    "pca__n_components": [25, 50, 100, 200]
}


# Experiment 0: Majority-class baseline
evaluate(
    "Majority Baseline",
    DummyClassifier(strategy="most_frequent"),
    X_acoustic
)


# Experiment 1: Demographic-only baseline
demographic_preprocessor = ColumnTransformer([
    (
        "age",
        Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]),
        ["AGE"]
    ),
    (
        "sex",
        OneHotEncoder(handle_unknown="ignore"),
        ["SEX"]
    )
])

demographic_model = Pipeline([
    ("preprocessor", demographic_preprocessor),
    ("classifier", logistic())
])

evaluate(
    "Demographic Baseline",
    demographic_model,
    X_demographic,
    lr_params
)


# Experiment 2: Acoustic + Logistic Regression
evaluate(
    "Acoustic LR",
    speech_pipeline(logistic()),
    X_acoustic,
    lr_params
)


# Experiment 3: Acoustic + SVM
evaluate(
    "Acoustic SVM",
    speech_pipeline(svm()),
    X_acoustic,
    svm_params
)


# Experiment 4: TRILL + Logistic Regression
evaluate(
    "TRILL LR",
    speech_pipeline(logistic()),
    X_trill,
    lr_params
)


# Experiment 5: TRILL + SVM
evaluate(
    "TRILL SVM",
    speech_pipeline(svm()),
    X_trill,
    svm_params
)


# Experiment 6: TRILL + PCA + Logistic Regression
evaluate(
    "TRILL PCA LR",
    speech_pipeline(logistic(), use_pca=True),
    X_trill,
    lr_pca_params
)


# Experiment 7: TRILL + PCA + SVM
evaluate(
    "TRILL PCA SVM",
    speech_pipeline(svm(), use_pca=True),
    X_trill,
    svm_pca_params
)


# Final comparison
results_df = pd.DataFrame(results)

print("\n===== FINAL RESULTS =====")

print(
    results_df.drop(columns="Parameters")
    .round(4)
    .to_string(index=False)
)

print("\nResults saved successfully.")
