# ======================================================================
# SECTION 1 — IMPORTS
# Standard library, third-party ML/data libraries, and Django/DRF imports
# used across all pipeline stages.
# ======================================================================
import os
import time
import pandas as pd
import numpy as np
import uuid
import matplotlib.pyplot as plt
from uuid import uuid4
import joblib
import re
from django.conf import settings
from rest_framework.response import Response
from rest_framework.decorators import api_view
from rest_framework import status
from sklearn.feature_selection import f_classif, chi2, mutual_info_classif
from sklearn.preprocessing import MinMaxScaler,StandardScaler
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from scipy.stats import kruskal
from sklearn.inspection import permutation_importance
import shap
from lime.lime_tabular import LimeTabularExplainer
import dice_ml
from dice_ml import Dice
import logging
import unicodedata
from sklearn.impute import SimpleImputer
from .report_generator import build_workflow_report
from sklearn.base import clone
import matplotlib
matplotlib.use("Agg")
logger = logging.getLogger(__name__)
try:
    import pymrmr
    PYMRMR_AVAILABLE = True
except Exception:
    PYMRMR_AVAILABLE = False
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, roc_auc_score,
    mean_absolute_error, mean_squared_error, max_error
)

from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder , OrdinalEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
import lightgbm as lgb

from .logic import DataProcessor

# Try to import imblearn (SMOTE / ADASYN)
try:
    from imblearn.over_sampling import SMOTE, ADASYN
    IMBLEARN_AVAILABLE = True
except Exception:
    IMBLEARN_AVAILABLE = False




# ======================================================================
# SECTION 2 — GLOBAL SESSION STATE
# ======================================================================
# In-memory store that holds all data and artifacts for the current session.
# All pipeline stages read from and write to `temp_data`.
# Call _reset_after_data_change() whenever the uploaded dataset is modified.
temp_data = {
    "current_df": None,
    "balanced_store": {},
    # NEW: user overrides for feature type (column -> "numerical"|"categorical")
    "feature_type_overrides": {},
    "column_name_map": {},          # safe_name -> original_name
    "reverse_column_name_map": {},  # original_name -> safe_name
    "last_training_report": None,
    "last_training_context": None,
    "last_xai_results": {},
    "last_prediction_details": [],
    "last_optimization_results": None,
    "last_optimization_context": None,
    "last_feature_ranking": None,
    "trained_artifacts": {},
    "column_encoding_mappings": {},
    "workflow_history": [],
}


def _upsert_xai_result(method, entry, unique_fields):
    """
    Store an XAI result in temp_data["last_xai_results"][method] as a list.
    If an existing entry matches on all unique_fields, replace it.
    Otherwise append.  Unique keys:
      PIA/SHAP/LIME Global → ["model_name"]
      LIME Local/DiCE      → ["model_name", "sample_index"]
    """
    store = temp_data.setdefault("last_xai_results", {})
    entries = store.setdefault(method, [])
    for i, existing in enumerate(entries):
        if all(existing.get(f) == entry.get(f) for f in unique_fields):
            entries[i] = entry
            return
    entries.append(entry)


def _add_prediction_session(session):
    """Append a prediction session dict to temp_data['last_prediction_details']."""
    temp_data.setdefault("last_prediction_details", []).append(session)


OPTIMIZATION_CV = 3
OPTIMIZATION_TRIALS_BY_LEVEL = {
    "fast": 15,
    "balanced": 30,
    "deep": 50,
}
# =========================
# MODEL PROFILES
# =========================
# Single source of truth for model behavior:
# - preprocessing requirements
# - default parameters
# - optimization search space (fast / balanced / deep)
# - capability flags (scaling, class_weight, early_stopping)



# ======================================================================
# SECTION 3 — MODEL CONFIGURATION
# ======================================================================
# Defines every supported classifier with three sub-sections:
#   • default_params      — default constructor arguments
#   • needs_scaling       — whether StandardScaler is required
#   • param_space         — hyperparameter search grids (fast/balanced/deep)
# _get_model_by_name() uses these profiles to build fresh model instances.
MODEL_PROFILES = {
    "Logistic Regression": {
        "needs_scaling": True,
        "supports_class_weight": True,
        "supports_early_stopping": False,
        "default_params": {
            "max_iter": 2000,
            "solver": "lbfgs",
            "random_state": 42,
        },
        "param_space": {
            "fast": {
                "classifier__C": [0.1, 1, 10],
                "classifier__penalty": ["l2"],
                "classifier__solver": ["lbfgs"],
            },
            "balanced": {
                "classifier__C": [0.01, 0.1, 1, 10, 100],
                "classifier__penalty": ["l2"],
                "classifier__solver": ["lbfgs"],
                "classifier__class_weight": [None, "balanced"],
            },
            "deep": {
                "classifier__C": [0.001, 0.01, 0.1, 1, 10, 100],
                "classifier__penalty": ["l2"],
                "classifier__solver": ["lbfgs"],
                "classifier__class_weight": [None, "balanced"],
            },
        },
    },

    "SVM": {
        "needs_scaling": True,
        "supports_class_weight": True,
        "supports_early_stopping": False,
        "default_params": {
            "kernel": "rbf",
            "C": 1.0,
            "gamma": "scale",
            "probability": True,
            "random_state": 42,
        },
        "param_space": {
            "fast": {
                "classifier__C": [0.1, 1, 10],
                "classifier__gamma": ["scale", "auto"],
            },
            "balanced": {
                "classifier__C": [0.1, 1, 10, 50],
                "classifier__gamma": ["scale", "auto", 0.01, 0.1],
                "classifier__kernel": ["rbf"],
            },
            "deep": {
                "classifier__C": [0.01, 0.1, 1, 10, 50, 100],
                "classifier__gamma": ["scale", "auto", 0.001, 0.01, 0.1],
                "classifier__kernel": ["rbf"],
            },
        },
    },

    "KNN": {
        "needs_scaling": True,
        "supports_class_weight": False,
        "supports_early_stopping": False,
        "default_params": {
            "n_neighbors": 5,
            "n_jobs": -1,
        },
        "param_space": {
            "fast": {
                "classifier__n_neighbors": [3, 5, 7],
                "classifier__weights": ["uniform", "distance"],
            },
            "balanced": {
                "classifier__n_neighbors": [3, 5, 7, 9, 11, 15],
                "classifier__weights": ["uniform", "distance"],
                "classifier__p": [1, 2],
            },
            "deep": {
                "classifier__n_neighbors": [3, 5, 7, 9, 11, 15, 21],
                "classifier__weights": ["uniform", "distance"],
                "classifier__p": [1, 2],
            },
        },
    },

    "Naive Bayes": {
        "needs_scaling": False,
        "supports_class_weight": False,
        "supports_early_stopping": False,
        "default_params": {},
        "param_space": {
            "fast": {
                "classifier__var_smoothing": [1e-9, 1e-8, 1e-7],
            },
            "balanced": {
                "classifier__var_smoothing": [1e-10, 1e-9, 1e-8, 1e-7, 1e-6],
            },
            "deep": {
                "classifier__var_smoothing": [1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5],
            },
        },
    },

    "Neural Network": {
        "needs_scaling": True,
        "supports_class_weight": False,
        "supports_early_stopping": True,
        "default_params": {
            "hidden_layer_sizes": (100, 50),
            "max_iter": 1000,
            "early_stopping": True,
            "validation_fraction": 0.1,
            "n_iter_no_change": 10,
            "random_state": 42,
        },
        "param_space": {
            "fast": {
                "classifier__hidden_layer_sizes": [(64,), (100,), (100, 50)],
                "classifier__alpha": [0.0001, 0.001],
                "classifier__learning_rate_init": [0.001, 0.005],
            },
            "balanced": {
                "classifier__hidden_layer_sizes": [(64,), (100,), (128,), (100, 50), (128, 64)],
                "classifier__alpha": [0.0001, 0.001, 0.01],
                "classifier__learning_rate_init": [0.0005, 0.001, 0.005],
                "classifier__activation": ["relu", "tanh"],
                "classifier__solver": ["adam"],
            },
            "deep": {
                "classifier__hidden_layer_sizes": [(64,), (100,), (128,), (100, 50), (128, 64), (200, 100)],
                "classifier__alpha": [0.0001, 0.001, 0.01, 0.05],
                "classifier__learning_rate_init": [0.0005, 0.001, 0.003, 0.005, 0.01],
                "classifier__activation": ["relu", "tanh"],
                "classifier__solver": ["adam"],
            },
        },
    },

    "Decision Tree": {
        "needs_scaling": False,
        "supports_class_weight": True,
        "supports_early_stopping": False,
        "default_params": {
            "max_depth": 10,
            "min_samples_split": 5,
            "random_state": 42,
        },
        "param_space": {
            "fast": {
                "classifier__max_depth": [None, 5, 10, 20],
                "classifier__min_samples_split": [2, 5, 10],
            },
            "balanced": {
                "classifier__max_depth": [None, 5, 10, 20, 30],
                "classifier__min_samples_split": [2, 5, 10],
                "classifier__min_samples_leaf": [1, 2, 4],
                "classifier__criterion": ["gini", "entropy"],
                "classifier__class_weight": [None, "balanced"],
            },
            "deep": {
                "classifier__max_depth": [None, 5, 10, 20, 30, 50],
                "classifier__min_samples_split": [2, 5, 10, 15],
                "classifier__min_samples_leaf": [1, 2, 4, 8],
                "classifier__criterion": ["gini", "entropy"],
                "classifier__max_features": [None, "sqrt", "log2"],
                "classifier__class_weight": [None, "balanced"],
            },
        },
    },

    "Random Forest": {
        "needs_scaling": False,
        "supports_class_weight": True,
        "supports_early_stopping": False,
        "default_params": {
            "n_estimators": 200,
            "n_jobs": -1,
            "random_state": 42,
        },
        "param_space": {
            "fast": {
                "classifier__n_estimators": [100, 200],
                "classifier__max_depth": [None, 10, 20],
                "classifier__min_samples_leaf": [1, 2],
            },
            "balanced": {
                "classifier__n_estimators": [150, 250, 400],
                "classifier__max_depth": [None, 10, 20, 30],
                "classifier__min_samples_split": [2, 5, 10],
                "classifier__min_samples_leaf": [1, 2, 4],
                "classifier__max_features": ["sqrt", "log2"],
                "classifier__class_weight": [None, "balanced"],
            },
            "deep": {
                "classifier__n_estimators": [200, 400, 600],
                "classifier__max_depth": [None, 10, 20, 30, 50],
                "classifier__min_samples_split": [2, 5, 10],
                "classifier__min_samples_leaf": [1, 2, 4],
                "classifier__max_features": ["sqrt", "log2", None],
                "classifier__bootstrap": [True],
                "classifier__class_weight": [None, "balanced"],
            },
        },
    },

    "AdaBoost": {
        "needs_scaling": False,
        "supports_class_weight": False,
        "supports_early_stopping": False,
        "default_params": {
            "n_estimators": 100,
            "learning_rate": 1.0,
            "random_state": 42,
        },
        "param_space": {
            "fast": {
                "classifier__n_estimators": [50, 100, 150],
                "classifier__learning_rate": [0.05, 0.1, 0.5, 1.0],
            },
            "balanced": {
                "classifier__n_estimators": [50, 100, 200, 300],
                "classifier__learning_rate": [0.01, 0.05, 0.1, 0.5, 1.0],
            },
            "deep": {
                "classifier__n_estimators": [100, 200, 300, 500],
                "classifier__learning_rate": [0.01, 0.03, 0.05, 0.1, 0.5, 1.0],
            },
        },
    },

    "XGBoost": {
        "needs_scaling": False,
        "supports_class_weight": False,
        "supports_early_stopping": False,
        "default_params": {
            "n_estimators": 200,
            "learning_rate": 0.05,
            "max_depth": 6,
            "eval_metric": "logloss",
            "random_state": 42,
            "n_jobs": -1,
        },
        "param_space": {
            "fast": {
                "classifier__n_estimators": [100, 200],
                "classifier__learning_rate": [0.05, 0.1],
                "classifier__max_depth": [3, 6],
            },
            "balanced": {
                "classifier__n_estimators": [150, 300, 500],
                "classifier__learning_rate": [0.01, 0.03, 0.05, 0.1],
                "classifier__max_depth": [3, 5, 7],
                "classifier__subsample": [0.8, 1.0],
                "classifier__colsample_bytree": [0.8, 1.0],
            },
            "deep": {
                "classifier__n_estimators": [200, 400, 700],
                "classifier__learning_rate": [0.01, 0.03, 0.05, 0.1],
                "classifier__max_depth": [3, 5, 7, 9],
                "classifier__subsample": [0.7, 0.85, 1.0],
                "classifier__colsample_bytree": [0.7, 0.85, 1.0],
                "classifier__gamma": [0, 0.1, 0.3],
                "classifier__reg_alpha": [0, 0.1, 1],
                "classifier__reg_lambda": [1, 3, 5],
            },
        },
    },

    "LightGBM": {
        "needs_scaling": False,
        "supports_class_weight": True,
        "supports_early_stopping": True,
        "default_params": {
            "n_estimators": 200,
            "learning_rate": 0.05,
            "random_state": 42,
            "n_jobs": -1,
            "verbose": -1,
        },
        "param_space": {
            "fast": {
                "classifier__n_estimators": [100, 200],
                "classifier__learning_rate": [0.05, 0.1],
                "classifier__num_leaves": [31, 63],
            },
            "balanced": {
                "classifier__n_estimators": [150, 300, 500],
                "classifier__learning_rate": [0.01, 0.03, 0.05, 0.1],
                "classifier__num_leaves": [31, 63, 127],
                "classifier__max_depth": [-1, 10, 20],
                "classifier__min_child_samples": [10, 20, 50],
                "classifier__class_weight": [None, "balanced"],
            },
            "deep": {
                "classifier__n_estimators": [200, 400, 700],
                "classifier__learning_rate": [0.01, 0.03, 0.05, 0.1],
                "classifier__num_leaves": [31, 63, 127, 255],
                "classifier__max_depth": [-1, 10, 20, 30],
                "classifier__min_child_samples": [10, 20, 50, 100],
                "classifier__subsample": [0.7, 0.85, 1.0],
                "classifier__colsample_bytree": [0.7, 0.85, 1.0],
                "classifier__reg_alpha": [0, 0.1, 1],
                "classifier__reg_lambda": [0, 0.1, 1],
                "classifier__class_weight": [None, "balanced"],
            },
        },
    },

    "CatBoost": {
        "needs_scaling": False,
        "supports_class_weight": True,
        "supports_early_stopping": True,
        "default_params": {
            "iterations": 200,
            "depth": 6,
            "learning_rate": 0.05,
            "verbose": False,
            "random_seed": 42,
        },
        "param_space": {
            "fast": {
                "classifier__iterations": [100, 200],
                "classifier__depth": [4, 6],
                "classifier__learning_rate": [0.05, 0.1],
            },
            "balanced": {
                "classifier__iterations": [150, 300, 500],
                "classifier__depth": [4, 6, 8],
                "classifier__learning_rate": [0.01, 0.03, 0.05, 0.1],
                "classifier__l2_leaf_reg": [3, 5, 7],
            },
            "deep": {
                "classifier__iterations": [200, 400, 700],
                "classifier__depth": [4, 6, 8, 10],
                "classifier__learning_rate": [0.01, 0.03, 0.05, 0.1],
                "classifier__l2_leaf_reg": [1, 3, 5, 7, 9],
                "classifier__bagging_temperature": [0, 0.5, 1],
            },
        },
    },
}


def _get_model_profile(model_name: str) -> dict:
    """Return the profile for a given model, or empty dict if unknown."""
    return MODEL_PROFILES.get(model_name, {})


def _model_needs_scaling(model_name: str) -> bool:
    """Check if a model needs feature scaling."""
    profile = _get_model_profile(model_name)
    return bool(profile.get("needs_scaling", True))

# -----------------------------
# Helpers
# -----------------------------


# ======================================================================
# SECTION 4 — STATE MANAGEMENT HELPERS
# ======================================================================
# Low-level helpers to safely access, validate, and reset the session store.
def _safe_df_from_temp():
    return temp_data.get("current_df")

def _reset_after_data_change():
    """
    Any real modification to data must invalidate all derived artifacts.
    """
    temp_data["balanced_store"] = {}
    temp_data["last_training_context"] = None
    temp_data["last_training_report"] = None
    temp_data["last_xai_results"] = {}
    temp_data["last_prediction_details"] = []
    temp_data["last_optimization_results"] = None
    temp_data["last_optimization_context"] = None
    temp_data["last_feature_ranking"] = None
    temp_data["trained_artifacts"] = {}

def _get_trained_artifact(model_name, target_column=None):
    """
    Retrieve a stored trained artifact for XAI/LIME/DiCE.
    """
    artifact = temp_data.get("trained_artifacts", {}).get(model_name)

    if not artifact:
        raise ValueError(
            f"No trained artifact found for '{model_name}'. "
            "Please train this model before running XAI."
        )

    if target_column and artifact.get("target") != target_column:
        raise ValueError(
            f"Trained artifact for '{model_name}' was built for target "
            f"'{artifact.get('target')}', not '{target_column}'. "
            "Please retrain models with the current target."
        )

    return artifact


def _unwrap_classifier(model):
    """
    Extract the underlying classifier from a sklearn Pipeline.
    """
    if hasattr(model, "named_steps") and "classifier" in model.named_steps:
        return model.named_steps["classifier"]
    return model


def _add_workflow_event(step, action, summary, details=None, before=None, after=None):
    """Append one event to the in-memory workflow history."""
    import datetime
    entry = {
        "step": step,
        "action": action,
        "summary": summary,
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    if details is not None:
        entry["details"] = details
    if before is not None:
        entry["before"] = before
    if after is not None:
        entry["after"] = after
    temp_data.setdefault("workflow_history", []).append(entry)


def _get_workflow_history():
    """Return a copy of the current workflow history list."""
    return list(temp_data.get("workflow_history") or [])


def _reset_workflow_history():
    """Clear all recorded workflow events."""
    temp_data["workflow_history"] = []



# ======================================================================
# SECTION 5 — COLUMN NAME & DISPLAY HELPERS
# ======================================================================
# Utilities for safe column name normalization (Unicode, spaces → underscores)
# and for mapping internal safe names back to the original display names.
def _preview_df(df: pd.DataFrame, limit: int = 1000):
    preview = df.head(limit).copy()
    overrides = temp_data.get("feature_type_overrides") or {}

    for col in preview.columns:
        try:
            final_type = overrides.get(col) or _infer_feature_type(preview, col)
        except Exception:
            final_type = None

        if final_type == "categorical":
            preview[col] = preview[col].apply(_canonical_category_value)

    return (
        preview
        .replace([np.inf, -np.inf], np.nan)
        .fillna("-")
        .astype(str)
        .to_dict(orient="records")
    )

def _make_safe_column_name(name: str) -> str:
    if name is None:
        return "column"

    s = str(name).strip()

    replacements = {
        "İ": "I",
        "I": "I",
        "ı": "i",
        "ğ": "g",
        "Ğ": "G",
        "ü": "u",
        "Ü": "U",
        "ş": "s",
        "Ş": "S",
        "ö": "o",
        "Ö": "O",
        "ç": "c",
        "Ç": "C",
    }
    for src, dst in replacements.items():
        s = s.replace(src, dst)

    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    s = s.lower()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")

    if not s:
        s = "column"

    return s

def _build_safe_column_mapping(columns):
    used = set()
    safe_to_original = {}
    original_to_safe = {}
    safe_names = []

    for col in columns:
        base = _make_safe_column_name(col)
        safe = base
        i = 1
        while safe in used:
            safe = f"{base}_{i}"
            i += 1

        used.add(safe)
        safe_names.append(safe)
        safe_to_original[safe] = col
        original_to_safe[col] = safe

    return safe_names, safe_to_original, original_to_safe


def _display_name(col_name: str) -> str:
    safe_to_original = temp_data.get("column_name_map") or {}
    return safe_to_original.get(col_name, col_name)


def _restore_original_column_names(df: pd.DataFrame) -> pd.DataFrame:
    safe_to_original = temp_data.get("column_name_map") or {}
    return df.rename(columns=safe_to_original)


# ======================================================================
# SECTION 6 — MISSING VALUE & NUMERIC PARSING HELPERS
# ======================================================================
# Normalize missing-like tokens ('-', 'N/A', '?', etc.) and safely parse
# numeric strings across different formats (comma-separated, etc.).
def _normalize_missing_token(v):
    """
    Normalize common missing-like tokens WITHOUT forcing all values to string.
    """
    if pd.isna(v):
        return np.nan

    # keep numeric values as numeric
    if isinstance(v, (int, float, np.integer, np.floating)):
        return v

    s = str(v).strip()
    if s == "":
        return np.nan

    lowered = s.lower()
    if lowered in {"-", "na", "n/a", "null", "none", "?", "unknown"}:
        return np.nan

    return s

def _try_parse_numeric(v):
    """
    Try to parse numeric values safely.
    Returns (success: bool, parsed_value: float|np.nan, reason: str|None)
    """
    if pd.isna(v):
        return True, np.nan, None

    s = _normalize_missing_token(v)

    if pd.isna(s):
        return True, np.nan, None

    # direct conversion first
    direct = pd.to_numeric(pd.Series([s]), errors="coerce").iloc[0]
    if not pd.isna(direct):
        return True, float(direct), None

    # try simple cleanup: remove commas and spaces inside number-like strings
    cleaned = str(s).replace(",", "").strip()
    direct2 = pd.to_numeric(pd.Series([cleaned]), errors="coerce").iloc[0]
    if not pd.isna(direct2):
        return True, float(direct2), None

    return False, np.nan, f"Non-numeric value: {s}"




# ======================================================================
# SECTION 7 — DATA VALIDATION
# ======================================================================
# Per-column diagnostic functions for numerical and categorical features.
# Each column receives a status:
#   green  — ready for the next pipeline step
#   blue   — advisory warnings (possible issues, user decision needed)
#   red    — blocking issue that must be resolved before continuing
# The dataset cannot advance past this step while any column is red.
def _analyze_numeric_column(series: pd.Series):
    """
    Analyze a numerical-designated column and detect invalid non-numeric values.
    Missing-like tokens are treated as missing, not invalid.
    """
    valid_count = 0
    invalid_count = 0
    missing_count = 0
    invalid_examples = []

    normalized_values = []
    invalid_mask = []

    for raw in series:
        success, parsed, reason = _try_parse_numeric(raw)

        if pd.isna(_normalize_missing_token(raw)):
            missing_count += 1
            normalized_values.append(np.nan)
            invalid_mask.append(False)
            continue

        if success:
            valid_count += 1
            normalized_values.append(parsed)
            invalid_mask.append(False)
        else:
            invalid_count += 1
            normalized_values.append(np.nan)
            invalid_mask.append(True)

            if len(invalid_examples) < 5:
                invalid_examples.append(str(raw))

    return {
        "valid_count": int(valid_count),
        "invalid_count": int(invalid_count),
        "missing_count": int(missing_count),
        "invalid_examples": invalid_examples,
        "normalized_series": pd.Series(normalized_values, index=series.index),
        "invalid_mask": pd.Series(invalid_mask, index=series.index),
    }


def _build_numeric_issue_payload(df: pd.DataFrame, col: str):
    overrides = temp_data.get("feature_type_overrides") or {}
    auto_type = _infer_feature_type(df, col)
    selected_type = overrides.get(col, auto_type)

    series = df[col]
    analysis = _analyze_numeric_column(series)

    is_blocking = selected_type == "numerical" and analysis["invalid_count"] > 0

    return {
        "name": col,
        "original_dtype": str(df[col].dtype),
        "auto_type": auto_type,
        "selected_type": selected_type,
        "unique_count": int(df[col].nunique(dropna=True)),
        "missing_count": int(analysis["missing_count"]),
        "valid_count": int(analysis["valid_count"]),
        "invalid_count": int(analysis["invalid_count"]),
        "invalid_examples": analysis["invalid_examples"],
        "is_blocking": bool(is_blocking),
        "blocking_reason": (
            "This numerical column contains non-numeric values."
            if is_blocking else None
        ),
        "available_invalid_actions": (
            [
                "set_invalid_to_missing",
                "replace_invalid_with_mean",
                "replace_invalid_with_median",
                "replace_invalid_with_zero",
                "replace_invalid_with_constant",
            ]
            if selected_type == "numerical" and analysis["invalid_count"] > 0
            else []
        ),
    }





def _get_clean_unique_categories(series: pd.Series):
    """
    Returns normalized unique non-null category values preserving first appearance order.
    Uses _canonical_category_value so 1, 1.0, "1", "1.0" all collapse to "1".
    """
    seen = set()
    values = []

    for raw in series:
        val = _canonical_category_value(raw)
        if pd.isna(val):
            continue
        if val not in seen:
            seen.add(val)
            values.append(val)

    return values
# =========================
# DATA VALIDATION HELPERS
# =========================

def _normalize_category_value(v):
    if pd.isna(v):
        return np.nan
    s = str(v).strip()
    if s == "":
        return np.nan

    lowered = s.lower()
    if lowered in {"-", "na", "n/a", "null", "none", "?", "unknown"}:
        return np.nan

    return s


def _canonical_category_value(v):
    """
    Normalize categorical values for display and comparison only.
    Makes 1, 1.0, "1", and "1.0" all become "1".
    Keeps real text categories as stripped strings.
    Missing-like values become np.nan.
    Use only in categorical display/comparison contexts — never for numerical columns.
    """
    if pd.isna(v):
        return np.nan

    s = str(v).strip()
    if s == "":
        return np.nan

    lowered = s.lower()
    if lowered in {"-", "na", "n/a", "null", "none", "?", "unknown"}:
        return np.nan

    try:
        f = float(s)
        if np.isfinite(f) and f == int(f):
            return str(int(f))
    except Exception:
        pass

    return s





def _looks_like_id_column(series: pd.Series, col_name: str) -> bool:
    non_null = series.dropna()
    if len(non_null) == 0:
        return False

    unique_count = non_null.nunique(dropna=True)
    total_count = len(non_null)

    return unique_count == total_count

def _is_constant_column(series: pd.Series) -> bool:
    non_null = series.dropna()
    return non_null.nunique(dropna=True) <= 1


def _top_value_counts(series: pd.Series, limit=5):
    s = series.dropna().astype(str)
    vc = s.value_counts().head(limit)
    return [{"value": str(k), "count": int(v)} for k, v in vc.items()]


def _safe_num_stat(series: pd.Series, fn_name: str):
    s = pd.to_numeric(series, errors="coerce").dropna()
    if len(s) == 0:
        return None
    if fn_name == "min":
        return float(s.min())
    if fn_name == "max":
        return float(s.max())
    if fn_name == "mean":
        return float(s.mean())
    return None

def _detect_safe_outliers(series: pd.Series):
    """
    Conservative outlier detection for numerical columns.
    Uses IQR rule and only reports outliers when the evidence is clear.
    """
    s = pd.to_numeric(series, errors="coerce").dropna()

    if len(s) < 20:
        return {
            "count": 0,
            "examples": [],
            "lower_bound": None,
            "upper_bound": None,
        }

    q1 = float(s.quantile(0.25))
    q3 = float(s.quantile(0.75))
    iqr = q3 - q1

    if iqr <= 0:
        return {
            "count": 0,
            "examples": [],
            "lower_bound": None,
            "upper_bound": None,
        }

    lower = q1 - 3.0 * iqr
    upper = q3 + 3.0 * iqr

    outliers = s[(s < lower) | (s > upper)]

    # conservative: only report if there are few but clear outliers
    if len(outliers) == 0:
        return {
            "count": 0,
            "examples": [],
            "lower_bound": lower,
            "upper_bound": upper,
        }

    return {
        "count": int(len(outliers)),
        "examples": [float(x) for x in outliers.head(5).tolist()],
        "lower_bound": float(lower),
        "upper_bound": float(upper),
    }
def _detect_safe_outliers_with_rows(series: pd.Series, max_examples=10):
    """
    Conservative outlier detection for numerical columns.
    Returns count, examples with row/sample index, and lower/upper bounds.
    Uses same threshold style as _detect_safe_outliers.
    """
    numeric_series = pd.to_numeric(series, errors="coerce")
    s = numeric_series.dropna()

    if len(s) < 20:
        return {
            "count": 0,
            "examples": [],
            "lower_bound": None,
            "upper_bound": None,
        }

    q1 = float(s.quantile(0.25))
    q3 = float(s.quantile(0.75))
    iqr = q3 - q1

    if iqr <= 0:
        return {
            "count": 0,
            "examples": [],
            "lower_bound": None,
            "upper_bound": None,
        }

    lower = q1 - 3.0 * iqr
    upper = q3 + 3.0 * iqr

    mask = (numeric_series < lower) | (numeric_series > upper)
    mask = mask.fillna(False)

    outlier_rows = []
    for row_index, value in numeric_series[mask].head(max_examples).items():
        outlier_rows.append({
            "row_index": int(row_index) if isinstance(row_index, (int, np.integer)) else str(row_index),
            "sample": int(row_index) if isinstance(row_index, (int, np.integer)) else str(row_index),
            "value": None if pd.isna(value) else float(value),
            "reason": "below_lower_bound" if value < lower else "above_upper_bound",
        })

    return {
        "count": int(mask.sum()),
        "examples": outlier_rows,
        "lower_bound": float(lower),
        "upper_bound": float(upper),
    }
def _get_outlier_mask(series: pd.Series):
    """
    Return boolean mask of outliers using the same conservative IQR rule.
    """
    numeric_series = pd.to_numeric(series, errors="coerce")
    clean = numeric_series.dropna()

    if len(clean) < 12:
        return pd.Series([False] * len(series), index=series.index), None, None

    q1 = float(clean.quantile(0.25))
    q3 = float(clean.quantile(0.75))
    iqr = q3 - q1

    if iqr <= 0:
        return pd.Series([False] * len(series), index=series.index), None, None

    lower = q1 - 3.0 * iqr
    upper = q3 + 3.0 * iqr

    mask = (numeric_series < lower) | (numeric_series > upper)
    mask = mask.fillna(False)

    return mask, lower, upper

def _can_convert_numeric_to_categorical(df: pd.DataFrame, col: str) -> bool:
    """
    User may override a numerical feature to categorical. Target selection remains
    restricted elsewhere to categorical columns with 2-15 labels.
    """
    s = pd.to_numeric(df[col], errors="coerce")
    non_null = s.dropna()

    if len(non_null) == 0:
        return False

    unique_count = int(non_null.nunique())
    return unique_count >= 2

def _is_passthrough_safe_categorical(series: pd.Series):
    """
    Categorical is safe for passthrough only if every non-missing value
    can be converted to numeric successfully.
    """
    s = series.dropna()

    if len(s) == 0:
        return False, {
            "valid_numeric_like_count": 0,
            "invalid_numeric_like_count": 0,
            "invalid_examples": [],
        }

    converted = pd.to_numeric(s, errors="coerce")
    invalid_mask = converted.isna()

    return (invalid_mask.sum() == 0), {
        "valid_numeric_like_count": int((~invalid_mask).sum()),
        "invalid_numeric_like_count": int(invalid_mask.sum()),
        "invalid_examples": s[invalid_mask].astype(str).head(5).tolist(),
    }

def _build_numeric_validation_diagnostic(df: pd.DataFrame, col: str):
    overrides = temp_data.get("feature_type_overrides") or {}
    auto_type = _infer_feature_type(df, col)
    selected_type = overrides.get(col, auto_type)
    series = df[col]
    display_name = _display_name(col)
    analysis = _analyze_numeric_column(series)
    outlier_info = _detect_safe_outliers_with_rows(series)

    warnings = []
    actions = []
    recommendation = "Ready."
    status = "green"
    is_blocking = False
    blocking_reason = None

    total_rows = max(len(series), 1)
    missing_ratio = float(analysis["missing_count"]) / float(total_rows)
    unique_count = int(pd.to_numeric(series, errors="coerce").nunique(dropna=True))

    # 1) blocking: invalid numeric values
    if analysis["invalid_count"] > 0:
        warnings.append("This numerical column contains values that cannot be converted to numbers.")
        actions.extend([
            "set_invalid_to_missing",
            "replace_invalid_with_mean",
            "replace_invalid_with_median",
            "replace_invalid_with_zero",
            "replace_invalid_with_constant",
            "drop",
        ])
        status = "red"
        is_blocking = True
        blocking_reason = "Numerical column contains non-numeric values."
        recommendation = "Fix invalid values or drop the column before continuing."

    # 2) blocking: high missing ratio
    if missing_ratio >= 0.60:
        warnings.append("This column has 60% or more missing values.")
        actions = sorted(list(set(actions + ["drop"])))
        status = "red"
        is_blocking = True
        blocking_reason = "This column has too many missing values."
        recommendation = "Drop this column before continuing."

    # 3) blue: constant
    if _is_constant_column(series):
        warnings.append("This column has the same value in all rows.")
        actions.append("drop")
        if not is_blocking:
            status = "blue"
            recommendation = "Consider dropping this constant column."

    # 4) blue: ID-like
    if _looks_like_id_column(series, col):
        warnings.append("This column appears to be identifier-like.")
        actions.append("drop")
        if not is_blocking:
            status = "blue"
            recommendation = (
                "This may be an ID-like column. You may drop it, "
                "but keep it if you know it contains meaningful information."
            )

    # 5) blue: low-unique numeric forced to numerical
    if unique_count <= 5:
        warnings.append("This numerical column has few unique values and may actually represent categories.")
        if not is_blocking and status == "green":
            status = "blue"
            recommendation = "Consider changing this column to categorical."

    # 6) blue: outliers
    if outlier_info["count"] > 0:
        warnings.append("Potential outliers were detected in this numerical column.")
        actions.extend([
            "set_outliers_to_missing",
            "replace_outliers_with_mean",
            "replace_outliers_with_median",
            "replace_outliers_with_constant",
            "keep_as_is",
        ])
        if not is_blocking and status == "green":
            status = "blue"
            recommendation = "Review the detected outliers. You may keep them, replace them, or mark them as missing."

    return {
        "name": col,
        "kind": "numerical",
        "original_dtype": str(series.dtype),
        "auto_type": auto_type,
        "selected_type": selected_type,
        "unique_count": unique_count,
        "missing_count": int(analysis["missing_count"]),
        "missing_ratio": missing_ratio,
        "valid_count": int(analysis["valid_count"]),
        "invalid_count": int(analysis["invalid_count"]),
        "invalid_examples": analysis["invalid_examples"],
        "sample_values": [str(x) for x in series.dropna().astype(str).head(5).tolist()],
        "stats": {
            "min": _safe_num_stat(series, "min"),
            "max": _safe_num_stat(series, "max"),
            "mean": _safe_num_stat(series, "mean"),
        },
        "top_values": _top_value_counts(series, limit=5),
        "warnings": warnings,
        "actions": sorted(list(set(actions))),
        "status": status,
        "is_blocking": is_blocking,
        "blocking_reason": blocking_reason,
        "recommendation": recommendation,
        
        "display_name": display_name,

        # frontend helpers
        "allow_change_to_categorical": bool(_can_convert_numeric_to_categorical(df, col)),
        "change_to_categorical_reason": (
            None if _can_convert_numeric_to_categorical(df, col)
            else "Categorical treatment needs at least 2 unique values."
        ),

        # outlier details
        "outlier_count": int(outlier_info["count"]),
        "outlier_examples": [x["value"] for x in outlier_info["examples"]],
        "outlier_rows": outlier_info["examples"],
        "outlier_lower_bound": outlier_info["lower_bound"],
        "outlier_upper_bound": outlier_info["upper_bound"],

        "can_convert_to_numeric": False,
        "can_binary_encode": False,
        "categories": [],
    }


def _build_categorical_validation_diagnostic(df: pd.DataFrame, col: str):
    overrides = temp_data.get("feature_type_overrides") or {}
    auto_type = _infer_feature_type(df, col)
    selected_type = overrides.get(col, auto_type)
    series = df[col].apply(_normalize_category_value)
    display_name = _display_name(col)

    non_null = series.dropna()
    unique_values = _get_clean_unique_categories(series)
    unique_count = len(unique_values)
    missing_count = int(series.isna().sum())
    missing_ratio = float(missing_count) / max(len(series), 1)

    non_null_count = int(non_null.shape[0])
    unique_ratio = unique_count / max(non_null_count, 1)

    can_encode_text = unique_count >= 2

    warnings = []
    actions = []
    recommendation = "Ready."
    status = "green"
    is_blocking = False
    blocking_reason = None

    # all-missing => red
    if non_null.shape[0] == 0:
        warnings.append("This column is entirely missing.")
        actions.append("drop")
        status = "red"
        is_blocking = True
        blocking_reason = "All values in this column are missing."
        recommendation = "Drop this column before continuing."

    # high missing ratio => red
    if missing_ratio >= 0.60 and not is_blocking:
        warnings.append("This column has 60% or more missing values.")
        actions.append("drop")
        status = "red"
        is_blocking = True
        blocking_reason = "This column has too many missing values."
        recommendation = "Drop this column before continuing."

    # blue: constant
    if _is_constant_column(series):
        warnings.append("This column has the same value in all rows.")
        actions.append("drop")
        if not is_blocking:
            status = "blue"
            recommendation = "Consider dropping this constant column."

    # blue: id-like
    if _looks_like_id_column(series, col):
        warnings.append("This column appears to be identifier-like.")
        actions.append("drop")
        if not is_blocking:
            status = "blue"
            recommendation = (
                "This may be an ID-like column. You may drop it, "
                "but keep it if you know it contains meaningful information."
            )

    # raw categorical text rule
    passthrough_safe, passthrough_info = _is_passthrough_safe_categorical(series)

    if non_null.shape[0] > 0 and not passthrough_safe:
        # text/raw categorical that is not safe
        if can_encode_text:
            warnings.append("This categorical column contains raw text values and must be encoded before continuing.")
            if unique_count > 15:
                warnings.append("This column has many unique categories. Encoding it may make the model harder to interpret.")
            actions.extend(["convert_to_numeric", "drop"])
            status = "red"
            is_blocking = True
            blocking_reason = "Raw categorical text must be encoded before training."
            recommendation = "Convert this column to numeric categories or drop it."
        else:
            warnings.append("This categorical column contains too many raw text categories to encode safely in this workflow.")
            actions.append("drop")
            status = "red"
            is_blocking = True
            blocking_reason = "Too many raw text categories to encode safely."
            recommendation = "Drop this column before continuing."

    # already numeric-coded categorical => green unless another non-blocking warning exists
    if passthrough_safe and non_null.shape[0] > 0 and status == "green":
        recommendation = "Ready for downstream steps."

    return {
        "name": col,
        "kind": "categorical",
        "original_dtype": str(df[col].dtype),
        "auto_type": auto_type,
        "selected_type": selected_type,
        "unique_count": int(df[col].nunique(dropna=True)),
        "missing_count": missing_count,
        "missing_ratio": missing_ratio,
        "valid_count": int(non_null.shape[0]),
        "invalid_count": 0,
        "invalid_examples": [],
        "sample_values": [str(x) for x in df[col].dropna().astype(str).head(5).tolist()],
        "stats": None,
        "top_values": _top_value_counts(series, limit=5),
        "warnings": sorted(list(set(warnings))),
        "actions": sorted(list(set(actions))),
        "status": status,
        "is_blocking": is_blocking,
        "blocking_reason": blocking_reason,
        "recommendation": recommendation,
        "can_convert_to_numeric": bool(can_encode_text and not passthrough_safe),
        "can_binary_encode": bool((unique_count >= 3) and can_encode_text and not passthrough_safe),
        "unique_ratio": float(unique_ratio),
        "categories": [str(v) for v in unique_values[:10]],
        
        "display_name": display_name,

        "passthrough_safe": bool(passthrough_safe),
        "passthrough_numeric_like_valid_count": passthrough_info["valid_numeric_like_count"],
        "passthrough_numeric_like_invalid_count": passthrough_info["invalid_numeric_like_count"],
        "passthrough_invalid_examples": passthrough_info["invalid_examples"],
    }

def _build_feature_validation_diagnostic(df: pd.DataFrame, col: str):
    overrides = temp_data.get("feature_type_overrides") or {}
    auto_type = _infer_feature_type(df, col)
    selected_type = overrides.get(col, auto_type)

    if selected_type == "numerical":
        return _build_numeric_validation_diagnostic(df, col)

    return _build_categorical_validation_diagnostic(df, col)


def _build_validation_summary(df: pd.DataFrame, diagnostics):
    total = len(diagnostics)
    green = sum(1 for d in diagnostics if d["status"] == "green")
    blue = sum(1 for d in diagnostics if d["status"] == "blue")
    red = sum(1 for d in diagnostics if d["status"] == "red")
    blocking = [
        {
            "name": d["name"],  # internal safe name (used for processing)
            "display_name": d.get("display_name", d["name"])  # human-readable name (used for display)
        }
        for d in diagnostics if d["is_blocking"]
    ]
    # Determine dataset status
    if red > 0:
        status = "Blocked"
    elif blue > 0:
        status = "Ready with suggestions"
    else:
        status = "Fully ready"
        
    return {
        "row_count": int(len(df)),
        "total_features": total,
        "green_features": green,
        "blue_features": blue,
        "red_features": red,
        "blocking_columns_count": len(blocking),
        "blocking_columns": blocking,
        "status": status,
        "is_ready": len(blocking) == 0,
    }


def _validate_dataset_gate(diagnostics):
    blocking = [d for d in diagnostics if d["is_blocking"]]
    return {
        "can_continue": len(blocking) == 0,
        "blocking_columns_count": len(blocking),
        "blocking_columns": [
            {
                "name": d["name"],
                "display_name": d.get("display_name", d["name"]),
                "reason": d["blocking_reason"],
                "status": d["status"],
            }
            for d in blocking
        ],
    }



# ======================================================================
# SECTION 8 — FEATURE TYPE HANDLING
# ======================================================================
# Auto-detection and user-override logic for numerical vs. categorical types.
# Drives preprocessing, encoding choices, and training pipeline construction.
def _ensure_numeric_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Safely convert all dataframe values to numeric.
    Non-convertible values become NaN, then filled with 0.
    """
    clean_df = df.copy()
    clean_df = clean_df.apply(pd.to_numeric, errors="coerce")
    clean_df = clean_df.replace([np.inf, -np.inf], np.nan).fillna(0)
    return clean_df

def _safe_scalar(value):
    """
    Convert any scalar / 1-element array / bracketed numeric string to float safely.
    """
    if isinstance(value, str):
        value = value.strip().strip("[]")

    arr = np.asarray(value)

    if arr.size == 0:
        return 0.0

    return float(arr.reshape(-1)[0])

def _infer_feature_type(df: pd.DataFrame, col: str) -> str:
    """
    Auto detect with a safer rule:
    - numeric dtype with many unique values => numerical
    - numeric dtype with very few uniques (e.g., 0/1/2 codes) => categorical
    - otherwise categorical
    """
    s = df[col]
    if pd.api.types.is_numeric_dtype(s):
        nun = int(s.nunique(dropna=True))
        return "numerical" if nun > 5 else "categorical"
    return "categorical"


def _columns_info(df: pd.DataFrame):
    overrides = temp_data.get("feature_type_overrides") or {}
    cols = []

    for col in df.columns:
        auto_type = _infer_feature_type(df, col)
        final_type = overrides.get(col, auto_type)
        unique_count = int(df[col].nunique(dropna=True))
        null_count = int(df[col].isnull().sum())
        is_target_candidate = (
            final_type == "categorical"
            and 2 <= unique_count <= 15
            and null_count == 0
        )

        original_dtype = str(df[col].dtype)
        is_numeric_dtype = pd.api.types.is_numeric_dtype(df[col])

        allow_numerical = True
        allow_categorical = True
        numerical_reason = None
        categorical_reason = None
        type_warning = None

        # In Step 3, categorical columns are already numeric-coded from Step 2
        # so categorical -> numerical is always allowed.
        allow_numerical = True
        numerical_reason = None

        if is_numeric_dtype:
            if unique_count < 2:
                allow_categorical = False
                categorical_reason = "Categorical treatment needs at least 2 unique values."
            elif final_type == "categorical" and unique_count > 50:
                type_warning = "Many unique values; categorical treatment may reduce interpretability."
        display_name = _display_name(col)
        cols.append({
            "name": col,
            "type": final_type,
            "auto_type": auto_type,
            "original_dtype": original_dtype,
            "null_count": null_count,
            "unique_count": unique_count,
            "is_target_candidate": is_target_candidate,
            "display_name": display_name,
            
            "allow_numerical": allow_numerical,
            "allow_categorical": allow_categorical,
            "numerical_reason": numerical_reason,
            "categorical_reason": categorical_reason,
            "type_warning": type_warning,
        })

    return cols

def _get_feature_types(df: pd.DataFrame, target_column: str):
    """
    Returns (num_cols, cat_cols) based on overrides + auto-detect,
    excluding target column.
    """
    overrides = temp_data.get("feature_type_overrides") or {}
    num_cols, cat_cols = [], []

    for c in df.columns:
        if c == target_column:
            continue
        t = overrides.get(c)
        if t is None:
            t = _infer_feature_type(df, c)

        if t == "numerical":
            num_cols.append(c)
        else:
            cat_cols.append(c)

    return num_cols, cat_cols




# ======================================================================
# SECTION 9 — PREDICTION DATA PREPARATION
# ======================================================================
# Schema building, input validation, and column alignment for new data
# submitted to a trained model for prediction.
def _build_raw_feature_schema(X_raw: pd.DataFrame, num_cols=None, cat_cols=None):
    """
    Build schema for raw input features used by prediction/manual form.
    This schema is based on the final feature types used during training.
    """
    num_set = set(num_cols or [])
    cat_set = set(cat_cols or [])

    schema = {}

    for col in X_raw.columns:
        s = X_raw[col]

        if col in num_set:
            numeric_s = pd.to_numeric(s, errors="coerce")
            clean = numeric_s.dropna()

            schema[col] = {
                "name": col,
                "display_name": _display_name(col),
                "type": "numerical",
                "dtype": str(s.dtype),
                "missing_count": int(s.isna().sum()),
                "unique_count": int(s.nunique(dropna=True)),
                "min": None if clean.empty else float(clean.min()),
                "max": None if clean.empty else float(clean.max()),
                "mean": None if clean.empty else float(clean.mean()),
                "unique_values": None,
            }

        else:
            values = (
                s.dropna()
                .apply(_canonical_category_value)
                .dropna()
                .drop_duplicates()
                .head(200)
                .tolist()
            )

            schema[col] = {
                "name": col,
                "display_name": _display_name(col),
                "type": "categorical",
                "dtype": str(s.dtype),
                "missing_count": int(s.isna().sum()),
                "unique_count": int(s.nunique(dropna=True)),
                "min": None,
                "max": None,
                "mean": None,
                "unique_values": values,
            }

    return schema


def _canonical_prediction_category_value(v):
    """
    Normalise a categorical value to a canonical string so that
    0, 0.0, "0", and "0.0" all map to "0" (and likewise for other
    integer-valued floats).  Non-integer floats and plain strings are
    returned stripped.  NaN / None is returned as np.nan.
    Delegates to _canonical_category_value for a single consistent implementation.
    """
    return _canonical_category_value(v)


def _compact_list_str(values, limit=7):
    """Return a compact string representation of a sorted list.
    If the list has more than limit+1 items, show first `limit` values,
    '...', then the last value to keep the message readable.
    """
    lst = sorted(str(v) for v in values)
    if len(lst) <= limit + 1:
        return "[" + ", ".join(lst) + "]"
    preview = lst[:limit] + ["..."] + [lst[-1]]
    return "[" + ", ".join(preview) + "]"


def _prepare_prediction_dataframe(input_df: pd.DataFrame, artifact: dict):
    """
    Validate and prepare new raw data for prediction.

    Strategy (preserves training-time dtypes for OrdinalEncoder compatibility):
    - Normalize incoming column names to training safe names.
    - Drop target column if present.
    - Ignore extra columns with warning.
    - Block missing required columns.
    - Numerical: parse to numeric, block invalid values.
    - Categorical with saved encoding mapping: map original labels → numeric.
    - Categorical without mapping: validate values against training set,
      DO NOT touch the dtype — let OrdinalEncoder handle it as it did in training.
    """
    if input_df is None or input_df.empty:
        raise ValueError("Prediction data is empty.")

    df = input_df.copy()

    target_col = artifact.get("target")
    schema = artifact.get("raw_feature_schema") or {}
    column_mappings = artifact.get("column_encoding_mappings") or {}

    if not schema:
        raise ValueError(
            "This trained model does not contain raw_feature_schema. "
            "Please retrain the model."
        )

    warnings = []

    # =====================================================
    # 0) Normalize incoming column names to training safe names.
    # 
    # CRITICAL: We use the saved reverse_column_name_map from upload time
    # because _make_safe_column_name() alone can produce collisions when two
    # columns differ only by stripped characters (e.g. "Neu" vs "Neu%").
    # The upload-time map preserves the exact deduplication numbering.
    # =====================================================
    required_cols_for_mapping = set(schema.keys())
    if target_col:
        required_cols_for_mapping.add(target_col)

    # Saved mappings from upload time (these have the correct dedup numbering)
    saved_original_to_safe = temp_data.get("reverse_column_name_map") or {}

    # Build a normalized lookup: stripped-original → safe
    # This handles minor whitespace differences in uploaded headers.
    normalized_original_to_safe = {}
    for orig, safe in saved_original_to_safe.items():
        key = str(orig).strip()
        normalized_original_to_safe[key] = safe

    # Track which safe names have already been claimed so we don't reassign them
    claimed_safe_names = set()
    rename_map = {}
    unmatched_incoming = []

    for incoming_col in df.columns:
        incoming_str = str(incoming_col).strip()

        # A) Exact safe-name match (already normalized input)
        if (
            incoming_str in required_cols_for_mapping
            and incoming_str not in claimed_safe_names
        ):
            rename_map[incoming_col] = incoming_str
            claimed_safe_names.add(incoming_str)
            continue

        # B) Use the SAVED original → safe map (preserves dedup like _1, _2...)
        if incoming_str in normalized_original_to_safe:
            safe = normalized_original_to_safe[incoming_str]
            if safe in required_cols_for_mapping and safe not in claimed_safe_names:
                rename_map[incoming_col] = safe
                claimed_safe_names.add(safe)
                continue

        # C) Display-name match (alternative path through _display_name)
        matched = False
        for safe_col in required_cols_for_mapping:
            if safe_col in claimed_safe_names:
                continue
            if incoming_str == _display_name(safe_col):
                rename_map[incoming_col] = safe_col
                claimed_safe_names.add(safe_col)
                matched = True
                break
        if matched:
            continue

        # D) Fallback: regenerate safe name (only safe for non-duplicated columns)
        safe_name = _make_safe_column_name(incoming_str)
        if safe_name in required_cols_for_mapping and safe_name not in claimed_safe_names:
            rename_map[incoming_col] = safe_name
            claimed_safe_names.add(safe_name)
            continue

        # Could not match this column
        unmatched_incoming.append(incoming_str)

    df = df.rename(columns=rename_map)

    required_cols = list(schema.keys())

    # 1) Drop target column if exists
    if target_col in df.columns:
        df = df.drop(columns=[target_col])
        warnings.append(
            f"Target column '{_display_name(target_col)}' was found and removed before prediction."
        )

    incoming_cols = set(df.columns)
    required_set = set(required_cols)

    missing_cols = sorted(list(required_set - incoming_cols))
    extra_cols = sorted(list(incoming_cols - required_set))

    # 2) Missing required columns => block
    if missing_cols:
        missing_display = [_display_name(c) for c in missing_cols]
        raise ValueError(
            "Missing required columns: " + ", ".join(missing_display)
        )

    # 3) Extra columns => ignore
    if extra_cols:
        df = df.drop(columns=extra_cols)
        extra_display = [_display_name(c) for c in extra_cols]
        warnings.append(
            "Extra columns were ignored: " + ", ".join(extra_display)
        )

    # 4) Reorder columns exactly like training raw schema
    df = df[required_cols]

    # Common missing-like tokens
    missing_tokens = {"", "-", "na", "n/a", "null", "none", "?", "unknown"}

    # 5) Validate and prepare each column
    for col, info in schema.items():
        col_type = info.get("type")
        col_display = info.get("display_name") or _display_name(col)

        # Detect missing-like values
        missing_mask = (
            df[col].isna()
            | df[col].astype(str).str.strip().str.lower().isin(missing_tokens)
        )
        missing_rows = df.index[missing_mask].tolist()

        # Convert missing-like values to real NaN
        df.loc[missing_mask, col] = np.nan

        # =====================================================
        # CASE A: Column has saved encoding mapping
        # (e.g. user mapped A,b,c -> 0 and d,s,r -> 1 in validation step)
        # =====================================================
        if col in column_mappings:
            mapping_payload = column_mappings[col]
            encoding = mapping_payload.get("encoding") or {}

            # Build canonical lookup for robust matching (handles "1" vs 1 vs 1.0)
            canonical_to_original_key = {}
            for k in encoding.keys():
                if pd.isna(k):
                    continue
                canonical_to_original_key[_canonical_prediction_category_value(k)] = k

            if missing_rows:
                warnings.append(
                    f"Column '{col_display}' has missing value(s) in row(s): {missing_rows}. "
                    "They will be handled by the saved preprocessing pipeline."
                )

            incoming_canonical = set(
                _canonical_prediction_category_value(v)
                for v in df[col].dropna()
            )

            unseen = sorted([
                v for v in incoming_canonical
                if v not in canonical_to_original_key
            ])

            if unseen:
                raise ValueError(
                    f"Column '{col_display}' contains unseen encoded categorical value(s): {unseen}. "
                    f"Allowed values are: {sorted(list(canonical_to_original_key.keys()))}"
                )

            # Map original labels -> encoded numeric values via canonical lookup
            df[col] = df[col].apply(
                lambda x: np.nan if pd.isna(x)
                else encoding.get(
                    canonical_to_original_key.get(
                        _canonical_prediction_category_value(x)
                    )
                )
            )
            df[col] = pd.to_numeric(df[col], errors="coerce")
            continue

        # =====================================================
        # CASE B: Numerical column
        # =====================================================
        if col_type == "numerical":
            if missing_rows:
                warnings.append(
                    f"Column '{col_display}' has missing numerical value(s) in row(s): {missing_rows}. "
                    "They will be imputed using the training median."
                )

            numeric_series = pd.to_numeric(df[col], errors="coerce")

            # invalid = became NaN but was not originally missing
            invalid_mask = numeric_series.isna() & (~missing_mask)
            invalid_rows = df.index[invalid_mask].tolist()

            if invalid_rows:
                raise ValueError(
                    f"Column '{col_display}' contains non-numeric value(s) in row(s): {invalid_rows}. "
                    "Please enter valid numbers."
                )

            df[col] = numeric_series

            # Optional range warning (not blocking)
            min_v = info.get("min")
            max_v = info.get("max")

            if min_v is not None and max_v is not None:
                clean_numeric = numeric_series.dropna()
                out_of_range_mask = (
                    (clean_numeric < float(min_v)) |
                    (clean_numeric > float(max_v))
                )

                if int(out_of_range_mask.sum()) > 0:
                    warnings.append(
                        f"Column '{col_display}' has {int(out_of_range_mask.sum())} value(s) outside "
                        f"the training range [{min_v}, {max_v}]. Prediction may be less reliable."
                    )

        # =====================================================
        # CASE C: Categorical column (no saved encoding)
        # CRITICAL: do NOT transform values — only validate them.
        # OrdinalEncoder was fitted on the raw dtype during training,
        # so we must give it the same dtype here.
        # =====================================================
        else:
            if missing_rows:
                warnings.append(
                    f"Column '{col_display}' has missing categorical value(s) in row(s): {missing_rows}. "
                    "They will be imputed using the most frequent training category."
                )

            # Use canonical comparison ONLY for validation (handles "1"/1/1.0 mismatch).
            # Build canonical → original-training-value lookup.
            training_values = info.get("unique_values") or []
            canonical_to_original = {}
            for v in training_values:
                if pd.isna(v):
                    continue
                canonical_to_original[_canonical_prediction_category_value(v)] = v

            incoming_canonical = set(
                _canonical_prediction_category_value(v)
                for v in df[col].dropna()
            )

            unseen = sorted([
                v for v in incoming_canonical
                if v not in canonical_to_original
            ])

            if unseen:
                raise ValueError(
                    f"Column '{col_display}' contains unseen categorical value(s): {unseen}. "
                    f"Allowed values are: {sorted(list(canonical_to_original.keys()))}"
                )

            # Map incoming values back to the EXACT original training value/dtype
            # so OrdinalEncoder sees what it was fitted on.
            df[col] = df[col].apply(
                lambda x: np.nan if pd.isna(x)
                else canonical_to_original.get(
                    _canonical_prediction_category_value(x), x
                )
            )

    return df, warnings

def _predict_with_artifact(artifact: dict, raw_df: pd.DataFrame):
    """
    Apply saved preprocessing + selected features + trained model.
    Returns human-readable predictions.
    """
    preprocess = artifact.get("preprocess")
    model = artifact.get("model")
    selected_features = artifact.get("selected_features")
    class_names = artifact.get("class_names") or []
    target_mapping = artifact.get("target_mapping")

    if preprocess is None or model is None:
        raise ValueError("Invalid trained artifact. Missing model or preprocessing pipeline.")

    # Same preprocessing fitted during training
    X_proc = preprocess.transform(raw_df)

    try:
        proc_names = list(preprocess.get_feature_names_out())
    except Exception:
        proc_names = [f"Feature_{i}" for i in range(X_proc.shape[1])]

    X_proc = pd.DataFrame(X_proc, columns=proc_names).astype(float)

    # Same feature selection used in training
    if selected_features:
        keep_cols = [c for c in selected_features if c in X_proc.columns]

        if not keep_cols:
            raise ValueError(
                "Selected features are not available after preprocessing. "
                "Please check the trained artifact."
            )

        X_proc = X_proc[keep_cols]

    preds = model.predict(X_proc)

    proba = None
    if hasattr(model, "predict_proba"):
        try:
            proba = model.predict_proba(X_proc)
        except Exception:
            proba = None

    rows = []

    for i, pred in enumerate(preds):
        try:
            pred_int = int(pred)
        except Exception:
            pred_int = pred

        pred_key = str(pred_int)

        readable = None
        group_meaning = None

        # 1) Use target_mapping if exists
        if target_mapping:
            human = target_mapping.get("human_readable") or {}

            if pred_key in human:
                values = human[pred_key]
                group_meaning = values
                readable = ", ".join(values) if isinstance(values, list) else str(values)

        # 2) Fallback to class_names
        if readable is None:
            try:
                readable = str(class_names[int(pred_int)])
            except Exception:
                readable = str(pred)

        probabilities = None
        confidence = None

        if proba is not None:
            probabilities = {}

            for class_idx, p in enumerate(proba[i]):
                class_key = str(class_idx)
                class_label = None

                # Use target_mapping for probability labels too
                if target_mapping:
                    human = target_mapping.get("human_readable") or {}

                    if class_key in human:
                        vals = human[class_key]
                        class_label = ", ".join(vals) if isinstance(vals, list) else str(vals)

                if class_label is None:
                    try:
                        class_label = str(class_names[class_idx])
                    except Exception:
                        class_label = str(class_idx)

                probabilities[class_label] = round(float(p), 6)

            confidence = round(float(np.max(proba[i])), 6)

        rows.append({
            "row_index": int(i),
            "predicted_encoded": pred_key,
            "predicted_label": readable,
            "group_meaning": group_meaning,
            "confidence": confidence,
            "probabilities": probabilities,
        })

    return rows

def _get_target_mapping(target_column: str):
    """
    Return saved encoding/grouping mapping for target column, if it exists.
    Used to make predictions human-readable.
    """
    mappings = temp_data.get("column_encoding_mappings") or {}
    return mappings.get(target_column)



# ======================================================================
# SECTION 10 — PREPROCESSING PIPELINE
# ======================================================================
# Builds sklearn ColumnTransformer pipelines (imputation + optional scaling +
# ordinal encoding) tailored to the selected model and feature types.
def _build_preprocess_pipeline(df, target_column, model_name=None):
    num_cols, cat_cols = _get_feature_types(df, target_column)

    profile = _get_model_profile(model_name) if model_name else {}
    needs_scaling = bool(profile.get("needs_scaling", True))

    num_steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if needs_scaling:
        num_steps.append(("scaler", StandardScaler()))

    num_pipeline = Pipeline(num_steps)

    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1
        ))
    ])

    preprocess = ColumnTransformer(
        transformers=[
            ("num", num_pipeline, num_cols),
            ("cat", cat_pipeline, cat_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False
    )

    return preprocess, num_cols, cat_cols


def _build_X_y_any(df: pd.DataFrame, target_column: str):
    """
    Multi-class ready:
      - encodes y for any number of classes
      - preprocessing uses user overrides (num/cat) and applies:
        num scaler + cat one-hot
    """
    train_df = df.dropna(subset=[target_column]).copy()

    le = LabelEncoder()
    y = le.fit_transform(train_df[target_column].astype(str))

    X_raw = train_df.drop(columns=[target_column]).copy()

    # ensure numerical columns are numeric (if user chose numerical)
    num_cols, cat_cols = _get_feature_types(train_df, target_column)
    for c in num_cols:
        X_raw[c] = pd.to_numeric(X_raw[c], errors="coerce")

    # fill NaNs to avoid encoder/scaler issues
    # numeric NaN -> 0, categorical NaN -> "missing"
    # numerical
    
    return X_raw, y, le




# ======================================================================
# SECTION 11 — CLASS BALANCING HELPERS
# ======================================================================
# Utilities for assessing and resolving class imbalance before training.
# Supports: Random Over/Undersampling, SMOTE, ADASYN.
def _label_stats_from_y(y, le: LabelEncoder = None):
    y_arr = np.asarray(y)
    unique, counts = np.unique(y_arr, return_counts=True)
    total = counts.sum() if counts.sum() > 0 else 1

    items = []
    for u, c in zip(unique, counts):
        label_name = str(u)
        if le is not None:
            try:
                label_name = str(le.inverse_transform([int(u)])[0])
            except Exception:
                label_name = str(u)

        items.append({
            "label": label_name,
            "count": int(c),
            "ratio": float(c) / float(total)
        })

    min_c = int(np.min(counts)) if len(counts) else 1
    max_c = int(np.max(counts)) if len(counts) else 1
    imbalance_ratio = (max_c / min_c) if min_c > 0 else float("inf")

    is_balanced = imbalance_ratio <= 1.5

    return {
        "labels": items,
        "is_balanced": bool(is_balanced),
        "imbalance_ratio": float(imbalance_ratio)
    }


def _random_oversample_multiclass(X, y, random_state=42):
    rng = np.random.RandomState(random_state)
    y = np.asarray(y)

    classes, counts = np.unique(y, return_counts=True)
    if len(classes) < 2:
        return X, y

    target_n = counts.max()
    X_parts = [X]
    y_parts = [y]

    for cls, cnt in zip(classes, counts):
        if cnt < target_n:
            idx = np.where(y == cls)[0]
            add_idx = rng.choice(idx, size=(target_n - cnt), replace=True)
            X_parts.append(X.iloc[add_idx])
            y_parts.append(y[add_idx])

    Xb = pd.concat(X_parts, axis=0).reset_index(drop=True)
    yb = np.concatenate(y_parts, axis=0)
    return Xb, yb


def _random_undersample_multiclass(X, y, random_state=42):
    rng = np.random.RandomState(random_state)
    y = np.asarray(y)

    classes, counts = np.unique(y, return_counts=True)
    if len(classes) < 2:
        return X, y

    target_n = counts.min()
    keep_indices = []

    for cls in classes:
        idx = np.where(y == cls)[0]
        if len(idx) > target_n:
            idx = rng.choice(idx, size=target_n, replace=False)
        keep_indices.append(idx)

    keep_idx = np.concatenate(keep_indices, axis=0)
    rng.shuffle(keep_idx)

    Xb = X.iloc[keep_idx].reset_index(drop=True)
    yb = y[keep_idx]
    return Xb, yb

def _apply_balance_method(X, y, method, strategy="auto"):
    if not method:
        return X, y

    if method == "random_oversample":
        return _random_oversample_multiclass(X, y)

    if method == "random_undersample":
        return _random_undersample_multiclass(X, y)

    if method == "smote":
        if not IMBLEARN_AVAILABLE:
            raise ValueError("SMOTE requires 'imbalanced-learn'. Run: pip install imbalanced-learn")
        sm = SMOTE(sampling_strategy=strategy, random_state=42)
        return sm.fit_resample(X, y)

    if method == "adasyn":
        if not IMBLEARN_AVAILABLE:
            raise ValueError("ADASYN requires 'imbalanced-learn'. Run: pip install imbalanced-learn")
        ad = ADASYN(sampling_strategy=strategy, random_state=42)
        return ad.fit_resample(X, y)

    return X, y


# ======================================================================
# SECTION 12 — FEATURE RANKING & SELECTION
# ======================================================================
# Statistical feature scoring methods:
#   ANOVA F-test, Chi-squared, Mutual Information, Kruskal-Wallis, mRMR.
# Includes Auto-K selection (elbow method) to find the optimal feature
# subset size, with both general and per-model strategies.
def _compute_ranking_single(
    X_train, y_train,
    preprocess, method,
    target_column, random_state,
    return_scores=False,
):
    """
    Compute ranking on a single train set.
    Used inside both split and kfold modes.
    """
    # fit preprocess on train only
    
    local_preprocess = clone(preprocess)

    X_proc = local_preprocess.fit_transform(X_train)
    X_proc = pd.DataFrame(X_proc).astype(float)

    try:
        feature_names = local_preprocess.get_feature_names_out()
        feature_names = [str(f) for f in feature_names]
    except Exception:
        feature_names = [f"Feature_{i}" for i in range(X_proc.shape[1])]

    X_proc.columns = feature_names

    # compute scores
    if method == "anova":
        scores, _ = f_classif(X_proc, y_train)

    elif method == "chi2":
        scaler = MinMaxScaler()
        X_nonneg = scaler.fit_transform(X_proc)
        scores, _ = chi2(X_nonneg, y_train)

    elif method == "mutual_info":
        scores = mutual_info_classif(X_proc, y_train, random_state=random_state)

    elif method == "kruskal":
        scores = []
        classes = np.unique(y_train)
        for col in X_proc.columns:
            groups = []
            for cls in classes:
                vals = X_proc.loc[np.array(y_train) == cls, col].dropna().values
                if len(vals) > 0:
                    groups.append(vals)
            if len(groups) < 2:
                scores.append(0.0)
                continue
            try:
                stat, _ = kruskal(*groups)
                scores.append(float(stat))
            except Exception:
                scores.append(0.0)
        scores = np.array(scores, dtype=float)

    elif method == "mrmr":
        if not PYMRMR_AVAILABLE:
            raise ValueError("MRMR requires 'pymrmr'. Run: pip install pymrmr")
        df_mrmr = X_proc.copy()
        df_mrmr[target_column] = y_train.astype(int)
        k = len(feature_names)
        selected = pymrmr.mRMR(df_mrmr, "MIQ", k)
        score_map = {
            name: float(len(selected) - idx)
            for idx, name in enumerate(selected)
        }
        scores = np.array(
            [score_map.get(name, 0.0) for name in feature_names],
            dtype=float,
        )
    else:
        raise ValueError("Invalid feature selection method.")

    scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)

    if return_scores:
        return {"scores": scores, "feature_names": feature_names}

    return _build_ranked_output(feature_names, scores)


def _build_ranked_output(feature_names, scores):
    """Format ranked features as a list of dicts."""
    ranked = [
        {
            "name": feature_names[i],
            "display_name": _display_name(str(feature_names[i])),
            "score": float(scores[i]),
            "rank": 0,
        }
        for i in range(len(feature_names))
    ]

    ranked = sorted(ranked, key=lambda x: x["score"], reverse=True)
    for idx, item in enumerate(ranked, start=1):
        item["rank"] = idx

    return ranked


def _filter_selected_features(X_train, X_test=None, preprocess=None, selected_features=None):
    """
    Keep only selected processed feature columns.
    selected_features are names returned by feature-ranking endpoint.
    """
    if not selected_features:
        return X_train, X_test

    try:
        feature_names = list(preprocess.get_feature_names_out())
    except Exception:
        feature_names = [f"Feature_{i}" for i in range(X_train.shape[1])]

    selected_set = set(selected_features)
    keep_indices = [i for i, name in enumerate(feature_names) if name in selected_set]

    if len(keep_indices) == 0:
        raise ValueError("None of the selected features matched the processed feature names.")

    X_train_f = X_train.iloc[:, keep_indices] if isinstance(X_train, pd.DataFrame) else X_train[:, keep_indices]
    X_test_f = None
    if X_test is not None:
        X_test_f = X_test.iloc[:, keep_indices] if isinstance(X_test, pd.DataFrame) else X_test[:, keep_indices]

    return X_train_f, X_test_f
# =========================================================
# AUTO-K SELECTION & FEATURE STABILITY HELPERS
# =========================================================

def _compute_feature_stability(
    df: pd.DataFrame,
    target_column: str,
    method: str = "anova",
    k_folds: int = 5,
    top_k_threshold: int = None,
    random_state: int = 42,
):
    """
    Compute feature selection stability across CV folds.
    Tracks how often each feature appears in top-K across folds.
    """
    X_raw, y, _ = _build_X_y_any(df, target_column)
    preprocess, _, _ = _build_preprocess_pipeline(df, target_column)

    skf = StratifiedKFold(
        n_splits=k_folds,
        shuffle=True,
        random_state=random_state,
    )

    fold_rankings = []
    all_feature_names = None

    for train_idx, _ in skf.split(X_raw, y):
        X_fold_train = X_raw.iloc[train_idx]
        y_fold_train = y[train_idx]

        ranked = _compute_ranking_single(
            X_fold_train, y_fold_train,
            preprocess, method,
            target_column, random_state,
        )

        fold_ranks = {item["name"]: item["rank"] for item in ranked}
        fold_rankings.append(fold_ranks)

        if all_feature_names is None:
            all_feature_names = [item["name"] for item in ranked]

    if top_k_threshold is None:
        top_k_threshold = max(1, len(all_feature_names) // 2)

    stability_data = {}

    for feature_name in all_feature_names:
        ranks = []
        appearances_in_top_k = 0

        for fold_ranks in fold_rankings:
            if feature_name in fold_ranks:
                rank = fold_ranks[feature_name]
                ranks.append(rank)

                if rank <= top_k_threshold:
                    appearances_in_top_k += 1

        if not ranks:
            continue

        selection_frequency = appearances_in_top_k / len(fold_rankings)
        avg_rank = float(np.mean(ranks))
        rank_std = float(np.std(ranks))

        if selection_frequency >= 0.8:
            stability_label = "stable"
            stability_color = "green"
        elif selection_frequency >= 0.5:
            stability_label = "moderate"
            stability_color = "yellow"
        else:
            stability_label = "unstable"
            stability_color = "red"

        stability_data[feature_name] = {
            "selection_frequency": round(selection_frequency, 3),
            "avg_rank": round(avg_rank, 2),
            "rank_std": round(rank_std, 2),
            "stability_label": stability_label,
            "stability_color": stability_color,
            "appearances_in_top_k": appearances_in_top_k,
            "total_folds": len(fold_rankings),
            "top_k_threshold": top_k_threshold,
        }

    return stability_data


def _smart_k_values(max_k: int):
    """
    Pick K values to try based on max_k.
    Balanced strategy: dense at start, sparse at end.
    """
    if max_k <= 15:
        return list(range(1, max_k + 1))

    if max_k <= 30:
        early = list(range(1, 11))
        mid = list(range(12, max_k + 1, 2))
        return sorted(set(early + mid))

    early = list(range(1, 11))
    mid = list(range(12, 21, 2))
    late = list(range(25, max_k + 1, 5))
    return sorted(set(early + mid + late))


def _find_optimal_k_with_elbow(k_results):
    """
    Analyze K results and recommend optimal K.
    Returns best_k, elbow_k, and recommended_k with reasoning.
    """
    if not k_results:
        return None

    sorted_results = sorted(k_results, key=lambda x: x["k"])

    scores = [r["score_mean"] for r in sorted_results]
    ks = [r["k"] for r in sorted_results]

    best_idx = int(np.argmax(scores))
    best_k = ks[best_idx]
    best_score = scores[best_idx]

    threshold = best_score * 0.99
    elbow_k = best_k
    elbow_score = best_score

    for k, score in zip(ks, scores):
        if k > best_k:
            break
        if score >= threshold:
            elbow_k = k
            elbow_score = score
            break

    if elbow_k < best_k:
        recommended_k = elbow_k
        savings = best_k - elbow_k
        reasoning = (
            f"K={elbow_k} achieves {elbow_score:.4f} which is within 1% of the best "
            f"score ({best_score:.4f} at K={best_k}). Using {savings} fewer features "
            f"reduces overfitting risk and improves model interpretability."
        )
    else:
        recommended_k = best_k
        reasoning = (
            f"K={best_k} gives the best score ({best_score:.4f}) and no smaller K "
            f"achieves comparable performance."
        )

    return {
        "best_k": best_k,
        "best_score": round(best_score, 4),
        "elbow_k": elbow_k,
        "elbow_score": round(elbow_score, 4),
        "recommended_k": recommended_k,
        "reasoning": reasoning,
    }


def _evaluate_k_subset(
    X_raw, y,
    preprocess,
    selected_feature_names,
    quick_model,
    cv_folds,
    scoring_str,
    random_state=42,
):
    """
    Quickly evaluate a feature subset using CV with a given model.
    Used by General Auto-K (one model for all).
    """
    skf = StratifiedKFold(
        n_splits=cv_folds, shuffle=True, random_state=random_state
    )

    fold_scores = []

    for train_idx, val_idx in skf.split(X_raw, y):
        X_train_raw = X_raw.iloc[train_idx]
        X_val_raw = X_raw.iloc[val_idx]
        y_train = y[train_idx]
        y_val = y[val_idx]

        local_pre = clone(preprocess)
        X_train_proc = local_pre.fit_transform(X_train_raw)
        X_val_proc = local_pre.transform(X_val_raw)

        try:
            proc_names = list(local_pre.get_feature_names_out())
        except Exception:
            proc_names = [f"Feature_{i}" for i in range(X_train_proc.shape[1])]

        X_train_proc = pd.DataFrame(X_train_proc, columns=proc_names).astype(float)
        X_val_proc = pd.DataFrame(X_val_proc, columns=proc_names).astype(float)

        selected_set = set(selected_feature_names)
        keep_cols = [c for c in proc_names if c in selected_set]

        if len(keep_cols) == 0:
            fold_scores.append(0.0)
            continue

        X_train_proc = X_train_proc[keep_cols]
        X_val_proc = X_val_proc[keep_cols]

        model = clone(quick_model)
        try:
            model.fit(X_train_proc, y_train)
            y_pred = model.predict(X_val_proc)

            n_classes = len(np.unique(y))
            if scoring_str.startswith("f1"):
                if n_classes == 2:
                    score = f1_score(y_val, y_pred, zero_division=0)
                else:
                    score = f1_score(y_val, y_pred, average="macro", zero_division=0)
            elif scoring_str == "accuracy":
                score = accuracy_score(y_val, y_pred)
            elif scoring_str.startswith("precision"):
                if n_classes == 2:
                    score = precision_score(y_val, y_pred, zero_division=0)
                else:
                    score = precision_score(y_val, y_pred, average="macro", zero_division=0)
            elif scoring_str.startswith("recall"):
                if n_classes == 2:
                    score = recall_score(y_val, y_pred, zero_division=0)
                else:
                    score = recall_score(y_val, y_pred, average="macro", zero_division=0)
            else:
                score = f1_score(y_val, y_pred, average="macro", zero_division=0)

            fold_scores.append(float(score))
        except Exception:
            fold_scores.append(0.0)

    if not fold_scores:
        return {"mean": 0.0, "std": 0.0, "scores": []}

    return {
        "mean": float(np.mean(fold_scores)),
        "std": float(np.std(fold_scores)),
        "scores": [round(float(s), 4) for s in fold_scores],
    }


def _run_auto_k_selection(
    df: pd.DataFrame,
    target_column: str,
    ranking_method: str = "anova",
    evaluation_mode: str = "kfold",
    test_size: float = 0.2,
    k_folds: int = 5,
    max_k: int = None,
    quick_model_name: str = "Random Forest",
    scoring: str = "f1",
    random_state: int = 42,
):
    """
    General Auto-K (single model for all).
    Used when user picks 'General' strategy.
    """
    ranked = _compute_feature_ranking(
        df, target_column,
        method=ranking_method,
        evaluation_mode=evaluation_mode,
        test_size=test_size,
        k_folds=k_folds,
        random_state=random_state,
    )

    if not ranked:
        raise ValueError("Could not compute feature ranking.")

    feature_names_ordered = [r["name"] for r in ranked]
    total_features = len(feature_names_ordered)

    if max_k is None:
        max_k = total_features
    else:
        max_k = min(max_k, total_features)

    if max_k < 2:
        raise ValueError("Need at least 2 features for Auto-K.")

    k_values = _smart_k_values(max_k)

    X_raw, y, _ = _build_X_y_any(df, target_column)
    preprocess, _, _ = _build_preprocess_pipeline(
        df, target_column, model_name=quick_model_name
    )

    quick_model = _get_model_by_name(quick_model_name)
    if quick_model is None:
        quick_model = RandomForestClassifier(
            n_estimators=100, max_depth=10,
            random_state=random_state, n_jobs=1,
        )

    n_classes = len(np.unique(y))
    if scoring == "f1":
        scoring_str = "f1" if n_classes == 2 else "f1_macro"
    elif scoring == "accuracy":
        scoring_str = "accuracy"
    elif scoring == "precision":
        scoring_str = "precision" if n_classes == 2 else "precision_macro"
    elif scoring == "recall":
        scoring_str = "recall" if n_classes == 2 else "recall_macro"
    else:
        scoring_str = "f1" if n_classes == 2 else "f1_macro"

    k_results = []
    for k in k_values:
        selected = feature_names_ordered[:k]
        eval_result = _evaluate_k_subset(
            X_raw, y,
            preprocess=preprocess,
            selected_feature_names=selected,
            quick_model=quick_model,
            cv_folds=k_folds,
            scoring_str=scoring_str,
            random_state=random_state,
        )
        k_results.append({
            "k": k,
            "score_mean": round(eval_result["mean"], 4),
            "score_std": round(eval_result["std"], 4),
            "fold_scores": eval_result["scores"],
        })

    optimal = _find_optimal_k_with_elbow(k_results)
    recommended_k = optimal["recommended_k"]

    return {
        "ranking_method": ranking_method,
        "evaluation_mode": evaluation_mode,
        "quick_model": quick_model_name,
        "scoring": scoring,
        "total_features": total_features,
        "k_values_tested": k_values,
        "k_curve": [
            {"k": r["k"], "score_mean": r["score_mean"], "score_std": r["score_std"]}
            for r in k_results
        ],
        "optimal": optimal,
        "recommended_features": [
            {"rank": i + 1, "name": name, "display_name": _display_name(name)}
            for i, name in enumerate(feature_names_ordered[:recommended_k])
        ],
        "feature_ranking": [
            {"rank": i + 1, "name": name, "display_name": _display_name(name)}
            for i, name in enumerate(feature_names_ordered)
        ],
    }


# =========================================================
# PER-MODEL AUTO-K (Hybrid Strategy)
# =========================================================

FAST_MODELS_FOR_AUTO_K = {
    "Random Forest",
    "Logistic Regression",
    "Decision Tree",
    "KNN",
    "Naive Bayes",
    "AdaBoost",
}

SLOW_MODELS_FOR_AUTO_K = {
    "SVM",
    "Neural Network",
    "XGBoost",
    "CatBoost",
    "LightGBM",
}


def _get_proxy_model_for_auto_k(model_name: str) -> str:
    """
    Decide whether to use the model itself or Random Forest as proxy.
    """
    if model_name in FAST_MODELS_FOR_AUTO_K:
        return model_name
    return "Random Forest"


def _evaluate_k_for_model(
    X_raw, y,
    preprocess,
    selected_feature_names,
    actual_model,
    cv_folds,
    metric,
    n_classes,
    random_state=42,
):
    """
    Evaluate a feature subset with a specific model using CV.
    Used by Per-Model Auto-K.
    """
    skf = StratifiedKFold(
        n_splits=cv_folds, shuffle=True, random_state=random_state
    )

    fold_scores = []

    for train_idx, val_idx in skf.split(X_raw, y):
        X_train_raw = X_raw.iloc[train_idx]
        X_val_raw = X_raw.iloc[val_idx]
        y_train = y[train_idx]
        y_val = y[val_idx]

        local_pre = clone(preprocess)
        X_train_proc = local_pre.fit_transform(X_train_raw)
        X_val_proc = local_pre.transform(X_val_raw)

        try:
            proc_names = list(local_pre.get_feature_names_out())
        except Exception:
            proc_names = [f"Feature_{i}" for i in range(X_train_proc.shape[1])]

        X_train_proc = pd.DataFrame(X_train_proc, columns=proc_names).astype(float)
        X_val_proc = pd.DataFrame(X_val_proc, columns=proc_names).astype(float)

        selected_set = set(selected_feature_names)
        keep_cols = [c for c in proc_names if c in selected_set]

        if len(keep_cols) == 0:
            fold_scores.append(0.0)
            continue

        X_train_proc = X_train_proc[keep_cols]
        X_val_proc = X_val_proc[keep_cols]

        try:
            model = clone(actual_model)
            model.fit(X_train_proc, y_train)
            y_pred = model.predict(X_val_proc)

            score = _compute_metric_value(
                y_true=y_val,
                y_pred=y_pred,
                metric_name=metric,
                n_classes=n_classes,
            )
            fold_scores.append(float(score))
        except Exception as e:
            logger.warning(f"[AutoK] Fold failed: {e}")
            fold_scores.append(0.0)

    if not fold_scores:
        return {"mean": 0.0, "std": 0.0, "scores": []}

    return {
        "mean": float(np.mean(fold_scores)),
        "std": float(np.std(fold_scores)),
        "scores": [round(float(s), 4) for s in fold_scores],
    }


def _run_auto_k_for_single_model(
    X_raw, y,
    preprocess,
    feature_names_ordered,
    target_model_name,
    actual_model,
    k_values,
    cv_folds,
    metric,
    n_classes,
    random_state=42,
):
    """
    Run Auto-K for a single model.
    """
    k_results = []

    for k in k_values:
        selected = feature_names_ordered[:k]

        eval_result = _evaluate_k_for_model(
            X_raw=X_raw, y=y,
            preprocess=preprocess,
            selected_feature_names=selected,
            actual_model=actual_model,
            cv_folds=cv_folds,
            metric=metric,
            n_classes=n_classes,
            random_state=random_state,
        )

        k_results.append({
            "k": k,
            "score_mean": round(eval_result["mean"], 4),
            "score_std": round(eval_result["std"], 4),
            "fold_scores": eval_result["scores"],
        })

    optimal = _find_optimal_k_with_elbow(k_results)

    if optimal is None:
        return None

    recommended_k = optimal["recommended_k"]
    selected_features_at_optimal = feature_names_ordered[:recommended_k]

    return {
        "model_name": target_model_name,
        "k_curve": k_results,
        "optimal": optimal,
        "selected_features": [
            {
                "rank": i + 1,
                "name": name,
                "display_name": _display_name(name),
            }
            for i, name in enumerate(selected_features_at_optimal)
        ],
    }


def _run_auto_k_per_model(
    df: pd.DataFrame,
    target_column: str,
    selected_models: list,
    ranking_method: str = "anova",
    evaluation_mode: str = "kfold",
    test_size: float = 0.2,
    k_folds: int = 5,
    max_k: int = None,
    metric: str = "f1",
    use_hybrid_speed: bool = True,
    random_state: int = 42,
):
    """
    Run Auto-K analysis for multiple models with Hybrid speed strategy.
    """
    started_at = time.time()

    ranked = _compute_feature_ranking(
        df, target_column,
        method=ranking_method,
        evaluation_mode=evaluation_mode,
        test_size=test_size,
        k_folds=k_folds,
        random_state=random_state,
    )

    if not ranked:
        raise ValueError("Could not compute feature ranking.")

    feature_names_ordered = [r["name"] for r in ranked]
    total_features = len(feature_names_ordered)

    if max_k is None:
        max_k = total_features
    else:
        max_k = min(max_k, total_features)

    if max_k < 2:
        raise ValueError("Need at least 2 features for Auto-K.")

    k_values = _smart_k_values(max_k)

    X_raw, y, _ = _build_X_y_any(df, target_column)
    n_classes = int(len(np.unique(y)))

    proxy_result_cache = None
    per_model_results = {}
    errors = {}

    for model_name in selected_models:
        try:
            if use_hybrid_speed:
                test_model_name = _get_proxy_model_for_auto_k(model_name)
                used_proxy = (test_model_name != model_name)
            else:
                test_model_name = model_name
                used_proxy = False

            actual_model = _get_model_by_name(test_model_name)
            if actual_model is None:
                errors[model_name] = f"Model '{test_model_name}' not available."
                continue

            preprocess, _, _ = _build_preprocess_pipeline(
                df, target_column, model_name=test_model_name
            )

            if used_proxy and proxy_result_cache is not None:
                model_result = {
                    "model_name": model_name,
                    "k_curve": proxy_result_cache["k_curve"],
                    "optimal": proxy_result_cache["optimal"],
                    "selected_features": proxy_result_cache["selected_features"],
                }
            else:
                model_result = _run_auto_k_for_single_model(
                    X_raw=X_raw, y=y,
                    preprocess=preprocess,
                    feature_names_ordered=feature_names_ordered,
                    target_model_name=model_name,
                    actual_model=actual_model,
                    k_values=k_values,
                    cv_folds=k_folds,
                    metric=metric,
                    n_classes=n_classes,
                    random_state=random_state,
                )

                if used_proxy and proxy_result_cache is None and model_result:
                    proxy_result_cache = {
                        "k_curve": model_result["k_curve"],
                        "optimal": model_result["optimal"],
                        "selected_features": model_result["selected_features"],
                    }

            if model_result is None:
                errors[model_name] = "Could not compute optimal K."
                continue

            model_result["used_proxy"] = used_proxy
            model_result["tested_with"] = test_model_name
            model_result["accuracy_note"] = (
                f"Estimated via {test_model_name} (faster)"
                if used_proxy
                else "Tested directly with this model"
            )

            per_model_results[model_name] = model_result

        except Exception as e:
            logger.error(f"[AutoK] Failed for {model_name}: {e}")
            errors[model_name] = str(e)

    elapsed = round(time.time() - started_at, 2)

    return {
        "ranking_method": ranking_method,
        "evaluation_mode": evaluation_mode,
        "metric": metric,
        "total_features": total_features,
        "k_values_tested": k_values,
        "feature_ranking": [
            {
                "rank": i + 1,
                "name": name,
                "display_name": _display_name(name),
                "score": ranked[i].get("score"),
            }
            for i, name in enumerate(feature_names_ordered)
        ],
        "per_model_results": per_model_results,
        "errors": errors,
        "use_hybrid_speed": use_hybrid_speed,
        "elapsed_seconds": elapsed,
        "models_tested_directly": [
            m for m in selected_models 
            if m in per_model_results 
            and not per_model_results[m].get("used_proxy", False)
        ],
        "models_tested_via_proxy": [
            m for m in selected_models 
            if m in per_model_results 
            and per_model_results[m].get("used_proxy", False)
        ],
    }

def _compute_feature_ranking(
    df: pd.DataFrame,
    target_column: str,
    method: str = "anova",
    evaluation_mode: str = "split",
    test_size: float = 0.2,
    k_folds: int = 5,
    random_state: int = 42,
):
    """
    Compute feature ranking matching the user's evaluation strategy.
    
    - split / split_kfold: rank on the same train portion that training will use
    - kfold:               rank by averaging scores across all training folds
    """
    X_raw, y, _ = _build_X_y_any(df, target_column)
    preprocess, _, _ = _build_preprocess_pipeline(df, target_column)

    # ----- pick training data based on mode -----
    if evaluation_mode in ["split", "split_kfold"]:
        # same split as training will use
        X_train, _, y_train, _ = train_test_split(
            X_raw, y,
            test_size=test_size,
            stratify=y,
            random_state=random_state,
        )
        return _compute_ranking_single(
            X_train, y_train, preprocess, method,
            target_column, random_state
        )

    elif evaluation_mode == "kfold":
        # average scores across folds
        skf = StratifiedKFold(
            n_splits=k_folds,
            shuffle=True,
            random_state=random_state,
        )

        all_scores = []
        feature_names = None

        for train_idx, _ in skf.split(X_raw, y):
            X_fold_train = X_raw.iloc[train_idx]
            y_fold_train = y[train_idx]

            ranked_fold = _compute_ranking_single(
                X_fold_train, y_fold_train,
                preprocess, method,
                target_column, random_state,
                return_scores=True,
            )
            all_scores.append(ranked_fold["scores"])
            feature_names = ranked_fold["feature_names"]

        # average across folds
        avg_scores = np.mean(np.vstack(all_scores), axis=0)
        return _build_ranked_output(feature_names, avg_scores)

    else:
        raise ValueError("Invalid evaluation_mode.")


# ======================================================================
# SECTION 13 — HYPERPARAMETER OPTIMIZATION HELPERS
# ======================================================================
# Grid/Randomized search setup, scoring metric mapping, and per-evaluation-
# mode optimization routines (split / k-fold / split+k-fold).
def _get_scoring_name(metric_name: str, n_classes: int):
    """
    Map frontend metric name to sklearn scoring.
    """
    metric_name = (metric_name or "f1").lower()

    if metric_name == "accuracy":
        return "accuracy"

    if metric_name == "precision":
        return "precision" if n_classes == 2 else "precision_macro"

    if metric_name == "recall":
        return "recall" if n_classes == 2 else "recall_macro"

    if metric_name == "f1":
        return "f1" if n_classes == 2 else "f1_macro"

    if metric_name == "roc_auc":
        return "roc_auc" if n_classes == 2 else "roc_auc_ovr"

    return "f1" if n_classes == 2 else "f1_macro"
def _get_param_space(model_name: str, level="fast"):
    """
    Returns parameter search space from MODEL_PROFILES.
    Falls back to 'fast' if the requested level is missing.
    """
    level = (level or "fast").lower()

    profile = _get_model_profile(model_name)
    param_space = profile.get("param_space", {})

    if not isinstance(param_space, dict):
        return {}

    return param_space.get(level) or param_space.get("fast", {})
def _build_search_object(
    pipe,
    model_name,
    n_classes,
    optimization_method,
    optimization_metric,
    optimization_cv,
    optimization_level,
    num_trials,
    random_seed,
):
    """
    Build hyperparameter search object.
    Defaults to RandomizedSearchCV unless user explicitly chooses 'grid'.
    """
    scoring_name = _get_scoring_name(optimization_metric, n_classes)
    param_space = _get_param_space(model_name, optimization_level)

    if not param_space:
        return None, scoring_name, param_space

    if optimization_method == "grid":
        search = GridSearchCV(
            estimator=pipe,
            param_grid=param_space,
            scoring=scoring_name,
            cv=optimization_cv,
            n_jobs=1,
        )
    else:
        # default — random search
        n_iter = OPTIMIZATION_TRIALS_BY_LEVEL.get(
            optimization_level, num_trials
        )
        search = RandomizedSearchCV(
            estimator=pipe,
            param_distributions=param_space,
            n_iter=n_iter,
            scoring=scoring_name,
            cv=optimization_cv,
            random_state=random_seed,
            n_jobs=1,
        )

    return search, scoring_name, param_space


# ======================================================================
# SECTION 14 — MODEL TRAINING HELPERS
# ======================================================================
# Data preparation, fold processing, metric computation, data-leakage
# detection, overfitting analysis, and report assembly for the training step.
def _prepare_training_base_data(df: pd.DataFrame, target_column: str):
    if target_column not in df.columns:
        raise ValueError("Selected target column does not exist in dataset.")

    X_raw, y, le = _build_X_y_any(df, target_column)
    preprocess, _, _ = _build_preprocess_pipeline(df, target_column)

    class_names = [str(c) for c in le.classes_]
    n_classes = int(len(np.unique(y)))

    return {
        "X_raw": X_raw,
        "y": y,
        "label_encoder": le,
        "class_names": class_names,
        "n_classes": n_classes,
        "preprocess": preprocess,
    }
def _process_fold_data(
    X_train_raw,
    X_eval_raw,
    y_train,
    preprocess,
    use_feature_selection=False,
    selected_features=None,
    use_balanced=False,
    balance_method=None,
    balance_strategy="auto",
):
    X_train_proc = preprocess.fit_transform(X_train_raw)
    X_eval_proc = preprocess.transform(X_eval_raw)

    X_train_proc = pd.DataFrame(X_train_proc).astype(float)
    X_eval_proc = pd.DataFrame(X_eval_proc).astype(float)

    if use_feature_selection and selected_features:
        X_train_proc, X_eval_proc = _filter_selected_features(
            X_train_proc,
            X_eval_proc,
            preprocess=preprocess,
            selected_features=selected_features
        )

    if use_balanced and balance_method:
        X_train_proc, y_train = _apply_balance_method(
            X_train_proc, y_train, balance_method, balance_strategy
        )

    return X_train_proc, X_eval_proc, y_train
def _fit_search_with_optional_early_stopping(
    search,
    model_name,
    X_train,
    y_train,
    random_seed=42,
):
    profile = _get_model_profile(model_name)

    if not profile.get("supports_early_stopping", False):
        search.fit(X_train, y_train)
        return search

    # MLPClassifier handles early_stopping internally via default_params
    if model_name == "Neural Network":
        search.fit(X_train, y_train)
        return search

    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train,
        y_train,
        test_size=0.15,
        stratify=y_train,
        random_state=random_seed,
    )

    fit_params = {}

    if model_name == "CatBoost":
        fit_params = {
            "classifier__eval_set": (X_val, y_val),
            "classifier__use_best_model": True,
            "classifier__early_stopping_rounds": 50,
            "classifier__verbose": False,
        }

    elif model_name == "XGBoost":
        fit_params = {
            "classifier__eval_set": [(X_val, y_val)],
            "classifier__early_stopping_rounds": 50,
            "classifier__verbose": False,
        }

    elif model_name == "LightGBM":
        fit_params = {
            "classifier__eval_set": [(X_val, y_val)],
            "classifier__callbacks": [
                lgb.early_stopping(50, verbose=False)
            ],
        }

    try:
        search.fit(X_fit, y_fit, **fit_params)
    except TypeError:
        search.fit(X_train, y_train)

    return search
def _optimize_one_model_split(
    model_name,
    model,
    X_raw,
    y,
    preprocess,
    test_size,
    use_feature_selection,
    selected_features,
    use_balanced,
    balance_method,
    balance_strategy,
    optimization_method,
    optimization_metric,
    optimization_cv,
    optimization_level,
    num_trials,
    random_seed,
    n_classes,
):
    started_at = time.time()

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_raw, y, test_size=test_size, stratify=y, random_state=42
    )

    X_train_proc, X_test_proc, y_train_final = _process_fold_data(
        X_train_raw=X_train_raw,
        X_eval_raw=X_test_raw,
        y_train=y_train,
        preprocess=preprocess,
        use_feature_selection=use_feature_selection,
        selected_features=selected_features,
        use_balanced=use_balanced,
        balance_method=balance_method,
        balance_strategy=balance_strategy,
    )

    # baseline
    baseline_pipe = Pipeline([
        ("classifier", _get_model_by_name(model_name))
    ])
    baseline_pipe.fit(X_train_proc, y_train_final)
    y_pred_default = baseline_pipe.predict(X_test_proc)

    default_score = _compute_metric_value(
        y_true=y_test,
        y_pred=y_pred_default,
        metric_name=optimization_metric,
        n_classes=n_classes,
    )

    # optimization
    opt_pipe = Pipeline([
        ("classifier", _get_model_by_name(model_name))
    ])

    search, scoring_name, param_space = _build_search_object(
        pipe=opt_pipe,
        model_name=model_name,
        n_classes=n_classes,
        optimization_method=optimization_method,
        optimization_metric=optimization_metric,
        optimization_cv=optimization_cv,
        optimization_level=optimization_level,
        num_trials=num_trials,
        random_seed=random_seed,
    )

    if search is None:
        return {
            "model_name": model_name,
            "default_score": round(float(default_score), 4),
            "best_score": round(float(default_score), 4),
            "improvement": 0.0,
            "best_params": {},
            "optimization_score": None,
            "optimization_status": "no_param_space",
            "time_sec": round(float(time.time() - started_at), 3),
            "mode": "split",
        }

    search = _fit_search_with_optional_early_stopping(
        search,
        model_name,
        X_train_proc,
        y_train_final,
        random_seed=random_seed,
    )
    best_pipe = search.best_estimator_
    y_pred_best = best_pipe.predict(X_test_proc)

    best_score = _compute_metric_value(
        y_true=y_test,
        y_pred=y_pred_best,
        metric_name=optimization_metric,
        n_classes=n_classes,
    )

    return {
        "model_name": model_name,
        "default_score": round(float(default_score), 4),
        "best_score": round(float(best_score), 4),
        "improvement": round(float(best_score - default_score), 4),
        "best_params": search.best_params_,
        "optimization_score": round(float(search.best_score_), 4),
        "optimization_status": "success",
        "time_sec": round(float(time.time() - started_at), 3),
        "mode": "split",
        "scoring_name": scoring_name,
        "param_space_size": int(len(param_space)) if isinstance(param_space, dict) else None,
    }
def _compute_metric_value(y_true, y_pred, metric_name: str, n_classes: int):
    metric_name = (metric_name or "f1").lower()

    if metric_name == "accuracy":
        return float(accuracy_score(y_true, y_pred))

    if metric_name == "precision":
        if n_classes == 2:
            return float(precision_score(y_true, y_pred, zero_division=0))
        return float(precision_score(y_true, y_pred, average="macro", zero_division=0))

    if metric_name == "recall":
        if n_classes == 2:
            return float(recall_score(y_true, y_pred, zero_division=0))
        return float(recall_score(y_true, y_pred, average="macro", zero_division=0))

    # default = f1
    if n_classes == 2:
        return float(f1_score(y_true, y_pred, zero_division=0))
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))
def _optimize_one_model_kfold(
    model_name,
    model,
    X_raw,
    y,
    preprocess,
    k_folds,
    use_feature_selection,
    selected_features,
    use_balanced,
    balance_method,
    balance_strategy,
    optimization_method,
    optimization_metric,
    optimization_cv,
    optimization_level,
    num_trials,
    random_seed,
    n_classes,
):
    """
    KFold optimization with consistent best_params and best_score.

    Strategy:
      1. Run ONE search on full processed data (with inner CV) to find best_params.
      2. Evaluate BOTH default and best_params using the SAME outer KFold loop.
      3. Report consistent best_score and best_params.
    """
    started_at = time.time()

    # =========================================================
    # STEP 1: Find best_params via ONE search on full data
    # =========================================================
    X_proc_full = preprocess.fit_transform(X_raw)
    X_proc_full = pd.DataFrame(X_proc_full).astype(float)

    if use_feature_selection and selected_features:
        X_proc_full, _ = _filter_selected_features(
            X_proc_full,
            None,
            preprocess=preprocess,
            selected_features=selected_features,
        )

    # IMPORTANT: do NOT apply balancing here — it would leak into inner CV.
    # The search runs on imbalanced data; outer KFold evaluation handles
    # balancing inside each training fold separately.
    search_pipe = Pipeline([
        ("classifier", _get_model_by_name(model_name))
    ])

    search, scoring_name, param_space = _build_search_object(
        pipe=search_pipe,
        model_name=model_name,
        n_classes=n_classes,
        optimization_method=optimization_method,
        optimization_metric=optimization_metric,
        optimization_cv=optimization_cv,
        optimization_level=optimization_level,
        num_trials=num_trials,
        random_seed=random_seed,
    )

    best_params = {}
    optimization_score = None
    status = "success"

    if search is None:
        status = "no_param_space"
    else:
        search = _fit_search_with_optional_early_stopping(
            search,
            model_name,
            X_proc_full,
            y,
            random_seed=random_seed,
        )
        best_params = search.best_params_
        optimization_score = round(float(search.best_score_), 4)

    # =========================================================
    # STEP 2: Evaluate default and best_params on the SAME outer KFold
    # =========================================================
    skf = StratifiedKFold(n_splits=k_folds, shuffle=True, random_state=42)

    default_fold_scores = []
    optimized_fold_scores = []

    # Clean best_params for direct application on a fresh model instance
    clean_best_params = {}
    if best_params:
        for k, v in best_params.items():
            clean_key = k.replace("classifier__", "")
            if v is None:
                continue
            # convert string tuples back to real tuples (for hidden_layer_sizes etc.)
            if isinstance(v, str) and v.startswith("(") and v.endswith(")"):
                try:
                    import ast
                    v = ast.literal_eval(v)
                except Exception:
                    pass
            clean_best_params[clean_key] = v

    for train_idx, val_idx in skf.split(X_raw, y):
        X_train_raw = X_raw.iloc[train_idx].copy()
        X_val_raw = X_raw.iloc[val_idx].copy()
        y_train = y[train_idx]
        y_val = y[val_idx]

        X_train_proc, X_val_proc, y_train_final = _process_fold_data(
            X_train_raw=X_train_raw,
            X_eval_raw=X_val_raw,
            y_train=y_train,
            preprocess=preprocess,
            use_feature_selection=use_feature_selection,
            selected_features=selected_features,
            use_balanced=use_balanced,
            balance_method=balance_method,
            balance_strategy=balance_strategy,
        )

        # ---- Default model ----
        default_model = _get_model_by_name(model_name)
        default_pipe = Pipeline([("classifier", default_model)])
        default_pipe.fit(X_train_proc, y_train_final)
        y_pred_default = default_pipe.predict(X_val_proc)

        default_score = _compute_metric_value(
            y_true=y_val,
            y_pred=y_pred_default,
            metric_name=optimization_metric,
            n_classes=n_classes,
        )
        default_fold_scores.append(default_score)

        # ---- Best params model (SAME params across all folds) ----
        if status == "success" and clean_best_params:
            best_model = _get_model_by_name(model_name)
            try:
                best_model.set_params(**clean_best_params)
            except Exception:
                # fallback: if for any reason params can't apply, treat as default
                best_model = _get_model_by_name(model_name)

            best_pipe = Pipeline([("classifier", best_model)])
            best_pipe.fit(X_train_proc, y_train_final)
            y_pred_best = best_pipe.predict(X_val_proc)

            best_score = _compute_metric_value(
                y_true=y_val,
                y_pred=y_pred_best,
                metric_name=optimization_metric,
                n_classes=n_classes,
            )
            optimized_fold_scores.append(best_score)
        else:
            optimized_fold_scores.append(default_score)

    default_mean = float(np.mean(default_fold_scores)) if default_fold_scores else 0.0
    best_mean = float(np.mean(optimized_fold_scores)) if optimized_fold_scores else default_mean

    return {
        "model_name": model_name,
        "default_score": round(default_mean, 4),
        "best_score": round(best_mean, 4),
        "improvement": round(float(best_mean - default_mean), 4),
        "best_params": best_params,
        "optimization_score": optimization_score,
        "optimization_status": status,
        "time_sec": round(float(time.time() - started_at), 3),
        "mode": "kfold",
        "scoring_name": scoring_name if search is not None else None,
        "param_space_size": int(len(param_space)) if isinstance(param_space, dict) else None,
    }
def _optimize_one_model_split_kfold(
    model_name,
    model,
    X_raw,
    y,
    preprocess,
    test_size,
    k_folds,
    use_feature_selection,
    selected_features,
    use_balanced,
    balance_method,
    balance_strategy,
    optimization_method,
    optimization_metric,
    optimization_cv,
    optimization_level,
    num_trials,
    random_seed,
    n_classes,
):
    started_at = time.time()

    X_train_outer_raw, X_test_outer_raw, y_train_outer, y_test_outer = train_test_split(
        X_raw, y, test_size=test_size, stratify=y, random_state=42
    )

    skf = StratifiedKFold(n_splits=k_folds, shuffle=True, random_state=42)

    default_fold_scores = []
    optimized_fold_scores = []

    for train_idx, val_idx in skf.split(X_train_outer_raw, y_train_outer):
        X_train_raw = X_train_outer_raw.iloc[train_idx].copy()
        X_val_raw = X_train_outer_raw.iloc[val_idx].copy()
        y_train = y_train_outer[train_idx]
        y_val = y_train_outer[val_idx]

        X_train_proc, X_val_proc, y_train_final = _process_fold_data(
            X_train_raw=X_train_raw,
            X_eval_raw=X_val_raw,
            y_train=y_train,
            preprocess=preprocess,
            use_feature_selection=use_feature_selection,
            selected_features=selected_features,
            use_balanced=use_balanced,
            balance_method=balance_method,
            balance_strategy=balance_strategy,
        )

        # baseline
        baseline_pipe = Pipeline([
            ("classifier", _get_model_by_name(model_name))
        ])
        baseline_pipe.fit(X_train_proc, y_train_final)
        y_pred_default = baseline_pipe.predict(X_val_proc)

        default_score = _compute_metric_value(
            y_true=y_val,
            y_pred=y_pred_default,
            metric_name=optimization_metric,
            n_classes=n_classes,
        )
        default_fold_scores.append(default_score)

        # Run hyperparameter optimization inside each inner fold
        opt_pipe = Pipeline([
            ("classifier", _get_model_by_name(model_name))
        ])

        search, _, _ = _build_search_object(
            pipe=opt_pipe,
            model_name=model_name,
            n_classes=n_classes,
            optimization_method=optimization_method,
            optimization_metric=optimization_metric,
            optimization_cv=optimization_cv,
            optimization_level=optimization_level,
            num_trials=num_trials,
            random_seed=random_seed,
        )

        if search is None:
            optimized_fold_scores.append(default_score)
            continue

        ssearch = _fit_search_with_optional_early_stopping(
            search,
            model_name,
            X_train_proc,
            y_train_final,
            random_seed=random_seed,
        )
        best_pipe = search.best_estimator_
        y_pred_best = best_pipe.predict(X_val_proc)

        best_score = _compute_metric_value(
            y_true=y_val,
            y_pred=y_pred_best,
            metric_name=optimization_metric,
            n_classes=n_classes,
        )
        optimized_fold_scores.append(best_score)

    # final refit on outer train only
    X_outer_train_proc, X_outer_test_proc, y_outer_train_final = _process_fold_data(
        X_train_raw=X_train_outer_raw,
        X_eval_raw=X_test_outer_raw,
        y_train=y_train_outer,
        preprocess=preprocess,
        use_feature_selection=use_feature_selection,
        selected_features=selected_features,
        use_balanced=use_balanced,
        balance_method=balance_method,
        balance_strategy=balance_strategy,
    )

    final_pipe = Pipeline([
        ("classifier", _get_model_by_name(model_name))
    ])

    final_search, scoring_name, param_space = _build_search_object(
        pipe=final_pipe,
        model_name=model_name,
        n_classes=n_classes,
        optimization_method=optimization_method,
        optimization_metric=optimization_metric,
        optimization_cv=optimization_cv,
        optimization_level=optimization_level,
        num_trials=num_trials,
        random_seed=random_seed,
    )

    best_params = {}
    optimization_score = None
    outer_default_score = None
    outer_best_score = None
    status = "success"

    # outer baseline
    outer_baseline = Pipeline([
        ("classifier", _get_model_by_name(model_name))
    ])
    outer_baseline.fit(X_outer_train_proc, y_outer_train_final)
    y_outer_default_pred = outer_baseline.predict(X_outer_test_proc)
    outer_default_score = _compute_metric_value(
        y_true=y_test_outer,
        y_pred=y_outer_default_pred,
        metric_name=optimization_metric,
        n_classes=n_classes,
    )

    if final_search is not None:
        final_search = _fit_search_with_optional_early_stopping(
            final_search,
            model_name,
            X_outer_train_proc,
            y_outer_train_final,
            random_seed=random_seed,
        )
        best_params = final_search.best_params_
        optimization_score = round(float(final_search.best_score_), 4)

        best_pipe = final_search.best_estimator_
        y_outer_best_pred = best_pipe.predict(X_outer_test_proc)
        outer_best_score = _compute_metric_value(
            y_true=y_test_outer,
            y_pred=y_outer_best_pred,
            metric_name=optimization_metric,
            n_classes=n_classes,
        )
    else:
        status = "no_param_space"
        outer_best_score = outer_default_score

    cv_default_mean = float(np.mean(default_fold_scores)) if default_fold_scores else outer_default_score
    cv_best_mean = float(np.mean(optimized_fold_scores)) if optimized_fold_scores else outer_best_score

    return {
        "model_name": model_name,
        # Scores used for optimization decision / comparison
        "default_score": round(float(cv_default_mean), 4),
        "best_score": round(float(cv_best_mean), 4),
        "improvement": round(float(cv_best_mean - cv_default_mean), 4),

        # Final outer test scores for reporting only
        "outer_default_score": round(float(outer_default_score), 4),
        "outer_best_score": round(float(outer_best_score), 4),
        "outer_improvement": round(float(outer_best_score - outer_default_score), 4),
        
        "best_params": best_params,
        "optimization_score": optimization_score,
        "optimization_status": status,
        "time_sec": round(float(time.time() - started_at), 3),
        "mode": "split_kfold",
        "cv_default_score": round(float(cv_default_mean), 4),
        "cv_best_score": round(float(cv_best_mean), 4),
        "scoring_name": scoring_name if final_search is not None else None,
        "param_space_size": int(len(param_space)) if isinstance(param_space, dict) else None,
    }
def _build_report_rows(model_results):
    rows = []

    for res in model_results:
        cm = res.get("cm") or {}

        rows.append({
            "ML ALGORITHMS": res.get("model_name"),
            "TN": cm.get("tn", "") if cm else "",
            "FP": cm.get("fp", "") if cm else "",
            "FN": cm.get("fn", "") if cm else "",
            "TP": cm.get("tp", "") if cm else "",
            "PRECISION": res.get("precision"),
            "RECALL": res.get("recall"),
            "F-MEASURE": res.get("f1"),
            "ACCURACY": res.get("accuracy"),
            "AUC_ROC": res.get("auc"),
            "OPTIMIZED": res.get("optimized"),
        })

    return rows

def _build_multiclass_confusion_breakdown_rows(model_results):
    rows = []

    for res in model_results or []:
        cm_matrix = res.get("cm_matrix") or []
        labels = res.get("cm_labels") or []

        if not cm_matrix:
            continue

        n_classes = len(cm_matrix)
        total = sum(sum(int(v or 0) for v in row) for row in cm_matrix)

        for class_index in range(n_classes):
            label = labels[class_index] if class_index < len(labels) else class_index
            tp = int(cm_matrix[class_index][class_index] or 0)
            fn = int(sum(int(v or 0) for j, v in enumerate(cm_matrix[class_index]) if j != class_index))
            fp = int(sum(int(row[class_index] or 0) for i, row in enumerate(cm_matrix) if i != class_index))
            tn = int(total - tp - fp - fn)

            rows.append({
                "MODEL": res.get("model_name"),
                "CLASS": label,
                "CLASS_INDEX": class_index,
                "TP": tp,
                "TN": tn,
                "FP": fp,
                "FN": fn,
            })

    return rows

def _get_recommended_xai_model(model_results):
    """
    Pick the best model for XAI from already trained models.
    Prefer tree-based explainable models if available.
    """
    if not model_results:
        return None

    preferred_order = [
        "XGBoost",
        "LightGBM",
        "CatBoost",
        "Random Forest",
        "Decision Tree",
    ]

    trained_names = [m.get("model_name") for m in model_results]

    for name in preferred_order:
        if name in trained_names:
            return name

    return trained_names[0] if trained_names else None
def _get_shap_supported_models():
    return {
        "Decision Tree",
        "Random Forest",
        "LightGBM",
        "CatBoost",
        # XGBoost is temporarily excluded from SHAP-supported models
    }
def _build_xai_setup_payload(training_context):
    if not training_context:
        return None

    model_results = training_context.get("model_results") or []
    available_models = [m.get("model_name") for m in model_results]
    recommended_model = _get_recommended_xai_model(model_results)

    # Collect class names and target mapping from trained artifacts
    class_names = []
    target_mapping = None
    artifacts = temp_data.get("trained_artifacts") or {}
    for mn in available_models:
        artifact = artifacts.get(mn)
        if not artifact:
            continue
        cn = artifact.get("class_names") or []
        if cn:
            class_names = [str(x) for x in cn]
            target_mapping = artifact.get("target_mapping")
            break

    # Fallback: get target mapping from column_encoding_mappings
    target_col = training_context.get("target")
    if not target_mapping and target_col:
        enc_mappings = temp_data.get("column_encoding_mappings") or {}
        target_mapping = enc_mappings.get(target_col)

    # Current dataset row count
    df = temp_data.get("current_df")
    n_rows = int(len(df)) if df is not None else None

    return {
        "target": training_context.get("target"),
        "available_models": available_models,
        "recommended_xai_model": recommended_model,
        "selected_feature_count": training_context.get("selected_feature_count", 0),
        "selected_features": training_context.get("selected_features") or [],
        "all_feature_count": training_context.get("all_feature_count"),
        "effective_feature_count": training_context.get("effective_feature_count"),
        "effective_feature_mode": training_context.get("effective_feature_mode"),
        "evaluation_mode": training_context.get("evaluation_mode"),
        "use_optimization": training_context.get("use_optimization", False),
        "n_classes": training_context.get("n_classes"),
        "class_names": class_names,
        "target_mapping": target_mapping,
        "n_rows": n_rows,
        "shap_supported_models": sorted(list(_get_shap_supported_models())),
        "lime_supported_models": available_models,
    }
    
def _get_model_by_name(model_name: str):
    """
    Returns a fresh model instance using its profile defaults.
    Always returns a NEW instance — safe for use inside loops.
    """
    profile = _get_model_profile(model_name)
    default_params = profile.get("default_params", {})

    if model_name == "Logistic Regression":
        return LogisticRegression(**default_params)
    
    if model_name == "SVM":
        return SVC(**default_params)
    
    if model_name == "KNN":
        return KNeighborsClassifier(**default_params)
    
    if model_name == "Naive Bayes":
        return GaussianNB(**default_params)
    
    if model_name == "Neural Network":
        return MLPClassifier(**default_params)
    
    if model_name == "Decision Tree":
        return DecisionTreeClassifier(**default_params)
    
    if model_name == "Random Forest":
        return RandomForestClassifier(**default_params)
    
    if model_name == "AdaBoost":
        return AdaBoostClassifier(**default_params)
    
    if model_name == "XGBoost":
        return XGBClassifier(**default_params)
    
    if model_name == "LightGBM":
        return lgb.LGBMClassifier(**default_params)
    
    if model_name == "CatBoost":
        return CatBoostClassifier(**default_params)

    return None


# ======================================================================
# SECTION 15 — EXPLAINABILITY (XAI) HELPERS
# ======================================================================
# Global and local model explanation methods:
#   15a. Permutation Importance Analysis (PIA)
#   15b. SHAP  — SHapley Additive exPlanations
#   15c. LIME  — Local Interpretable Model-agnostic Explanations
#   15d. DiCE  — Diverse Counterfactual Explanations
def _prepare_xai_training_data(df, training_context, model_name):
    target_column = training_context.get("target")
    if not target_column or target_column not in df.columns:
        raise ValueError("Invalid target in training context.")

    X_raw, y, le = _build_X_y_any(df, target_column)
    preprocess, _, _ = _build_preprocess_pipeline(df, target_column)

    mode = training_context.get("evaluation_mode", "split")
    selected_features = training_context.get("selected_features") or []
    use_feature_selection = bool(training_context.get("use_feature_selection", False))
    use_balanced = bool(training_context.get("used_balanced_data", False))
    balance_method = training_context.get("balancing_info")
    balance_strategy = "auto"

    if mode == "split":
        test_size = float(training_context.get("test_size") or 0.2)

        X_train_raw, X_test_raw, y_train, y_test = train_test_split(
            X_raw, y, test_size=test_size, stratify=y, random_state=42
        )

        X_train_proc = preprocess.fit_transform(X_train_raw)
        X_test_proc = preprocess.transform(X_test_raw)

        X_train_proc = pd.DataFrame(X_train_proc)
        X_test_proc = pd.DataFrame(X_test_proc)

        try:
            feature_names = list(preprocess.get_feature_names_out())
        except Exception:
            feature_names = [f"Feature_{i}" for i in range(X_train_proc.shape[1])]

        X_train_proc.columns = feature_names
        X_test_proc.columns = feature_names

        X_train_proc = _ensure_numeric_df(X_train_proc)
        X_test_proc = _ensure_numeric_df(X_test_proc)

        if use_feature_selection and selected_features:
            X_train_proc, X_test_proc = _filter_selected_features(
                X_train_proc,
                X_test_proc,
                preprocess=preprocess,
                selected_features=selected_features
            )

        if use_balanced and balance_method:
            X_train_proc, y_train = _apply_balance_method(
                X_train_proc, y_train, balance_method, balance_strategy
            )

        final_feature_names = list(X_train_proc.columns)

        return {
            "X_train": X_train_proc,
            "X_test": X_test_proc,
            "y_train": y_train,
            "y_test": y_test,
            "label_encoder": le,
            "feature_names": final_feature_names,
            "n_classes": int(len(np.unique(y))),
        }

    # If evaluation_mode is kfold, prepare the full processed dataset for global XAI only
    X_proc = preprocess.fit_transform(X_raw)
    X_proc = pd.DataFrame(X_proc)

    try:
        feature_names = list(preprocess.get_feature_names_out())
    except Exception:
        feature_names = [f"Feature_{i}" for i in range(X_proc.shape[1])]

    X_proc.columns = feature_names
    X_proc = _ensure_numeric_df(X_proc)

    if use_feature_selection and selected_features:
        X_proc, _ = _filter_selected_features(
            X_proc,
            None,
            preprocess=preprocess,
            selected_features=selected_features
        )

    if use_balanced and balance_method:
        X_proc, y = _apply_balance_method(X_proc, y, balance_method, balance_strategy)

    final_feature_names = list(X_proc.columns)

    return {
        "X_train": X_proc,
        "X_test": X_proc.copy(),
        "y_train": y,
        "y_test": y,
        "label_encoder": le,
        "feature_names": final_feature_names,
        "n_classes": int(len(np.unique(y))),
    }

# ------------------------------------------------------------
# 15a — Permutation Importance Analysis (PIA)
# ------------------------------------------------------------
def _run_permutation_importance(
    model,
    X_test,
    y_test,
    feature_names,
    model_name="model",
    n_repeats=30,
    n_classes=None,
    top_n=None,
):
    """
    Permutation Importance Analysis (PIA).
    Uses already-trained model and processed X_test.
    """

    out_dir = os.path.join(settings.MEDIA_ROOT, "xai", "pia")
    os.makedirs(out_dir, exist_ok=True)

    run_id = uuid.uuid4().hex[:10]
    safe_model_name = str(model_name).replace(" ", "_").replace("/", "_")

    bar_filename = f"{safe_model_name}_pia_bar_{run_id}.png"
    box_filename = f"{safe_model_name}_pia_box_{run_id}.png"
    excel_filename = f"{safe_model_name}_pia_summary_{run_id}.xlsx"

    bar_path = os.path.join(out_dir, bar_filename)
    box_path = os.path.join(out_dir, box_filename)
    excel_path = os.path.join(out_dir, excel_filename)

    bar_url = f"{settings.MEDIA_URL}xai/pia/{bar_filename}"
    box_url = f"{settings.MEDIA_URL}xai/pia/{box_filename}"
    excel_url = f"{settings.MEDIA_URL}xai/pia/{excel_filename}"

    # ===== Decide scoring =====
    y_series = pd.Series(y_test)
    class_dist = y_series.value_counts(normalize=True).to_dict()
    minority_ratio = float(min(class_dist.values())) if class_dist else 0.0

    if n_classes is None:
        n_classes = int(y_series.nunique())

    if n_classes == 2:
        scoring = "accuracy" if minority_ratio >= 0.35 else "f1"
    else:
        scoring = "accuracy" if minority_ratio >= 0.35 else "f1_weighted"

    balance_info = {
        "class_distribution": {str(k): float(v) for k, v in class_dist.items()},
        "minority_ratio": minority_ratio,
        "scoring_used": scoring,
        "reason": (
            "Target is balanced or close to balanced, so accuracy was used."
            if scoring == "accuracy"
            else "Target is imbalanced, so F1-based scoring was used."
        ),
    }

    # ===== Calculate PIA =====
    result = permutation_importance(
        estimator=model,
        X=X_test,
        y=y_test,
        n_repeats=n_repeats,
        random_state=42,
        n_jobs=1,
        scoring=scoring,
    )

    imp_mean = result.importances_mean
    imp_std = result.importances_std
    imp_all = result.importances

    n_features = min(len(feature_names), len(imp_mean))
    feat_array = np.array([str(f) for f in feature_names[:n_features]])
    imp_mean_slice = imp_mean[:n_features]
    imp_std_slice = imp_std[:n_features]
    imp_all_slice = imp_all[:n_features, :]

    order = np.argsort(-imp_mean_slice)

    feat_sorted = feat_array[order]
    imp_mean_sorted = imp_mean_slice[order]
    imp_std_sorted = imp_std_slice[order]
    imp_all_sorted = imp_all_slice[order, :]

    # ===== Build rows =====
    all_rows = []
    for rank, idx in enumerate(order, start=1):
        fname = str(feat_array[idx])
        importance = float(imp_mean_slice[idx])
        std = float(imp_std_slice[idx])

        all_rows.append({
            "rank": rank,
            "name": fname,
            "display_name": _display_name(fname),
            "importance": max(0.0, importance),
            "raw_importance": importance,
            "std": std,
        })

    if top_n is not None and top_n > 0:
        rows = all_rows[:top_n]
    else:
        rows = all_rows

    # ===== Bar plot =====
    plot_limit = min(30, len(feat_sorted))  # cap bar plot at 30 features

    feat_plot = feat_sorted[:plot_limit]
    imp_mean_plot = imp_mean_sorted[:plot_limit]
    imp_std_plot = imp_std_sorted[:plot_limit]
    imp_all_plot = imp_all_sorted[:plot_limit, :]

    n_feats = len(feat_plot)

    plt.figure(figsize=(9, max(6, 0.35 * n_feats)))
    y_pos = np.arange(n_feats)

    bar_values = np.maximum(0.0, imp_mean_plot)
    plt.barh(y_pos, bar_values, xerr=imp_std_plot)

    plt.yticks(y_pos, [_display_name(f) for f in feat_plot])
    plt.gca().invert_yaxis()
    plt.xlabel(f"Permutation importance — mean decrease in {scoring}")
    plt.title(f"{model_name} — PIA Global Feature Importance (Top {plot_limit})")
    plt.tight_layout()
    plt.savefig(bar_path, dpi=300, bbox_inches="tight")
    plt.close()

    # ===== Box plot =====
    _bp_w = max(10, n_feats * 0.7)
    _bp_h = max(6, n_feats * 0.32 + 2)
    _bp_fs = max(6, min(9, 9 - (n_feats - 15) // 10)) if n_feats > 15 else 9
    plt.figure(figsize=(_bp_w, _bp_h))
    plt.boxplot(
        imp_all_plot.T,
        vert=False,
        labels=[_display_name(f) for f in feat_plot],
    )
    plt.yticks(fontsize=_bp_fs)
    plt.xlabel(f"Permutation importance — decrease in {scoring}")
    plt.title(f"{model_name} — PIA Distribution per Feature (Top {plot_limit})")
    plt.tight_layout()
    plt.savefig(box_path, dpi=150, bbox_inches="tight")
    plt.close()

    # ===== Excel =====
    pia_df = pd.DataFrame(all_rows)
    pia_df["scoring_used"] = scoring
    pia_df["minority_ratio"] = minority_ratio

    pia_df.to_excel(
        excel_path,
        sheet_name="pia_global_importance",
        index=False
    )

    return {
        "rows": rows,
        "total_features": len(all_rows),
        "displayed_features": len(rows),
        "scoring": balance_info,
        "n_repeats": n_repeats,
        "plots": {
            "bar_plot": bar_url,
            "box_plot": box_url,
        },
        "downloads": {
            "bar_plot": bar_url,
            "box_plot": box_url,
            "excel": excel_url,
        },
    }

# ------------------------------------------------------------
# 15b — SHAP Analysis
# ------------------------------------------------------------
def _run_shap_analysis(
    model,
    preprocess,
    X_eval_raw,
    feature_names=None,
    model_name="model",
    numeric_features=None,
    categorical_features=None,
    max_samples=150,
    top_n=25,
    class_index=None,
):
    """
    SHAP Global Analysis.
    Uses already-trained model and fitted preprocess.
    Does NOT retrain.
    """
    out_dir = os.path.join(settings.MEDIA_ROOT, "xai", "shap")
    os.makedirs(out_dir, exist_ok=True)

    run_id = uuid.uuid4().hex[:10]
    safe_model_name = str(model_name).replace(" ", "_").replace("/", "_")

    bar_filename = f"{safe_model_name}_shap_bar_{run_id}.png"
    beeswarm_filename = f"{safe_model_name}_shap_beeswarm_{run_id}.png"
    excel_filename = f"{safe_model_name}_shap_summary_{run_id}.xlsx"

    bar_path = os.path.join(out_dir, bar_filename)
    beeswarm_path = os.path.join(out_dir, beeswarm_filename)
    excel_path = os.path.join(out_dir, excel_filename)

    bar_url = f"{settings.MEDIA_URL}xai/shap/{bar_filename}"
    beeswarm_url = f"{settings.MEDIA_URL}xai/shap/{beeswarm_filename}"
    excel_url = f"{settings.MEDIA_URL}xai/shap/{excel_filename}"

    clf = _unwrap_classifier(model)

    if len(X_eval_raw) > max_samples:
        X_raw_sample = X_eval_raw.sample(max_samples, random_state=42).reset_index(drop=True)
    else:
        X_raw_sample = X_eval_raw.reset_index(drop=True).copy()

    original_features = list(X_raw_sample.columns)

    if numeric_features is None:
        numeric_features = [
            c for c in original_features
            if pd.api.types.is_numeric_dtype(X_raw_sample[c])
        ]

    if categorical_features is None:
        categorical_features = [
            c for c in original_features
            if c not in numeric_features
        ]

    X_enc = preprocess.transform(X_raw_sample)

    if hasattr(X_enc, "toarray"):
        X_enc = X_enc.toarray()

    X_enc = np.asarray(X_enc)

    try:
        enc_feature_names = list(preprocess.get_feature_names_out())
    except Exception:
        enc_feature_names = [f"feature_{i}" for i in range(X_enc.shape[1])]

    # ======================================================
    # IMPORTANT: match the exact features used during training
    # Especially needed when Feature Selection is enabled.
    # ======================================================
    if feature_names is not None:
        wanted = [str(f) for f in feature_names]
        enc_feature_names_str = [str(f) for f in enc_feature_names]

        keep_idx = [
            enc_feature_names_str.index(f)
            for f in wanted
            if f in enc_feature_names_str
        ]

        if len(keep_idx) != len(wanted):
            missing = [
                f for f in wanted
                if f not in enc_feature_names_str
            ]
            raise ValueError(
                "SHAP feature selection mismatch: trained features do not match "
                f"preprocessed features. Missing: {missing[:10]}"
            )

        X_enc = X_enc[:, keep_idx]
        enc_feature_names = [enc_feature_names[i] for i in keep_idx]

    explainer = shap.TreeExplainer(clf)
    shap_values_all = explainer.shap_values(X_enc)

    classes_ = list(getattr(clf, "classes_", [0, 1]))

    # Use user-selected class if valid, otherwise default to class 1 (binary) or last class
    if class_index is not None and 0 <= class_index < len(classes_):
        explained_class_index = class_index
    elif len(classes_) == 2 and 1 in classes_:
        explained_class_index = classes_.index(1)
    else:
        explained_class_index = len(classes_) - 1

    if isinstance(shap_values_all, list):
        shap_arr = np.array(shap_values_all)
        shap_values = shap_arr[explained_class_index]
    else:
        shap_arr = np.array(shap_values_all)

        if shap_arr.ndim == 3:
            if shap_arr.shape[0] == X_enc.shape[0]:
                shap_values = shap_arr[:, :, explained_class_index]
            else:
                shap_values = shap_arr[explained_class_index]
        else:
            shap_values = shap_arr

    shap_values = np.asarray(shap_values)

    n_global = min(X_enc.shape[0], shap_values.shape[0], X_raw_sample.shape[0])
    X_raw_sample = X_raw_sample.iloc[:n_global].reset_index(drop=True)
    X_enc = X_enc[:n_global]
    shap_values = shap_values[:n_global]

    # ===== Case 1: OrdinalEncoder / passthrough =====
    if X_enc.shape[1] == len(enc_feature_names):
        if len(enc_feature_names) == X_enc.shape[1]:
            ordered_feature_names = list(enc_feature_names)
        else:
            ordered_feature_names = list(numeric_features) + list(categorical_features)

        feature_level_names = np.array(ordered_feature_names)
        feature_level_types = np.array([
            "numeric" if f in numeric_features else "categorical"
            for f in feature_level_names
        ])

        shap_feat = shap_values

        vals_feature_list = []
        for feat in feature_level_names:
            if feat in X_raw_sample.columns and feat in numeric_features:
                vals = pd.to_numeric(X_raw_sample[feat], errors="coerce")
                vals = vals.fillna(vals.mean() if not vals.dropna().empty else 0)
                vals_feature_list.append(vals.values)
            elif feat in X_raw_sample.columns:
                cats = X_raw_sample[feat].astype("category")
                vals_feature_list.append(cats.cat.codes.replace(-1, 0).values)
            else:
                vals_feature_list.append(np.zeros(len(X_raw_sample)))

        vals_feat = np.column_stack(vals_feature_list)

    # ===== Case 2: OneHotEncoder / expanded space =====
    else:
        feature_level_names = []
        feature_level_types = []
        shap_feature_list = []
        values_feature_list = []
        enc_feature_names_list = list(enc_feature_names)

        for feat in numeric_features:
            if feat not in X_raw_sample.columns:
                continue

            possible_names = [feat, f"num__{feat}"]
            idx = None

            for name in possible_names:
                if name in enc_feature_names_list:
                    idx = enc_feature_names_list.index(name)
                    break

            if idx is None:
                matches = [
                    i for i, n in enumerate(enc_feature_names_list)
                    if str(n).endswith(f"__{feat}") or str(n).endswith(feat)
                ]
                if matches:
                    idx = matches[0]

            if idx is None:
                continue

            vals = pd.to_numeric(X_raw_sample[feat], errors="coerce")
            vals = vals.fillna(vals.mean() if not vals.dropna().empty else 0)

            feature_level_names.append(feat)
            feature_level_types.append("numeric")
            shap_feature_list.append(shap_values[:, idx])
            values_feature_list.append(vals.values)

        for feat in categorical_features:
            if feat not in X_raw_sample.columns:
                continue

            idxs = []
            prefixes = [f"{feat}_", f"cat__{feat}_"]

            for prefix in prefixes:
                idxs = [
                    i for i, name in enumerate(enc_feature_names_list)
                    if str(name).startswith(prefix)
                ]
                if idxs:
                    break

            if not idxs:
                matches = [
                    i for i, name in enumerate(enc_feature_names_list)
                    if str(name) == feat
                ]
                idxs = matches

            if not idxs:
                continue

            shap_vec = np.sum(shap_values[:, idxs], axis=1)

            cats = X_raw_sample[feat].astype("category")
            cat_codes = cats.cat.codes.replace(-1, 0)

            feature_level_names.append(feat)
            feature_level_types.append("categorical")
            shap_feature_list.append(shap_vec)
            values_feature_list.append(cat_codes.values)

        if not shap_feature_list:
            raise ValueError("Could not map SHAP values back to original features.")

        shap_feat = np.column_stack(shap_feature_list)
        vals_feat = np.column_stack(values_feature_list)
        feature_level_names = np.array(feature_level_names)
        feature_level_types = np.array(feature_level_types)

    shap_abs_mean = np.mean(np.abs(shap_feat), axis=0)
    order = np.argsort(-shap_abs_mean)

    shap_feat_sorted = shap_feat[:, order]
    vals_feat_sorted = vals_feat[:, order]
    feature_names_sorted = feature_level_names[order]
    feature_types_sorted = feature_level_types[order]
    shap_abs_mean_sorted = shap_abs_mean[order]

    if top_n is None or top_n < 1:
        top_n = 25

    display_n = min(top_n, len(feature_names_sorted))

    shap_plot = shap_feat_sorted[:, :display_n]
    vals_plot = vals_feat_sorted[:, :display_n]
    names_plot = feature_names_sorted[:display_n]

    all_rows = []
    for rank, i in enumerate(range(len(feature_names_sorted)), start=1):
        fname = str(feature_names_sorted[i])
        all_rows.append({
            "rank": rank,
            "name": fname,
            "display_name": _display_name(fname),
            "type": str(feature_types_sorted[i]),
            "importance": float(shap_abs_mean_sorted[i]),
        })

    rows = all_rows[:display_n]

    # ===== Bar plot =====
    plt.figure(figsize=(9, max(6, 0.35 * display_n)))

    shap.summary_plot(
        shap_plot,
        features=vals_plot,
        feature_names=[_display_name(f) for f in names_plot],
        plot_type="bar",
        max_display=display_n,
        sort=False,
        show=False,
    )

    plt.xlabel("mean(|SHAP value|)")
    plt.title(f"{model_name} — SHAP Global Importance (Top {display_n})")
    plt.tight_layout()
    plt.savefig(bar_path, dpi=300, bbox_inches="tight")
    plt.close()

    # ===== Beeswarm plot =====
    plt.figure(figsize=(9, max(6, 0.35 * display_n)))

    shap.summary_plot(
        shap_plot,
        features=vals_plot,
        feature_names=[_display_name(f) for f in names_plot],
        max_display=display_n,
        sort=False,
        show=False,
    )

    plt.xlabel("SHAP value (impact on model output)")
    plt.title(f"{model_name} — SHAP Beeswarm (Top {display_n})")
    plt.tight_layout()
    plt.savefig(beeswarm_path, dpi=300, bbox_inches="tight")
    plt.close()

    # ===== Excel report =====
    global_importance_df = pd.DataFrame(all_rows)

    numeric_rows = []
    feat_to_idx = {name: i for i, name in enumerate(feature_level_names)}

    for feat in numeric_features:
        if feat not in feat_to_idx or feat not in X_raw_sample.columns:
            continue

        j = feat_to_idx[feat]
        shap_series = pd.Series(shap_feat[:, j])
        vals = pd.to_numeric(X_raw_sample[feat], errors="coerce")

        pos_vals = vals[shap_series > 0].dropna()
        neg_vals = vals[shap_series < 0].dropna()

        def _quantiles(series):
            if series.empty:
                return (np.nan, np.nan, np.nan, np.nan, np.nan)

            q25, q50, q75 = series.quantile([0.25, 0.5, 0.75])

            return (
                float(series.min()),
                float(q25),
                float(q50),
                float(q75),
                float(series.max()),
            )

        p_min, p_q25, p_q50, p_q75, p_max = _quantiles(pos_vals)
        n_min, n_q25, n_q50, n_q75, n_max = _quantiles(neg_vals)

        if not pos_vals.empty and not neg_vals.empty:
            mean_pos = float(pos_vals.mean())
            mean_neg = float(neg_vals.mean())

            if mean_pos > mean_neg:
                direction_comment = "high_values_push_explained_class"
            elif mean_pos < mean_neg:
                direction_comment = "low_values_push_explained_class"
            else:
                direction_comment = "mixed"
        else:
            direction_comment = "insufficient_data"

        vals_filled = vals.fillna(vals.mean() if not vals.dropna().empty else 0)

        if vals_filled.std() > 0 and shap_series.std() > 0:
            corr = float(np.corrcoef(vals_filled.values, shap_series.values)[0, 1])
        else:
            corr = np.nan

        numeric_rows.append({
            "feature": feat,
            "mean_abs_SHAP": float(shap_series.abs().mean()),
            "corr(value_vs_SHAP)": corr,
            "explained_class_min": p_min,
            "explained_class_q25": p_q25,
            "explained_class_q50": p_q50,
            "explained_class_q75": p_q75,
            "explained_class_max": p_max,
            "opposite_class_min": n_min,
            "opposite_class_q25": n_q25,
            "opposite_class_q50": n_q50,
            "opposite_class_q75": n_q75,
            "opposite_class_max": n_max,
            "main_interval_explained_class": (
                f"[{p_q25:.3f}, {p_q75:.3f}]" if not np.isnan(p_q25) else ""
            ),
            "main_interval_opposite_class": (
                f"[{n_q25:.3f}, {n_q75:.3f}]" if not np.isnan(n_q25) else ""
            ),
            "direction_comment": direction_comment,
        })

    numeric_ranges_df = pd.DataFrame(numeric_rows)

    cat_rows = []
    for feat in categorical_features:
        if feat not in feat_to_idx or feat not in X_raw_sample.columns:
            continue

        j = feat_to_idx[feat]
        shap_series = pd.Series(shap_feat[:, j])
        cats = X_raw_sample[feat].astype(str)

        for cat_val in sorted(cats.unique()):
            mask = cats == cat_val

            if not mask.any():
                continue

            mean_shap = float(shap_series[mask].mean())

            if mean_shap > 0:
                direction = "towards_explained_class"
            elif mean_shap < 0:
                direction = "towards_opposite_class"
            else:
                direction = "neutral"

            cat_rows.append({
                "feature": feat,
                "category": cat_val,
                "mean_shap": mean_shap,
                "direction": direction,
            })

    cat_direction_df = pd.DataFrame(cat_rows)

    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        global_importance_df.to_excel(
            writer,
            sheet_name="global_feature_importance",
            index=False,
        )

        if not numeric_ranges_df.empty:
            numeric_ranges_df.to_excel(
                writer,
                sheet_name="numeric_value_ranges",
                index=False,
            )

        if not cat_direction_df.empty:
            cat_direction_df.to_excel(
                writer,
                sheet_name="categorical_value_directions",
                index=False,
            )

    return {
        "global_importance": rows,
        "total_features": len(all_rows),
        "displayed_features": len(rows),
        "class_explained": {
            "classes": [str(c) for c in classes_],
            "explained_class_index": int(explained_class_index),
            "explained_class": str(classes_[explained_class_index]) if classes_ else None,
        },
        "plots": {
            "bar_plot": bar_url,
            "beeswarm_plot": beeswarm_url,
        },
        "downloads": {
            "bar_plot": bar_url,
            "beeswarm_plot": beeswarm_url,
            "excel": excel_url,
        },
    }


# ------------------------------------------------------------
# 15c — LIME Analysis
# ------------------------------------------------------------
def _run_lime_global(
    model,
    X_train,
    X_eval,
    X_eval_raw,
    feature_names,
    class_names,
    numeric_features,
    categorical_features,
    model_name="model",
    n_samples=300,
    top_n=20,
    num_features_per_explanation=None,
    random_state=42,
    target_class_index=None,
):
    """
    Global LIME analysis.

    Picks `n_samples` rows from X_eval, runs LIME on each one explaining the
    positive class, then aggregates absolute contributions to produce a global
    feature importance ranking.

    Outputs a bar chart and an Excel file with 3 sheets:
      - global feature importance
      - numeric value ranges (which value ranges push class 1 vs class 0)
      - categorical value directions (which categories push class 1 vs class 0)
    """
    out_dir = os.path.join(settings.MEDIA_ROOT, "xai", "lime")
    os.makedirs(out_dir, exist_ok=True)

    run_id = uuid.uuid4().hex[:10]
    safe_model_name = str(model_name).replace(" ", "_").replace("/", "_")

    bar_filename = f"{safe_model_name}_lime_global_bar_{run_id}.png"
    excel_filename = f"{safe_model_name}_lime_global_summary_{run_id}.xlsx"

    bar_path = os.path.join(out_dir, bar_filename)
    excel_path = os.path.join(out_dir, excel_filename)

    bar_url = f"{settings.MEDIA_URL}xai/lime/{bar_filename}"
    excel_url = f"{settings.MEDIA_URL}xai/lime/{excel_filename}"

    # ===== Decide positive class =====
    clf = _unwrap_classifier(model)
    classes_ = list(getattr(clf, "classes_", [0, 1]))

    # Use user-selected class if valid, otherwise default to class 1 or last
    if target_class_index is not None and 0 <= target_class_index < len(classes_):
        pos_class_index = target_class_index
    elif 1 in classes_:
        pos_class_index = classes_.index(1)
    else:
        pos_class_index = len(classes_) - 1

    # ===== Pick samples =====
    n_total = len(X_eval)
    if n_total == 0:
        raise ValueError("No samples available for global LIME analysis.")

    n_explain = min(int(n_samples), n_total)
    rng = np.random.RandomState(random_state)
    sample_idx = rng.choice(n_total, size=n_explain, replace=False)

    X_lime_sample = X_eval.iloc[sample_idx].reset_index(drop=True)

    # raw values used only for value range interpretation in Excel sheets
    if X_eval_raw is not None and len(X_eval_raw) >= n_total:
        X_raw_sample = X_eval_raw.iloc[sample_idx].reset_index(drop=True)
    else:
        X_raw_sample = X_lime_sample.copy()

    feature_cols = [str(f) for f in feature_names]
    n_features = len(feature_cols)

    # ===== Predict_fn wrapper (DataFrame so pipelines/CatBoost behave) =====
    def _predict_proba_wrapper(arr):
        arr = np.asarray(arr, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        df_in = pd.DataFrame(arr, columns=feature_cols)
        return model.predict_proba(df_in)

    # ===== Build explainer on the training distribution =====
    explainer = LimeTabularExplainer(
        training_data=np.asarray(X_train, dtype=float),
        feature_names=feature_cols,
        class_names=[str(c) for c in class_names],
        mode="classification",
        discretize_continuous=True,
        random_state=random_state,
    )

    # ===== Loop over samples =====
    if num_features_per_explanation is None:
        num_features_per_explanation = n_features

    lime_contribs = np.zeros((n_explain, n_features), dtype=float)

    for row_pos in range(n_explain):
        instance = X_lime_sample.iloc[row_pos].values

        try:
            exp = explainer.explain_instance(
                data_row=instance,
                predict_fn=_predict_proba_wrapper,
                labels=[pos_class_index],
                num_features=int(num_features_per_explanation),
            )

            exp_map = exp.as_map()
            if pos_class_index in exp_map:
                for feat_idx, weight in exp_map[pos_class_index]:
                    if 0 <= feat_idx < n_features:
                        lime_contribs[row_pos, feat_idx] = float(weight)
        except Exception:
            # one bad sample shouldn't kill the whole batch
            continue

    # ===== Aggregate =====
    lime_abs_mean = np.mean(np.abs(lime_contribs), axis=0)

    order = np.argsort(-lime_abs_mean)
    feat_array = np.array(feature_cols)
    feat_sorted = feat_array[order]
    lime_abs_mean_sorted = lime_abs_mean[order]

    # ===== Ranked rows =====
    all_rows = []
    for rank, idx in enumerate(order, start=1):
        fname = str(feat_array[idx])
        all_rows.append({
            "rank": rank,
            "name": fname,
            "display_name": _display_name(fname),
            "type": "numeric" if fname in (numeric_features or []) else "categorical",
            "importance": float(lime_abs_mean[idx]),
        })

    if top_n is None or top_n < 1:
        top_n = 20
    display_n = min(top_n, len(all_rows))
    rows = all_rows[:display_n]

    # ===== Bar plot =====
    plot_limit = min(int(top_n), len(feat_sorted))
    feat_plot = feat_sorted[:plot_limit]
    imp_plot = lime_abs_mean_sorted[:plot_limit]

    plt.figure(figsize=(9, max(6, 0.35 * plot_limit)))
    y_pos = np.arange(plot_limit)
    plt.barh(y_pos, imp_plot)
    plt.yticks(y_pos, [_display_name(f) for f in feat_plot])
    plt.gca().invert_yaxis()
    plt.xlabel("mean(|LIME contribution|)")
    plt.title(f"{model_name} — LIME Global Feature Importance (Top {plot_limit})")
    plt.tight_layout()
    plt.savefig(bar_path, dpi=300, bbox_inches="tight")
    plt.close()

    # ===== Excel: 3 sheets =====
    global_importance_df = pd.DataFrame(all_rows)

    # Sheet 2: numeric value ranges
    numeric_rows = []
    feat_to_idx = {name: i for i, name in enumerate(feature_cols)}

    for feat in (numeric_features or []):
        if feat not in feat_to_idx or feat not in X_raw_sample.columns:
            continue

        j = feat_to_idx[feat]
        lime_series = pd.Series(lime_contribs[:, j])
        vals = pd.to_numeric(X_raw_sample[feat], errors="coerce")

        pos_vals = vals[lime_series > 0].dropna()
        neg_vals = vals[lime_series < 0].dropna()

        def _quantiles(series):
            if series.empty:
                return (np.nan, np.nan, np.nan, np.nan, np.nan)
            q25, q50, q75 = series.quantile([0.25, 0.5, 0.75])
            return (
                float(series.min()),
                float(q25),
                float(q50),
                float(q75),
                float(series.max()),
            )

        c1_min, c1_q25, c1_q50, c1_q75, c1_max = _quantiles(pos_vals)
        c0_min, c0_q25, c0_q50, c0_q75, c0_max = _quantiles(neg_vals)

        if not pos_vals.empty and not neg_vals.empty:
            mean_pos = float(pos_vals.mean())
            mean_neg = float(neg_vals.mean())
            if mean_pos > mean_neg:
                direction_comment = "high_values_push_explained_class"
            elif mean_pos < mean_neg:
                direction_comment = "low_values_push_explained_class"
            else:
                direction_comment = "mixed"
        else:
            direction_comment = "insufficient_data"

        vals_filled = vals.fillna(vals.mean() if not vals.dropna().empty else 0)

        if vals_filled.std() > 0 and lime_series.std() > 0:
            corr = float(np.corrcoef(vals_filled.values, lime_series.values)[0, 1])
        else:
            corr = np.nan

        numeric_rows.append({
            "feature": feat,
            "mean_abs_LIME": float(lime_series.abs().mean()),
            "corr(value_vs_LIME)": corr,
            "explained_class_min": c1_min,
            "explained_class_q25": c1_q25,
            "explained_class_q50": c1_q50,
            "explained_class_q75": c1_q75,
            "explained_class_max": c1_max,
            "opposite_class_min": c0_min,
            "opposite_class_q25": c0_q25,
            "opposite_class_q50": c0_q50,
            "opposite_class_q75": c0_q75,
            "opposite_class_max": c0_max,
            "main_interval_explained_class": (
                f"[{c1_q25:.3f}, {c1_q75:.3f}]" if not np.isnan(c1_q25) else ""
            ),
            "main_interval_opposite_class": (
                f"[{c0_q25:.3f}, {c0_q75:.3f}]" if not np.isnan(c0_q25) else ""
            ),
            "direction_comment": direction_comment,
        })

    numeric_ranges_df = pd.DataFrame(numeric_rows)

    # Sheet 3: categorical value directions
    cat_rows = []
    for feat in (categorical_features or []):
        if feat not in feat_to_idx or feat not in X_raw_sample.columns:
            continue

        j = feat_to_idx[feat]
        lime_series = pd.Series(lime_contribs[:, j])
        cats = X_raw_sample[feat].astype(str)

        for cat_val in sorted(cats.unique()):
            mask = (cats == cat_val)
            if not mask.any():
                continue

            mean_lime = float(lime_series[mask].mean())

            if mean_lime > 0:
                direction = "towards_explained_class"
            elif mean_lime < 0:
                direction = "towards_opposite_class"
            else:
                direction = "neutral"

            cat_rows.append({
                "feature": feat,
                "category": cat_val,
                "mean_lime": mean_lime,
                "direction": direction,
            })

    cat_direction_df = pd.DataFrame(cat_rows)

    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        global_importance_df.to_excel(
            writer, sheet_name="lime_global_feature_importance", index=False
        )
        if not numeric_ranges_df.empty:
            numeric_ranges_df.to_excel(
                writer, sheet_name="lime_numeric_value_ranges", index=False
            )
        if not cat_direction_df.empty:
            cat_direction_df.to_excel(
                writer, sheet_name="lime_categorical_value_directions", index=False
            )

    return {
        "global_importance": rows,
        "total_features": len(all_rows),
        "displayed_features": len(rows),
        "n_samples_explained": int(n_explain),
        "class_explained": {
            "classes": [str(c) for c in classes_],
            "explained_class_index": int(pos_class_index),
            "explained_class": (
                str(classes_[pos_class_index]) if classes_ else None
            ),
        },
        "plots": {
            "bar_plot": bar_url,
        },
        "downloads": {
            "bar_plot": bar_url,
            "excel": excel_url,
        },
    }


def _run_lime_local(
    model,
    X_train,
    X_eval,
    X_eval_raw,
    feature_names,
    class_names,
    sample_index,
    model_name="model",
    top_n=20,
    target_label_index=None,
    num_samples=5000,
    random_state=42,
):
    """
    LIME local explanation for a single sample.

    Returns the contributions plus a colored bar chart showing how each feature
    pushed the prediction toward / away from the explained class.
    """
    if len(X_eval) == 0:
        raise ValueError("No samples available for LIME analysis.")

    sample_index = int(sample_index)
    if sample_index < 0 or sample_index >= len(X_eval):
        raise ValueError(
            f"sample_index must be between 0 and {len(X_eval) - 1}."
        )

    if not hasattr(model, "predict_proba"):
        raise ValueError(
            "Selected model does not support predict_proba, which is required for LIME."
        )

    out_dir = os.path.join(settings.MEDIA_ROOT, "xai", "lime")
    os.makedirs(out_dir, exist_ok=True)

    run_id = uuid.uuid4().hex[:10]
    safe_model_name = str(model_name).replace(" ", "_").replace("/", "_")

    bar_filename = f"{safe_model_name}_lime_local_sample{sample_index}_{run_id}.png"
    excel_filename = f"{safe_model_name}_lime_local_sample{sample_index}_{run_id}.xlsx"

    bar_path = os.path.join(out_dir, bar_filename)
    excel_path = os.path.join(out_dir, excel_filename)

    bar_url = f"{settings.MEDIA_URL}xai/lime/{bar_filename}"
    excel_url = f"{settings.MEDIA_URL}xai/lime/{excel_filename}"

    feature_cols = [str(f) for f in feature_names]
    n_features = len(feature_cols)

    X_train_np = np.asarray(X_train, dtype=float)
    X_eval_np = np.asarray(X_eval, dtype=float)

    def _predict_proba_wrapper(arr):
        arr = np.asarray(arr, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        df_in = pd.DataFrame(arr, columns=feature_cols)
        return model.predict_proba(df_in)

    instance = X_eval_np[sample_index]

    # ===== predict for this sample =====
    pred_proba = _predict_proba_wrapper(instance.reshape(1, -1))[0]
    predicted_class_index = int(np.argmax(pred_proba))
    predicted_class_name = (
        str(class_names[predicted_class_index])
        if predicted_class_index < len(class_names)
        else str(predicted_class_index)
    )

    # ===== which class to explain =====
    if target_label_index is None:
        explained_class_index = predicted_class_index
    else:
        try:
            explained_class_index = int(target_label_index)
        except (TypeError, ValueError):
            raise ValueError("target_label_index must be an integer.")
        if explained_class_index < 0 or explained_class_index >= len(class_names):
            raise ValueError(
                f"target_label_index must be between 0 and {len(class_names) - 1}."
            )

    explained_class_name = (
        str(class_names[explained_class_index])
        if explained_class_index < len(class_names)
        else str(explained_class_index)
    )

    # ===== explainer =====
    explainer = LimeTabularExplainer(
        training_data=X_train_np,
        feature_names=feature_cols,
        class_names=[str(c) for c in class_names],
        mode="classification",
        discretize_continuous=True,
        random_state=random_state,
    )

    if top_n is None or top_n < 1:
        top_n = 20

    exp = explainer.explain_instance(
        data_row=instance,
        predict_fn=_predict_proba_wrapper,
        labels=(explained_class_index,),
        num_features=int(top_n),
        num_samples=int(num_samples),
    )

    # local fidelity (R^2 of LIME's local linear model)
    try:
        local_r2 = float(exp.score)
    except Exception:
        local_r2 = None

    # ===== raw values for display =====
    original_value_map = {}
    if X_eval_raw is not None and len(X_eval_raw) > sample_index:
        raw_row = X_eval_raw.iloc[sample_index]
        for col in X_eval_raw.columns:
            val = raw_row[col]
            if pd.isna(val):
                original_value_map[str(col)] = None
            else:
                original_value_map[str(col)] = (
                    val.item() if hasattr(val, "item") else val
                )

    # ===== contributions for the explained class =====
    exp_map = exp.as_map()
    pairs_idx = exp_map.get(explained_class_index, [])

    list_pairs = exp.as_list(label=explained_class_index)

    contributions = []
    for (feat_idx, weight), (rule_str, _) in zip(pairs_idx, list_pairs):
        if 0 <= feat_idx < n_features:
            feat_name = feature_cols[feat_idx]
        else:
            feat_name = str(rule_str)

        raw_value = original_value_map.get(feat_name)
        if raw_value is None and X_eval_raw is not None:
            raw_candidates = [
                str(c) for c in X_eval_raw.columns
                if feat_name == str(c) or feat_name.startswith(str(c) + "_")
            ]
            if raw_candidates:
                best_raw = max(raw_candidates, key=len)
                raw_value = original_value_map.get(best_raw)

        contributions.append({
            "feature": feat_name,
            "display_feature": _display_name(feat_name),
            "rule": str(rule_str),
            "weight": float(weight),
            "value": raw_value,
            "direction": (
                "towards_explained_class"
                if float(weight) > 0
                else "away_from_explained_class"
            ),
        })

    # ===== bar chart =====
    plt.figure(figsize=(9, max(5, 0.4 * max(1, len(contributions)))))
    weights = [c["weight"] for c in contributions]
    labels = [c["display_feature"] for c in contributions]
    colors = ["#2E86DE" if w > 0 else "#E74C3C" for w in weights]

    y_pos = np.arange(len(contributions))
    plt.barh(y_pos, weights[::-1], color=colors[::-1])
    plt.yticks(y_pos, labels[::-1])
    plt.axvline(x=0, color="black", linewidth=0.6)
    plt.xlabel(f"Contribution to '{explained_class_name}'")
    plt.title(
        f"{model_name} — LIME Local Explanation\n"
        f"Sample #{sample_index} — Predicted: {predicted_class_name}"
    )
    plt.tight_layout()
    plt.savefig(bar_path, dpi=300, bbox_inches="tight")
    plt.close()


    # ===== Build Excel report =====
    # Sheet 1: summary about this sample and prediction
    summary_rows = [
        {"key": "sample_index", "value": int(sample_index)},
        {"key": "model", "value": str(model_name)},
        {"key": "predicted_class", "value": str(predicted_class_name)},
        {"key": "predicted_class_index", "value": int(predicted_class_index)},
        {"key": "explained_class", "value": str(explained_class_name)},
        {"key": "explained_class_index", "value": int(explained_class_index)},
        {"key": "local_r2", "value": (None if local_r2 is None else float(local_r2))},
        {"key": "num_features_explained", "value": int(len(contributions))},
    ]
    summary_df = pd.DataFrame(summary_rows)

    # Sheet 2: predicted probabilities for every class
    proba_rows = []
    for i, p in enumerate(pred_proba):
        proba_rows.append({
            "class_index": int(i),
            "class_name": (
                str(class_names[i]) if i < len(class_names) else str(i)
            ),
            "probability": float(p),
        })
    proba_df = pd.DataFrame(proba_rows)

    # Sheet 3: per-feature contributions (the heart of the explanation)
    contrib_rows = []
    for rank, c in enumerate(contributions, start=1):
        contrib_rows.append({
            "rank": rank,
            "feature": c.get("feature"),
            "display_feature": c.get("display_feature"),
            "rule": c.get("rule"),
            "value_in_sample": c.get("value"),
            "weight": c.get("weight"),
            "direction": c.get("direction"),
            "abs_weight": abs(float(c.get("weight", 0.0))),
        })
    contrib_df = pd.DataFrame(contrib_rows)

    # Sheet 4: raw values of this sample (so the explanation is self-contained)
    raw_rows = []
    if X_eval_raw is not None and len(X_eval_raw) > sample_index:
        raw_row = X_eval_raw.iloc[sample_index]
        for col in X_eval_raw.columns:
            v = raw_row[col]
            raw_rows.append({
                "feature": str(col),
                "display_name": _display_name(str(col)),
                "value": (None if pd.isna(v) else (v.item() if hasattr(v, "item") else v)),
            })
    raw_values_df = pd.DataFrame(raw_rows)

    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="summary", index=False)
        proba_df.to_excel(writer, sheet_name="class_probabilities", index=False)

        if not contrib_df.empty:
            contrib_df.to_excel(writer, sheet_name="feature_contributions", index=False)

        if not raw_values_df.empty:
            raw_values_df.to_excel(writer, sheet_name="sample_raw_values", index=False)
            
    # ===== end Excel =====

    probabilities = [
        {
            "class_index": i,
            "class_name": (
                str(class_names[i]) if i < len(class_names) else str(i)
            ),
            "probability": float(pred_proba[i]),
        }
        for i in range(len(pred_proba))
    ]

    return {
        "sample_index": sample_index,
        "predicted_class_index": predicted_class_index,
        "predicted_class_name": predicted_class_name,
        "explained_class_index": explained_class_index,
        "explained_class_name": explained_class_name,
        "probabilities": probabilities,
        "contributions": contributions,
        "local_r2": local_r2,
        "plots": {
            "bar_plot": bar_url,
        },
        "downloads": {
            "bar_plot": bar_url,
            "excel": excel_url,
        },
    }



# ------------------------------------------------------------
# 15d — DiCE (Diverse Counterfactual Explanations)
# ------------------------------------------------------------
def _get_top_dice_features(training_context, model_name, fallback_feature_names, top_n=15):
    last_xai_results = temp_data.get("last_xai_results") or {}
    model_xai = last_xai_results.get(model_name) or {}

    shap_rows = (
        model_xai.get("results", {})
        .get("shap", {})
        .get("global_importance", [])
    )

    if shap_rows:
        names = [str(x["name"]) for x in shap_rows[:top_n] if x.get("name")]
        if names:
            return names

    selected_features = training_context.get("selected_features") or []
    if selected_features:
        return [str(x) for x in selected_features[:top_n]]

    return [str(x) for x in fallback_feature_names[:top_n]]


def _prepare_raw_split_data(df, training_context):
    target_column = training_context.get("target")
    if not target_column or target_column not in df.columns:
        raise ValueError("Invalid target in training context.")

    work_df = df.dropna(subset=[target_column]).copy()

    X_raw = work_df.drop(columns=[target_column]).copy()
    y_raw = work_df[target_column].astype(str).reset_index(drop=True)

    mode = training_context.get("evaluation_mode", "split")
    test_size = float(training_context.get("test_size") or 0.2)

    if mode == "split":
        X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(
            X_raw,
            y_raw,
            test_size=test_size,
            stratify=y_raw,
            random_state=42
        )
        return (
            X_train_raw.reset_index(drop=True),
            X_test_raw.reset_index(drop=True),
            y_train_raw.reset_index(drop=True),
            y_test_raw.reset_index(drop=True),
        )

    return (
        X_raw.reset_index(drop=True),
        X_raw.reset_index(drop=True),
        y_raw.reset_index(drop=True),
        y_raw.reset_index(drop=True),
    )


def _predict_sample_label(model, row_df, class_names):
    pred_idx = int(model.predict(row_df)[0])

    if pred_idx < len(class_names):
        return pred_idx, str(class_names[pred_idx])

    return pred_idx, str(pred_idx)
def _get_dice_permitted_range():
    return {
        "Product_CD34_UL": [100, 60000],
        "Collection_Days": [1, 5],
        "Patient_Weight": [40, 150],
        "Peripheral_CD34": [1, 500],
        "Product_CD34_Percent": [0.01, 100],
        "%34-45 CANLILIK": [70, 100],
        "Total_Blood_Volume": [3000, 9000],
        "Pre_WBC": [3, 20],
        "Procedure_Duration": [1, 6],
        "Product_Volume": [50, 400],
        "Processed_Blood_Volume": [2000, 15000],
        "Product_TNC": [1e7, 1e10],
        "Donor_BMI": [16, 45],
        "Product_RBC_mL": [0, 300],
        "Pre_HB": [8, 18],
    }


def _get_dice_int_like_cols():
    return [
        "Collection_Days",
        "Product_Volume",
        "Processed_Blood_Volume",
        "Product_RBC_mL",
    ]


def _sanitize_permitted_range(X_raw, permitted_range, int_cols):
    pr = permitted_range.copy()

    for c, rng in list(pr.items()):
        if c not in X_raw.columns:
            pr.pop(c, None)
            continue

        lo, hi = rng

        if pd.isna(lo) or pd.isna(hi):
            if pd.api.types.is_numeric_dtype(X_raw[c]):
                lo = float(np.nanmin(X_raw[c].values))
                hi = float(np.nanmax(X_raw[c].values))
            else:
                pr.pop(c, None)
                continue

        if hi < lo:
            lo, hi = hi, lo

        if pd.api.types.is_numeric_dtype(X_raw[c]):
            q_lo = float(X_raw[c].quantile(0.01))
            q_hi = float(X_raw[c].quantile(0.99))
            lo = max(lo, q_lo)
            hi = min(hi, q_hi)

        if c in int_cols:
            lo = int(np.floor(lo))
            hi = int(np.ceil(hi))
            if hi == lo:
                hi = lo + 1
        else:
            if hi == lo:
                eps = 1e-6 if lo == 0 else abs(lo) * 1e-6
                lo -= eps
                hi += eps

        pr[c] = [lo, hi]

    return pr
def _build_dice_changed_features(cf_row, orig_row, feats):
    changed = []

    for c in feats:
        if c not in cf_row.index or c not in orig_row.index:
            continue

        old_val = orig_row[c]
        new_val = cf_row[c]

        if pd.isna(old_val) and pd.isna(new_val):
            continue

        if old_val != new_val:
            delta = None
            if pd.api.types.is_number(old_val) and pd.api.types.is_number(new_val):
                delta = float(new_val - old_val)

            changed.append({
                "feature": str(c),
                "from_value": old_val.item() if hasattr(old_val, "item") else old_val,
                "to_value": new_val.item() if hasattr(new_val, "item") else new_val,
                "delta": delta,
            })

    return changed


# ------------------------------------------------------

# =========================================================
# DiCE — HYBRID COUNTERFACTUAL EXPLANATIONS (FINAL)
# =========================================================
# Design principles:
# - Same-model SHAP ranking (with PIA / feature_ranking fallback)
# - User-selected actionable features only
# - 3-layer bounds (realistic Q05-Q95 → hard outlier bounds → never violate)
# - Manual bounds override realistic, but never escape hard bounds
# - Beam search (no exhaustive)
# - Smart step sizes (integer/float/categorical)
# - Sort: num_changes → confidence → plausibility → magnitude


def _get_feature_ranking_for_model(model_name, fallback_features, top_n=None):
    """
    Get feature importance ranking for a model, with cross-model fallback.

    Priority:
      1. SHAP for the exact model
      2. PIA for the exact model
      3. SHAP from any other model (cross-model fallback)
      4. PIA from any other model (cross-model fallback)
      5. Alphabetical fallback

    Partial SHAP/PIA rankings (e.g. top-25 only) are completed with the
    remaining features appended in alphabetical order so no feature is lost.

    Returns:
        (ranked_names, source, source_model_name)
        source is one of: "shap", "pia", "shap_other_model", "pia_other_model", "fallback"
        source_model_name is the model the ranking came from (None for fallback)
    """
    last_xai = temp_data.get("last_xai_results") or {}
    shap_list = last_xai.get("shap") or []
    pia_list  = last_xai.get("pia")  or []

    all_features = [str(f) for f in fallback_features]

    def _extract_shap_names(entry):
        result = (entry.get("result") or {})
        rows = result.get("global_importance") or []
        return [str(r["name"]) for r in rows if r.get("name")]

    def _extract_pia_names(entry):
        result = (entry.get("result") or {})
        rows = result.get("rows") or []
        return [str(r["name"]) for r in rows if r.get("name")]

    def _merge(ranked_raw, all_feats):
        """Prepend ranked features (mapped to raw), append remaining in alpha order."""
        mapped = _map_processed_features_to_raw(ranked_raw, all_feats)
        seen = set(mapped)
        remaining = sorted(f for f in all_feats if f not in seen)
        return mapped + remaining

    # 1. SHAP — same model
    shap_entry = next((e for e in shap_list if e.get("model_name") == model_name), None)
    if shap_entry:
        names = _extract_shap_names(shap_entry)
        if names:
            merged = _merge(names, all_features)
            result = merged[:top_n] if top_n else merged
            return result, "shap", model_name

    # 2. PIA — same model
    pia_entry = next((e for e in pia_list if e.get("model_name") == model_name), None)
    if pia_entry:
        names = _extract_pia_names(pia_entry)
        if names:
            merged = _merge(names, all_features)
            result = merged[:top_n] if top_n else merged
            return result, "pia", model_name

    # 3. SHAP — any other model (use most recent entry)
    if shap_list:
        other_entry = shap_list[-1]
        other_model = other_entry.get("model_name")
        names = _extract_shap_names(other_entry)
        if names:
            merged = _merge(names, all_features)
            result = merged[:top_n] if top_n else merged
            return result, "shap_other_model", other_model

    # 4. PIA — any other model
    if pia_list:
        other_entry = pia_list[-1]
        other_model = other_entry.get("model_name")
        names = _extract_pia_names(other_entry)
        if names:
            merged = _merge(names, all_features)
            result = merged[:top_n] if top_n else merged
            return result, "pia_other_model", other_model

    # 5. Alphabetical fallback
    sorted_fb = sorted(all_features)
    result = sorted_fb[:top_n] if top_n else sorted_fb
    return result, "fallback", None


def _map_processed_features_to_raw(processed_features, raw_columns):
    """
    Convert processed/encoded feature names back to raw column names.
    Examples:
      'Age_30'  → 'Age'
      'Age'     → 'Age'
      'num__BMI' → 'BMI'
    Preserves order, removes duplicates.
    """
    raw_cols = [str(c) for c in raw_columns]
    seen = set()
    mapped = []

    for feat in processed_features:
        feat = str(feat)

        if feat in raw_cols:
            if feat not in seen:
                mapped.append(feat)
                seen.add(feat)
            continue

        # strip common prefixes from preprocessor
        clean = feat
        for prefix in ["num__", "cat__"]:
            if clean.startswith(prefix):
                clean = clean[len(prefix):]
                break

        if clean in raw_cols and clean not in seen:
            mapped.append(clean)
            seen.add(clean)
            continue

        # longest matching raw column as prefix
        candidates = [c for c in raw_cols if feat == c or feat.startswith(c + "_")]
        if candidates:
            best = max(candidates, key=len)
            if best not in seen:
                mapped.append(best)
                seen.add(best)

    return mapped


def _rank_actionable_features_by_importance(actionable_features, model_name, fallback_features):
    """
    Take user-selected actionable features and reorder them by importance
    (most important first) using the model's own SHAP/PIA ranking.

    Features not in the importance list keep their original order at the end.
    """
    importance_order, _, _ = _get_feature_ranking_for_model(
        model_name=model_name,
        fallback_features=fallback_features,
    )

    # map processed → raw  (already done inside _get_feature_ranking_for_model,
    # but keep the re-mapping for safety with any residual processed names)
    importance_raw = _map_processed_features_to_raw(
        importance_order,
        list(set(actionable_features)) + list(fallback_features),
    )

    actionable_set = set(actionable_features)
    ranked = []
    seen = set()

    for feat in importance_raw:
        if feat in actionable_set and feat not in seen:
            ranked.append(feat)
            seen.add(feat)

    # append any actionable feature not seen in importance order
    for feat in actionable_features:
        if feat not in seen:
            ranked.append(feat)
            seen.add(feat)

    return ranked


def _compute_hard_bounds_from_outliers(series):
    """
    Get hard outlier-based bounds using the same conservative IQR rule
    used in data validation. Going outside these is treated as anomalous.
    """
    s = pd.to_numeric(series, errors="coerce").dropna()
    if len(s) < 12:
        if len(s) > 0:
            return float(s.min()), float(s.max())
        return None, None

    q1 = float(s.quantile(0.25))
    q3 = float(s.quantile(0.75))
    iqr = q3 - q1

    if iqr <= 0:
        return float(s.min()), float(s.max())

    lower = q1 - 3.0 * iqr
    upper = q3 + 3.0 * iqr

    # snap to actual data range (don't go below observed min)
    obs_min = float(s.min())
    obs_max = float(s.max())

    return max(lower, obs_min), min(upper, obs_max)


def _compute_realistic_bounds_from_success(series, success_mask):
    """
    Realistic bounds = Q05 to Q95 of Success cases.
    Falls back to all data if not enough success samples.
    """
    s = pd.to_numeric(series, errors="coerce")
    success_vals = s[success_mask].dropna()

    if len(success_vals) < 5:
        success_vals = s.dropna()

    if len(success_vals) == 0:
        return None, None

    return float(success_vals.quantile(0.05)), float(success_vals.quantile(0.95))


def _detect_step_size(series, n_steps=12):
    """
    Smart step size detection:
      - Integer-like with few uniques → step = 1
      - Float → step = (range / n_steps), rounded to sensible precision
    """
    s = pd.to_numeric(series, errors="coerce").dropna()

    if len(s) == 0:
        return None, False

    is_int_like = bool(np.allclose(s, s.round()) and s.nunique() < 50)

    if is_int_like:
        return 1, True

    rng = float(s.max() - s.min())
    if rng <= 0:
        return None, False

    raw_step = rng / n_steps

    # snap to readable precision
    if raw_step >= 10:
        step = round(raw_step)
    elif raw_step >= 1:
        step = round(raw_step, 1)
    elif raw_step >= 0.1:
        step = round(raw_step, 2)
    else:
        step = round(raw_step, 4)

    return step, False


def _build_candidate_values(lo, hi, step, is_int_like, original_value=None):
    """
    Build a list of candidate values within [lo, hi] using `step`.
    Excludes the original value to avoid no-op candidates.
    """
    if lo is None or hi is None or step is None or step <= 0:
        return []

    if is_int_like:
        lo_i = int(np.ceil(lo))
        hi_i = int(np.floor(hi))
        values = list(range(lo_i, hi_i + 1, max(1, int(step))))
    else:
        n_steps = max(2, int(round((hi - lo) / step)) + 1)
        n_steps = min(n_steps, 25)  # safety cap
        values = list(np.linspace(lo, hi, n_steps))

    # remove duplicates and the original value
    cleaned = []
    seen = set()
    for v in values:
        key = round(float(v), 6) if not is_int_like else int(v)
        if key in seen:
            continue
        if original_value is not None:
            try:
                if abs(float(v) - float(original_value)) < (step / 2.0):
                    continue
            except (TypeError, ValueError):
                pass
        seen.add(key)
        cleaned.append(int(v) if is_int_like else float(v))

    return cleaned


def _get_dice_feature_type(feat, artifact, col=None):
    """
    Determine if a feature is 'numeric' or 'categorical' for DiCE.

    Priority (highest to lowest):
      1. raw_feature_schema stored in the artifact
      2. feature_type_overrides stored in the artifact (snapshot at training time)
      3. numeric_features / categorical_features lists in the artifact
      4. Session-level feature_type_overrides in temp_data
      5. dtype inference via _is_numeric_like
    """
    if artifact:
        # 1. raw_feature_schema
        schema = artifact.get("raw_feature_schema") or {}
        if feat in schema:
            t = str(schema[feat].get("type", "")).lower()
            if t in ("numeric", "numerical", "float", "int", "integer", "continuous"):
                return "numeric"
            if t in ("categorical", "text", "string", "object", "nominal", "ordinal"):
                return "categorical"

        # 2. feature_type_overrides in artifact
        art_overrides = artifact.get("feature_type_overrides") or {}
        if feat in art_overrides:
            v = str(art_overrides[feat]).lower()
            if v == "categorical":
                return "categorical"
            if v in ("numeric", "numerical"):
                return "numeric"

        # 3. explicit lists
        cat_feats = set(artifact.get("categorical_features") or [])
        num_feats = set(artifact.get("numeric_features") or [])
        if feat in cat_feats:
            return "categorical"
        if feat in num_feats:
            return "numeric"

    # 4. session-level overrides (from data-validation step)
    if _is_user_categorical(feat):
        return "categorical"

    # 5. dtype inference
    if col is not None:
        return "numeric" if _is_numeric_like(col) else "categorical"

    return "numeric"


def _build_actionable_search_space(
    actionable_features_ranked,
    X_raw,
    success_mask,
    raw_query_row,
    bounds_mode="auto",
    manual_bounds=None,
    artifact=None,
):
    """
    Build search space for each actionable feature.

    Returns dict:
    {
      feature_name: {
        "type": "numeric" | "categorical",
        "realistic_values": [...],   # narrow, preferred
        "extended_values": [...],    # wider, fallback if no flip found
        "is_int_like": bool,
        "bounds": {
          "realistic_lo": ..., "realistic_hi": ...,
          "hard_lo": ...,      "hard_hi": ...,
          "active_lo": ...,    "active_hi": ...,   # what we actually use
          "source": "auto" | "manual",
        },
        "stats": { ... },
      }
    }
    """
    manual_bounds = manual_bounds or {}
    space = {}

    for feat in actionable_features_ranked:
        if feat not in X_raw.columns:
            continue

        col = X_raw[feat]
        original_value = (
            raw_query_row[feat] if feat in raw_query_row.index else None
        )

        feat_type = _get_dice_feature_type(feat, artifact, col)

        if feat_type == "numeric":
            # =========== NUMERIC ===========
            hard_lo, hard_hi = _compute_hard_bounds_from_outliers(col)
            real_lo, real_hi = _compute_realistic_bounds_from_success(col, success_mask)

            if hard_lo is None or hard_hi is None:
                continue

            if real_lo is None or real_hi is None:
                real_lo, real_hi = hard_lo, hard_hi

            # ensure realistic is within hard
            real_lo = max(real_lo, hard_lo)
            real_hi = min(real_hi, hard_hi)
            if real_lo > real_hi:
                real_lo, real_hi = hard_lo, hard_hi

            # apply manual override
            source = "auto"
            active_lo, active_hi = real_lo, real_hi

            if feat in manual_bounds and bounds_mode == "manual":
                m = manual_bounds[feat]
                m_lo = m.get("lower")
                m_hi = m.get("upper")

                if m_lo is not None and m_hi is not None:
                    try:
                        m_lo = float(m_lo)
                        m_hi = float(m_hi)
                    except (TypeError, ValueError):
                        m_lo, m_hi = None, None

                if m_lo is not None and m_hi is not None and m_lo < m_hi:
                    # accept user manual bounds as-is; training range is reference only
                    active_lo = m_lo
                    active_hi = m_hi
                    source = "manual"

            step, is_int_like = _detect_step_size(col, n_steps=12)

            realistic_values = _build_candidate_values(
                active_lo, active_hi, step, is_int_like, original_value
            )

            # extended = full hard range (only used if realistic fails)
            extended_values = _build_candidate_values(
                hard_lo, hard_hi, step, is_int_like, original_value
            )

            # filter extended to NOT duplicate realistic
            realistic_set = set(
                round(float(v), 6) if not is_int_like else int(v)
                for v in realistic_values
            )
            extended_only = [
                v for v in extended_values
                if (round(float(v), 6) if not is_int_like else int(v))
                not in realistic_set
            ]

            success_vals_for_stats = (
                pd.to_numeric(col[success_mask], errors="coerce").dropna()
            )

            space[feat] = {
                "type": "numeric",
                "realistic_values": realistic_values,
                "extended_values": extended_only,
                "is_int_like": is_int_like,
                "bounds": {
                    "realistic_lo": float(real_lo),
                    "realistic_hi": float(real_hi),
                    "hard_lo": float(hard_lo),
                    "hard_hi": float(hard_hi),
                    "active_lo": float(active_lo),
                    "active_hi": float(active_hi),
                    "source": source,
                },
                "step": step,
                "stats": {
                    "success_count": int(len(success_vals_for_stats)),
                    "success_mean": (
                        float(success_vals_for_stats.mean())
                        if len(success_vals_for_stats) else None
                    ),
                    "success_median": (
                        float(success_vals_for_stats.median())
                        if len(success_vals_for_stats) else None
                    ),
                },
            }

        else:
            # =========== CATEGORICAL ===========
            # A feature is categorical because _get_dice_feature_type said so.
            # The underlying column may still be numeric (e.g. Stage 1-4 stored as int)
            # — detect that so we preserve integer codes instead of strings.
            is_numeric_coded = _is_numeric_like(col)

            if is_numeric_coded:
                # numeric-coded categorical: keep integer codes
                success_codes = _get_categorical_codes(col[success_mask])
                all_codes = _get_categorical_codes(col)

                if not success_codes:
                    success_codes = all_codes

                # original value as int code
                try:
                    orig_code = (
                        int(round(float(original_value)))
                        if pd.notna(original_value) else None
                    )
                except (TypeError, ValueError):
                    orig_code = None

                realistic_values = [c for c in success_codes if c != orig_code]
                extended_values = [
                    c for c in all_codes
                    if c != orig_code and c not in realistic_values
                ]

                # manual override
                source = "auto"
                if feat in manual_bounds and bounds_mode == "manual":
                    m = manual_bounds[feat]
                    allowed = m.get("allowed_categories")
                    if isinstance(allowed, list) and allowed:
                        cleaned_allowed = []
                        for x in allowed:
                            try:
                                code = int(round(float(x)))
                                if code in all_codes and code != orig_code:
                                    cleaned_allowed.append(code)
                            except (TypeError, ValueError):
                                continue
                        if cleaned_allowed:
                            realistic_values = cleaned_allowed
                            extended_values = []
                            source = "manual"

                space[feat] = {
                    "type": "categorical",
                    "subtype": "numeric_coded",
                    "realistic_values": realistic_values,
                    "extended_values": extended_values,
                    "is_int_like": True,
                    "bounds": {
                        "allowed_categories": realistic_values,
                        "all_codes": all_codes,
                        "source": source,
                    },
                    "step": None,
                    "stats": {
                        "n_categories_success": len(success_codes),
                        "n_categories_total": len(all_codes),
                    },
                }
            else:
                # text categorical (string-based)
                success_cats = (
                    col[success_mask].dropna().astype(str).unique().tolist()
                )
                all_cats = col.dropna().astype(str).unique().tolist()

                if not success_cats:
                    success_cats = all_cats

                orig_str = str(original_value) if pd.notna(original_value) else None
                realistic_values = [c for c in success_cats if c != orig_str]
                extended_values = [
                    c for c in all_cats
                    if c != orig_str and c not in realistic_values
                ]

                source = "auto"
                if feat in manual_bounds and bounds_mode == "manual":
                    m = manual_bounds[feat]
                    allowed = m.get("allowed_categories")
                    if isinstance(allowed, list) and allowed:
                        cleaned_allowed = [
                            str(x) for x in allowed
                            if str(x) in all_cats and str(x) != orig_str
                        ]
                        if cleaned_allowed:
                            realistic_values = cleaned_allowed
                            extended_values = []
                            source = "manual"

                space[feat] = {
                    "type": "categorical",
                    "subtype": "text",
                    "realistic_values": realistic_values,
                    "extended_values": extended_values,
                    "is_int_like": False,
                    "bounds": {
                        "allowed_categories": realistic_values,
                        "source": source,
                    },
                    "step": None,
                    "stats": {
                        "n_categories_success": len(success_cats),
                        "n_categories_total": len(all_cats),
                    },
                }

    return space


def _predict_via_pipeline(model, preprocess, raw_row_df, feature_names, selected_features=None):
    """
    Run a raw DataFrame row through preprocess → optional feature selection → model.
    Returns (predicted_class_index, probabilities_array)
    """
    X_proc = preprocess.transform(raw_row_df)
    X_proc = pd.DataFrame(X_proc)

    try:
        proc_names = list(preprocess.get_feature_names_out())
    except Exception:
        proc_names = [f"Feature_{i}" for i in range(X_proc.shape[1])]

    X_proc.columns = proc_names
    X_proc = _ensure_numeric_df(X_proc)

    if selected_features:
        selected_set = set(selected_features)
        missing_selected = [c for c in selected_features if c not in proc_names]
        if missing_selected:
            raise ValueError(
                f"Feature selection mismatch: these features are missing from the "
                f"preprocessed data: {missing_selected[:5]}"
                + (f" (and {len(missing_selected) - 5} more)" if len(missing_selected) > 5 else "")
            )
        keep = [c for c in proc_names if c in selected_set]
        X_proc = X_proc[keep]

    if feature_names:
        missing = [c for c in feature_names if c not in X_proc.columns]
        if missing:
            raise ValueError(
                f"Trained model expects features that are not in the processed data: "
                f"{missing[:5]}"
                + (f" (and {len(missing) - 5} more)" if len(missing) > 5 else "")
            )
        X_proc = X_proc[feature_names]

    pred_idx = int(model.predict(X_proc)[0])
    proba = model.predict_proba(X_proc)[0]
    return pred_idx, proba


class _DiceModelWrapper:
    """
    sklearn-compatible wrapper that routes raw feature DataFrames through
    preprocess → (optional) feature selection → model.
    Used so dice_ml's genetic algorithm can call predict / predict_proba
    on raw data while the actual model still sees preprocessed data.
    """

    def __init__(self, model, preprocess, raw_feature_names, feature_names, selected_features=None):
        self.model = model
        self.preprocess = preprocess
        self.raw_feature_names = list(raw_feature_names)
        self.feature_names = list(feature_names) if feature_names else None
        self.selected_features = list(selected_features) if selected_features else None

    def _transform(self, X):
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=self.raw_feature_names)

        X_proc = self.preprocess.transform(X)
        X_proc = pd.DataFrame(X_proc)

        try:
            proc_names = list(self.preprocess.get_feature_names_out())
        except Exception:
            proc_names = [f"f{i}" for i in range(X_proc.shape[1])]
        X_proc.columns = proc_names
        X_proc = _ensure_numeric_df(X_proc)

        if self.selected_features:
            sel_set = set(self.selected_features)
            keep = [c for c in proc_names if c in sel_set]
            X_proc = X_proc[keep]

        if self.feature_names:
            X_proc = X_proc[self.feature_names]

        return X_proc

    def predict_proba(self, X):
        try:
            return self.model.predict_proba(self._transform(X))
        except Exception as e:
            raise RuntimeError(f"DiCE wrapper predict_proba failed: {e}")

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)


def _canonical_dice_category_value(v):
    """
    Normalize a categorical value to a canonical string so that
    1, 1.0, "1", and "1.0" all map to "1".
    This prevents dtype-coercion mismatches between train_df and query_instance
    when Pandas silently upcasts int→float→"1.0" during Series indexing.
    Delegates to _canonical_category_value for a single consistent implementation.
    """
    return _canonical_category_value(v)


def _get_dice_raw_reference_df(artifact):
    """
    Return the raw (un-preprocessed) evaluation DataFrame from an artifact,
    regardless of training mode (split / kfold / split_kfold).
    Falls back through X_eval_raw → X_test_raw → X_train_raw.
    Returns None if none are available.
    """
    if artifact is None:
        return None
    for key in ("X_eval_raw", "X_test_raw", "X_train_raw"):
        df = artifact.get(key)
        if df is not None and hasattr(df, "columns"):
            return df
    return None


def _run_dice_genetic(
    model,
    preprocess,
    feature_names,
    selected_features,
    raw_query_row,
    target_class_index,
    search_space,
    X_eval_raw,
    y_eval,
    training_context,
    actionable_features_ranked,
    num_counterfactuals=4,
    original_target_probability=0.0,
    artifact=None,
    raw_query_df=None,
):
    """
    Generate counterfactuals using dice_ml's genetic algorithm.

    Returns:
        (found_states, near_miss_states, diagnostics)

        found_states     — list of state dicts where pred == target_class_index
        near_miss_states — list of state dicts that improved target probability
                           but did not fully flip (status='near_miss')
        diagnostics      — dict with candidate counts for "no CF found" messages
    """
    import traceback as _tb

    diagnostics = {
        "candidates_raw": 0,
        "candidates_after_clip": 0,
        "candidates_reaching_target": 0,
        "candidates_near_miss": 0,
        "top_target_probability_found": 0.0,
        "dice_error": None,
    }

    target_col = training_context.get("target") or "_target_"
    raw_feature_names = list(X_eval_raw.columns)

    # ── wrap model ──────────────────────────────────────────────────────
    wrapper = _DiceModelWrapper(
        model, preprocess, raw_feature_names, feature_names, selected_features
    )

    # ── determine ALL feature types (numeric vs categorical) for the full dataset
    # Use artifact lists first, fall back to dtype inference.
    # This must cover ALL features, not just actionable ones, because DiCE validates
    # the entire query_instance row against the training dataframe.
    if artifact:
        num_from_artifact = set(artifact.get("numeric_features") or [])
        cat_from_artifact = set(artifact.get("categorical_features") or [])
    else:
        num_from_artifact = set()
        cat_from_artifact = set()

    numeric_feats = []
    categorical_feats = []
    for f in raw_feature_names:
        if f in num_from_artifact:
            numeric_feats.append(f)
        elif f in cat_from_artifact:
            categorical_feats.append(f)
        elif _is_numeric_like(X_eval_raw[f]):
            numeric_feats.append(f)
        else:
            categorical_feats.append(f)

    # ── training DataFrame for dice_ml ──────────────────────────────────
    train_df = X_eval_raw.copy()
    if y_eval is not None and len(y_eval) == len(X_eval_raw):
        train_df[target_col] = [int(x) for x in y_eval]
    else:
        try:
            X_proc_all = preprocess.transform(X_eval_raw)
            train_df[target_col] = [int(p) for p in model.predict(X_proc_all)]
        except Exception:
            train_df[target_col] = 0

    # ── Canonical-normalize ALL categorical features in train_df ────────────
    # Uses _canonical_dice_category_value so that 1, 1.0, "1", "1.0" all
    # become "1", preventing dtype-coercion mismatches when DiCE validates
    # the query_instance row against the training dataframe.
    for col in categorical_feats:
        if col in train_df.columns:
            train_df[col] = train_df[col].apply(_canonical_dice_category_value)

    # ── permitted_range: ONLY numeric actionable features ───────────────
    # Categorical features must NOT be added here — DiCE uses the training data
    # column values directly for categoricals. Mixing types causes mismatch errors.
    permitted_range = {}
    for feat in actionable_features_ranked:
        if feat not in search_space:
            continue
        info = search_space[feat]
        if info["type"] == "numeric":
            permitted_range[feat] = [
                float(info["bounds"]["active_lo"]),
                float(info["bounds"]["active_hi"]),
            ]

    # ── how many CFs to generate internally ──────────────────────────────
    n_generate = max(num_counterfactuals * 3, num_counterfactuals + 10, 15)

    try:
        dice_data = dice_ml.Data(
            dataframe=train_df,
            continuous_features=numeric_feats,
            outcome_name=target_col,
        )
        dice_model_obj = dice_ml.Model(model=wrapper, backend="sklearn")
        exp = Dice(dice_data, dice_model_obj, method="genetic")

        # ── Build query_instance from the raw DataFrame row (not from a Series)
        # Using iloc[[idx]] preserves the original dtypes from the DataFrame and
        # avoids Pandas silently upcasting int→float when accessing via Series
        # (e.g. raw_query_row[col] can return 1.0 instead of 1, leading to "1.0").
        if raw_query_df is not None and set(raw_feature_names).issubset(raw_query_df.columns):
            query_instance = raw_query_df[raw_feature_names].copy()
        else:
            query_instance = pd.DataFrame(
                [raw_query_row[raw_feature_names]],
                columns=raw_feature_names,
            )

        # ── Canonical-normalize ALL categorical features in query_instance ───
        # Matches the same normalization applied to train_df above so that
        # DiCE's internal value validation passes.
        for col in categorical_feats:
            if col in query_instance.columns:
                query_instance[col] = query_instance[col].apply(_canonical_dice_category_value)

        # Validate: every categorical column's query value must exist in train_df
        for col in categorical_feats:
            if col not in query_instance.columns:
                continue
            qv = _canonical_dice_category_value(query_instance[col].iloc[0])
            allowed = set(
                train_df[col].dropna().apply(_canonical_dice_category_value).unique()
            )
            if qv not in allowed:
                diagnostics["dice_error"] = (
                    f"Feature '{col}' has query value '{qv}' not found in dataset. "
                    f"Allowed: {sorted(str(x) for x in allowed)[:8]}"
                )
                return [], [], diagnostics

        dice_exp = exp.generate_counterfactuals(
            query_instance,
            total_CFs=n_generate,
            desired_class=target_class_index,
            features_to_vary=actionable_features_ranked,
            permitted_range=permitted_range if permitted_range else None,
        )

        if not dice_exp.cf_examples_list:
            return [], [], diagnostics

        cf_df = dice_exp.cf_examples_list[0].final_cfs_df
        if cf_df is None or len(cf_df) == 0:
            return [], [], diagnostics

        diagnostics["candidates_raw"] = len(cf_df)

    except Exception as e:
        diagnostics["dice_error"] = str(e)
        print(f"[_run_dice_genetic] dice_ml error: {e}\n{_tb.format_exc()}")
        return [], [], diagnostics

    # ── post-process: clip → re-predict → categorise ────────────────────
    found_states = []
    near_miss_states = []
    seen_sigs = set()

    for _, cf_row in cf_df.iterrows():
        corrected_row = raw_query_row.copy()
        changes = []
        bounds_violations_fixed = 0

        for feat in actionable_features_ranked:
            if feat not in cf_row.index:
                continue

            orig_val = raw_query_row[feat] if feat in raw_query_row.index else None
            new_val = cf_row[feat]
            info = search_space.get(feat, {})

            if info.get("type") == "numeric":
                try:
                    new_val = float(new_val)
                except (TypeError, ValueError):
                    continue
                lo = float(info["bounds"]["active_lo"])
                hi = float(info["bounds"]["active_hi"])
                clipped = max(lo, min(hi, new_val))
                if clipped != new_val:
                    bounds_violations_fixed += 1
                new_val = clipped
                if info.get("is_int_like"):
                    new_val = int(round(new_val))
                try:
                    if abs(float(new_val) - float(orig_val)) < 1e-9:
                        continue
                except (TypeError, ValueError):
                    pass
            else:
                if info.get("subtype") == "numeric_coded":
                    try:
                        new_val = int(round(float(new_val)))
                    except (TypeError, ValueError):
                        continue
                else:
                    new_val = str(new_val) if pd.notna(new_val) else None
                    if new_val is None:
                        continue
                if str(new_val) == str(orig_val):
                    continue

            corrected_row[feat] = new_val
            changes.append((feat, orig_val, new_val))

        if not changes:
            continue

        diagnostics["candidates_after_clip"] += 1

        # re-predict after clipping
        cand_df = pd.DataFrame([corrected_row])
        try:
            pred_idx, proba = _predict_via_pipeline(
                model, preprocess, cand_df, feature_names, selected_features
            )
        except Exception:
            continue

        target_p = (
            float(proba[target_class_index])
            if target_class_index < len(proba) else 0.0
        )

        if target_p > diagnostics["top_target_probability_found"]:
            diagnostics["top_target_probability_found"] = target_p

        sig = _change_signature(changes)
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)

        state = {
            "changes": changes,
            "target_proba": target_p,
            "flipped": pred_idx == target_class_index,
            "used_features": {c[0] for c in changes},
            "num_changes": len(changes),
            "bounds_violations_fixed": bounds_violations_fixed,
            "prediction_index": int(pred_idx),
        }

        if pred_idx == target_class_index:
            diagnostics["candidates_reaching_target"] += 1
            found_states.append(state)
        elif target_p > original_target_probability:
            diagnostics["candidates_near_miss"] += 1
            near_miss_states.append(state)

    return found_states, near_miss_states, diagnostics


def _build_candidate_pool(search_space, use_extended=False):
    """
    Build {feature: [values]} for use in beam search.
    """
    pool = {}
    for feat, info in search_space.items():
        values = list(info["realistic_values"])
        if use_extended:
            values = values + list(info["extended_values"])
        if values:
            pool[feat] = values
    return pool


def _change_signature(changes_list):
    """
    Build a hashable signature of a set of changes for deduplication.
    """
    sig = []
    for feat, _orig, val in changes_list:
        try:
            v = round(float(val), 6)
        except (TypeError, ValueError):
            v = str(val)
        sig.append((feat, v))
    return tuple(sorted(sig))


def _compute_change_magnitude(changes, search_space, X_raw):
    """
    Compute total normalized change magnitude across all changes.
    Numeric continuous: |Δ| / std of feature
    Categorical (text or numeric-coded): count = 1 (changing a category is binary)
    """
    total = 0.0
    for feat, orig, val in changes:
        info = search_space.get(feat, {})
        # only TRUE numeric features use std-normalized magnitude
        # categorical (including numeric-coded like Stage 1-4) count as 1
        if info.get("type") == "numeric":
            try:
                std = float(pd.to_numeric(X_raw[feat], errors="coerce").std())
                if std and std > 0:
                    total += abs(float(val) - float(orig)) / std
                else:
                    total += 1.0
            except (TypeError, ValueError):
                total += 1.0
        else:
            total += 1.0
    return total

def _compute_plausibility_score(changes, X_raw, success_mask):
    """
    Plausibility = how close the new values are to the success-cases distribution.
    For numeric: 1 - normalized distance to success median.
    For categorical (text or numeric-coded): 1.0 if value appears in success, else 0.5.
    Returns score in [0, 1] averaged across all changes.
    """
    scores = []
    for feat, _orig, val in changes:
        col = X_raw[feat] if feat in X_raw.columns else None
        if col is None:
            continue

        # treat as TRUE numeric only if it's numeric AND user didn't mark it as categorical
        is_true_numeric = _is_numeric_like(col) and not _is_user_categorical(feat)

        if is_true_numeric:
            success_vals = pd.to_numeric(col[success_mask], errors="coerce").dropna()
            if len(success_vals) == 0:
                success_vals = pd.to_numeric(col, errors="coerce").dropna()
            if len(success_vals) == 0:
                scores.append(0.5)
                continue

            median = float(success_vals.median())
            iqr = float(success_vals.quantile(0.75) - success_vals.quantile(0.25))
            if iqr <= 0:
                iqr = float(success_vals.std()) or 1.0

            try:
                dist = abs(float(val) - median) / iqr
                score = max(0.0, min(1.0, 1.0 - 0.5 * dist))
            except (TypeError, ValueError):
                score = 0.5
            scores.append(score)
        else:
            # categorical (text or numeric-coded)
            success_cats = col[success_mask].dropna().astype(str).unique().tolist()
            scores.append(1.0 if str(val) in success_cats else 0.5)

    return float(np.mean(scores)) if scores else 0.5


def _beam_search_counterfactuals(
    model,
    preprocess,
    feature_names,
    selected_features,
    raw_query_row,
    target_class_index,
    search_space,
    success_mask,
    X_raw,
    actionable_features_ranked,
    num_counterfactuals=4,
    beam_width=5,
):
    """
    Multi-depth beam search.

    Runs 5 INDEPENDENT search rounds at progressively deeper levels:
      - Round 1: depth 1 (single-feature changes — "minimum effort")
      - Round 2: depth ~25% of actionable features
      - Round 3: depth ~50% of actionable features
      - Round 4: depth ~75% of actionable features
      - Round 5: depth 100% (all actionable features)

    Each round explores its full depth and collects the best flipping solutions.
    Combined results give the user diverse options ranging from "small changes"
    to "deep changes with high confidence".
    """
    n_actionable = len(actionable_features_ranked)
    if n_actionable == 0:
        return []

    # build the depth plan: 1, ~25%, ~50%, ~75%, 100%
    depth_plan = sorted(set([
        1,
        max(1, int(round(n_actionable * 0.25))),
        max(1, int(round(n_actionable * 0.50))),
        max(1, int(round(n_actionable * 0.75))),
        n_actionable,
    ]))

    found = []
    found_signatures = set()

    def _evaluate_state(changes_list):
        """Apply changes to query row and predict."""
        cand_row = raw_query_row.copy()
        for feat, _orig, val in changes_list:
            cand_row[feat] = val
        cand_df = pd.DataFrame([cand_row])

        try:
            pred_idx, proba = _predict_via_pipeline(
                model, preprocess, cand_df,
                feature_names, selected_features,
            )
        except Exception:
            return None, None

        target_p = (
            float(proba[target_class_index])
            if target_class_index < len(proba) else 0.0
        )
        return pred_idx, target_p

    def _run_round(target_depth, candidate_pool):
        """
        Run beam search until reaching exactly `target_depth` changes.
        Collects flipping solutions at depth 1..target_depth.
        """
        nonlocal found, found_signatures

        if not candidate_pool:
            return

        # depth 1
        depth_states = []
        for feat in actionable_features_ranked:
            if feat not in candidate_pool:
                continue

            original_value = (
                raw_query_row[feat] if feat in raw_query_row.index else None
            )

            for val in candidate_pool[feat]:
                changes = [(feat, original_value, val)]
                sig = _change_signature(changes)
                if sig in found_signatures:
                    continue

                pred_idx, target_p = _evaluate_state(changes)
                if pred_idx is None:
                    continue

                state = {
                    "changes": changes,
                    "target_proba": target_p,
                    "flipped": (pred_idx == target_class_index),
                    "used_features": {feat},
                }

                if state["flipped"]:
                    found.append(state)
                    found_signatures.add(sig)

                depth_states.append(state)

        # if target depth is 1, we're done with this round
        if target_depth <= 1:
            return

        # always rank states by (proba) so we keep the most promising paths
        depth_states.sort(key=lambda s: -s["target_proba"])
        beam = depth_states[:beam_width]

        # iterate deeper up to target_depth
        for current_depth in range(2, target_depth + 1):
            next_beam_states = []

            for state in beam:
                # at deep rounds we DO continue expanding flipped states
                # because the user wants to see if more changes give higher confidence

                for feat in actionable_features_ranked:
                    if feat in state["used_features"]:
                        continue
                    if feat not in candidate_pool:
                        continue

                    original_value = (
                        raw_query_row[feat] if feat in raw_query_row.index else None
                    )

                    for val in candidate_pool[feat]:
                        new_changes = list(state["changes"]) + [
                            (feat, original_value, val)
                        ]
                        sig = _change_signature(new_changes)
                        if sig in found_signatures:
                            continue

                        pred_idx, target_p = _evaluate_state(new_changes)
                        if pred_idx is None:
                            continue

                        new_state = {
                            "changes": new_changes,
                            "target_proba": target_p,
                            "flipped": (pred_idx == target_class_index),
                            "used_features": state["used_features"] | {feat},
                        }

                        if new_state["flipped"]:
                            found.append(new_state)
                            found_signatures.add(sig)

                        next_beam_states.append(new_state)

            if not next_beam_states:
                break

            # rank and prune to keep beam small
            next_beam_states.sort(key=lambda s: -s["target_proba"])
            beam = next_beam_states[:beam_width]

    # ============= EXECUTE ROUNDS =============
    # Stage 1: realistic bounds
    realistic_pool = _build_candidate_pool(search_space, use_extended=False)
    for depth in depth_plan:
        _run_round(depth, realistic_pool)

    # Stage 2: extended bounds (only if not enough solutions found)
    if len(found) < num_counterfactuals * 2:
        extended_pool = _build_candidate_pool(search_space, use_extended=True)
        for depth in depth_plan:
            _run_round(depth, extended_pool)

    return found


def _rank_counterfactuals(
    found_states,
    search_space,
    X_raw,
    success_mask,
    strategy="minimum_changes",
):
    """
    Final ranking by user-selected strategy with diversity filtering.

    Strategies:
      - "minimum_changes"   : fewer changes first
            sort: num_changes → -target_proba → -plausibility → magnitude
      - "maximum_confidence": highest success probability first
            sort: -target_proba → num_changes → -plausibility → magnitude

    After sorting, apply diversity deduplication:
      - Remove near-duplicate CFs (same changed feature set but very similar values)
      - Prefer a spread of changes_count when possible
    """
    enriched = []
    for state in found_states:
        magnitude = _compute_change_magnitude(state["changes"], search_space, X_raw)
        plausibility = _compute_plausibility_score(
            state["changes"], X_raw, success_mask
        )

        enriched.append({
            "changes": state["changes"],
            "target_proba": float(state["target_proba"]),
            "num_changes": len(state["changes"]),
            "magnitude": float(magnitude),
            "plausibility": float(plausibility),
            "bounds_violations_fixed": state.get("bounds_violations_fixed", 0),
            "prediction_index": state.get("prediction_index", -1),
        })

    if strategy == "maximum_confidence":
        enriched.sort(key=lambda x: (
            -x["target_proba"],
            x["num_changes"],
            -x["plausibility"],
            x["magnitude"],
        ))
    else:
        enriched.sort(key=lambda x: (
            x["num_changes"],
            -x["target_proba"],
            -x["plausibility"],
            x["magnitude"],
        ))

    # ── diversity deduplication ──────────────────────────────────────────
    # Two CFs are "near-duplicate" if they change the exact same feature set
    # AND all numeric deltas differ by < 5% of the range (or same categorical val).
    # Keep only the better one (already sorted, so keep the first).
    diverse = []
    seen_feature_sets = {}  # frozenset(changed_feats) -> best index in diverse

    for cf in enriched:
        feat_set = frozenset(c[0] for c in cf["changes"])

        if feat_set not in seen_feature_sets:
            seen_feature_sets[feat_set] = len(diverse)
            diverse.append(cf)
        else:
            # same feature set already present — check if values are near-identical
            existing = diverse[seen_feature_sets[feat_set]]
            is_near_dup = True
            for (feat, orig, val), (_, _, ex_val) in zip(
                sorted(cf["changes"]), sorted(existing["changes"])
            ):
                info = search_space.get(feat, {})
                if info.get("type") == "numeric":
                    bounds = info.get("bounds", {})
                    rng = (
                        bounds.get("active_hi", 1) - bounds.get("active_lo", 0)
                        or 1.0
                    )
                    try:
                        if abs(float(val) - float(ex_val)) / rng > 0.05:
                            is_near_dup = False
                            break
                    except (TypeError, ValueError):
                        is_near_dup = False
                        break
                else:
                    if str(val) != str(ex_val):
                        is_near_dup = False
                        break
            # if the new CF is different enough, add it
            if not is_near_dup:
                diverse.append(cf)

    return diverse
def _build_best_option_summary(formatted_cfs, strategy):
    """
    Build a human-readable summary highlighting why Option 1 is the best
    given the user's strategy.
    """
    if not formatted_cfs:
        return None

    best = formatted_cfs[0]

    # find some comparison points
    other_options = formatted_cfs[1:] if len(formatted_cfs) > 1 else []

    if strategy == "maximum_confidence":
        title = f"🚀 {best['option_id']} gives you the highest chance of success"
        reason = (
            f"With {best['num_changes']} feature change"
            f"{'s' if best['num_changes'] != 1 else ''}, "
            f"this option achieves {best['confidence'] * 100:.1f}% confidence "
            f"of flipping to the target class."
        )

        # compare to lower-depth options if any
        if other_options:
            lower_depth = next(
                (o for o in other_options if o["num_changes"] < best["num_changes"]),
                None,
            )
            if lower_depth:
                gain = (best["confidence"] - lower_depth["confidence"]) * 100
                reason += (
                    f" That's {gain:+.1f} percentage points higher than "
                    f"{lower_depth['option_id']} ({lower_depth['num_changes']} change"
                    f"{'s' if lower_depth['num_changes'] != 1 else ''}, "
                    f"{lower_depth['confidence'] * 100:.1f}%)."
                )
    else:
        title = f"🎯 {best['option_id']} requires the fewest changes"
        reason = (
            f"With only {best['num_changes']} feature change"
            f"{'s' if best['num_changes'] != 1 else ''}, "
            f"this option flips the prediction with {best['confidence'] * 100:.1f}% confidence."
        )

        # compare to higher-confidence options if any
        if other_options:
            higher_conf = next(
                (o for o in other_options if o["confidence"] > best["confidence"]),
                None,
            )
            if higher_conf:
                extra_changes = higher_conf["num_changes"] - best["num_changes"]
                conf_gain = (higher_conf["confidence"] - best["confidence"]) * 100
                reason += (
                    f" If you can change {extra_changes} more feature"
                    f"{'s' if extra_changes != 1 else ''}, "
                    f"{higher_conf['option_id']} gives "
                    f"{conf_gain:+.1f}% higher confidence "
                    f"({higher_conf['confidence'] * 100:.1f}%)."
                )

    return {
        "title": title,
        "reason": reason,
        "best_option_id": best["option_id"],
        "strategy_used": strategy,
    }
def _format_dice_change(feat, from_val, to_val, is_categorical=False):
    """Format a change for the frontend response."""
    def _clean(v, force_int=False):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return None
        if hasattr(v, "item"):
            v = v.item()
        if force_int:
            try:
                return int(round(float(v)))
            except (TypeError, ValueError):
                return v
        if isinstance(v, float):
            return round(v, 4)
        return v

    from_clean = _clean(from_val, force_int=is_categorical)
    to_clean = _clean(to_val, force_int=is_categorical)

    delta = None
    try:
        if from_clean is not None and to_clean is not None:
            delta = round(float(to_clean) - float(from_clean), 4)
    except (TypeError, ValueError):
        delta = None

    return {
        "feature": str(feat),
        "display_name": _display_name(str(feat)),
        "from_value": from_clean,
        "to_value": to_clean,
        "delta": delta,
        "direction": (
            "increase" if (delta is not None and delta > 0)
            else "decrease" if (delta is not None and delta < 0)
            else "change"
        ),
    }

def _build_success_mask_for_dice(model, X_eval, y_eval, target_class_index):
    """
    Combine predicted-success and actual-success masks.
    """
    try:
        full_pred = model.predict(X_eval)
        pred_mask = (np.asarray(full_pred) == target_class_index)
    except Exception:
        pred_mask = np.zeros(len(X_eval), dtype=bool)

    if y_eval is not None and len(y_eval) == len(X_eval):
        actual_mask = (np.asarray(y_eval) == target_class_index)
        return pred_mask | actual_mask

    return pred_mask


def _generate_dice_visualization(
    counterfactuals, target_class_name, model_name, out_dir, run_id,
):
    """
    Two clean visualizations:
      1. Recipe heatmap: feature × CF, color = direction & magnitude
      2. Best recipe bar chart: side-by-side current vs recommended
    """
    safe_model_name = str(model_name).replace(" ", "_").replace("/", "_")

    heatmap_filename = f"{safe_model_name}_dice_heatmap_{run_id}.png"
    recipe_filename = f"{safe_model_name}_dice_recipe_{run_id}.png"

    heatmap_path = os.path.join(out_dir, heatmap_filename)
    recipe_path = os.path.join(out_dir, recipe_filename)

    heatmap_url = f"{settings.MEDIA_URL}xai/dice/{heatmap_filename}"
    recipe_url = f"{settings.MEDIA_URL}xai/dice/{recipe_filename}"

    if not counterfactuals:
        return None, None

    # =========== Heatmap ===========
    all_feats = []
    for cf in counterfactuals:
        for ch in cf["changes"]:
            if ch["feature"] not in all_feats:
                all_feats.append(ch["feature"])

    n_feats = len(all_feats)
    n_cfs = len(counterfactuals)

    if n_feats > 0 and n_cfs > 0:
        matrix = np.zeros((n_feats, n_cfs))
        text_matrix = [["" for _ in range(n_cfs)] for _ in range(n_feats)]

        for j, cf in enumerate(counterfactuals):
            for ch in cf["changes"]:
                if ch["feature"] not in all_feats:
                    continue
                i = all_feats.index(ch["feature"])

                from_v = ch["from_value"]
                to_v = ch["to_value"]

                from_str = (
                    f"{from_v:.2f}" if isinstance(from_v, float)
                    else (str(from_v) if from_v is not None else "—")
                )
                to_str = (
                    f"{to_v:.2f}" if isinstance(to_v, float)
                    else (str(to_v) if to_v is not None else "—")
                )

                text_matrix[i][j] = f"{from_str}\n→\n{to_str}"

                if ch.get("delta") is not None:
                    matrix[i, j] = ch["delta"]
                else:
                    matrix[i, j] = 1.0

        # normalize per-row
        display_matrix = np.zeros_like(matrix)
        for i in range(n_feats):
            max_abs = np.max(np.abs(matrix[i, :]))
            if max_abs > 0:
                display_matrix[i, :] = matrix[i, :] / max_abs

        plt.figure(figsize=(max(7, 2.5 * n_cfs), max(4, 1.0 * n_feats)))
        im = plt.imshow(display_matrix, cmap="RdYlGn", aspect="auto", vmin=-1, vmax=1)
        cbar = plt.colorbar(im, label="Direction of change (not good/bad)", shrink=0.7)
        cbar.ax.tick_params(labelsize=8)

        plt.yticks(range(n_feats), [_display_name(f) for f in all_feats], fontsize=10)
        plt.xticks(range(n_cfs), [f"Option {j+1}" for j in range(n_cfs)], fontsize=10)

        for i in range(n_feats):
            for j in range(n_cfs):
                if text_matrix[i][j]:
                    plt.text(
                        j, i, text_matrix[i][j],
                        ha="center", va="center",
                        fontsize=8, color="black", weight="bold",
                    )

        plt.title(
            f"Counterfactual Recipes — Each Option Flips Prediction to '{target_class_name}'",
            fontsize=12, weight="bold",
        )
        plt.figtext(
            0.5, 0.01,
            "Note: Green = increase, Red = decrease. Colors show direction only — "
            "not whether the change is medically/clinically good or bad.",
            ha="center", fontsize=8, style="italic", color="#475569",
        )
        plt.tight_layout(rect=[0, 0.04, 1, 1])
        plt.savefig(heatmap_path, dpi=200, bbox_inches="tight")
        plt.close()
    else:
        heatmap_url = None

    # =========== Best Recipe Bar Chart ===========
    best_cf = counterfactuals[0]
    from_vals, to_vals, labels = [], [], []

    for ch in best_cf["changes"]:
        try:
            fv = float(ch["from_value"]) if ch["from_value"] is not None else 0.0
            tv = float(ch["to_value"]) if ch["to_value"] is not None else 0.0
        except (TypeError, ValueError):
            continue
        from_vals.append(fv)
        to_vals.append(tv)
        labels.append(_display_name(ch["feature"]))

    if labels:
        fig, ax = plt.subplots(figsize=(9, max(4, 0.6 * len(labels))))
        y_pos = np.arange(len(labels))
        bar_h = 0.35

        ax.barh(
            y_pos - bar_h/2, from_vals, bar_h,
            label="Current value", color="#94A3B8",
            edgecolor="white", linewidth=1,
        )
        ax.barh(
            y_pos + bar_h/2, to_vals, bar_h,
            label="Recommended value", color="#10B981",
            edgecolor="white", linewidth=1,
        )

        for i, (fv, tv) in enumerate(zip(from_vals, to_vals)):
            ax.text(fv, i - bar_h/2, f"  {fv:.2f}", va="center", fontsize=9, color="#475569")
            ax.text(tv, i + bar_h/2, f"  {tv:.2f}", va="center", fontsize=9, color="#065F46", weight="bold")

        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=10)
        ax.invert_yaxis()
        ax.set_xlabel("Value", fontsize=10)
        ax.set_title(
            f"Best Recipe — How to Flip Prediction to '{target_class_name}'",
            fontsize=12, weight="bold",
        )
        ax.legend(loc="lower right", fontsize=10)
        ax.grid(axis="x", linestyle="--", alpha=0.3)

        plt.tight_layout()
        plt.savefig(recipe_path, dpi=200, bbox_inches="tight")
        plt.close()
    else:
        recipe_url = None

    return heatmap_url, recipe_url


def _generate_dice_excel(
    counterfactuals, original_values, original_prediction,
    target_class_name, model_name, sample_index, out_dir, run_id,
):
    """4-sheet Excel report."""
    safe_model_name = str(model_name).replace(" ", "_").replace("/", "_")
    excel_filename = f"{safe_model_name}_dice_sample{sample_index}_{run_id}.xlsx"
    excel_path = os.path.join(out_dir, excel_filename)
    excel_url = f"{settings.MEDIA_URL}xai/dice/{excel_filename}"

    summary_df = pd.DataFrame([
        {"key": "sample_index", "value": int(sample_index)},
        {"key": "model", "value": str(model_name)},
        {"key": "original_prediction", "value": str(original_prediction)},
        {"key": "target_prediction", "value": str(target_class_name)},
        {"key": "counterfactuals_found", "value": len(counterfactuals)},
    ])

    overview_rows = []
    for j, cf in enumerate(counterfactuals, start=1):
        overview_rows.append({
            "option_id": f"Option {j}",
            "rank": j,
            "num_changes": cf["num_changes"],
            "confidence": round(float(cf["confidence"]), 4),
            "plausibility": round(float(cf["plausibility"]), 4),
            "magnitude": round(float(cf["magnitude"]), 4),
            "target_class": str(target_class_name),
        })
    overview_df = pd.DataFrame(overview_rows)

    detail_rows = []
    for j, cf in enumerate(counterfactuals, start=1):
        for ch in cf["changes"]:
            detail_rows.append({
                "option_id": f"Option {j}",
                "feature": ch["feature"],
                "display_name": ch.get("display_name", ch["feature"]),
                "from_value": ch.get("from_value"),
                "to_value": ch.get("to_value"),
                "delta": ch.get("delta"),
                "direction": ch.get("direction"),
            })
    detail_df = pd.DataFrame(detail_rows)

    orig_rows = [
        {
            "feature": str(k),
            "display_name": _display_name(str(k)),
            "value": v,
        }
        for k, v in original_values.items()
    ]
    orig_df = pd.DataFrame(orig_rows)

    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="summary", index=False)
        if not overview_df.empty:
            overview_df.to_excel(writer, sheet_name="counterfactuals_overview", index=False)
        if not detail_df.empty:
            detail_df.to_excel(writer, sheet_name="detailed_changes", index=False)
        if not orig_df.empty:
            orig_df.to_excel(writer, sheet_name="original_sample", index=False)

    return excel_url
def _is_user_categorical(feat_name):
    """
    Check if user explicitly marked this feature as categorical
    via feature_type_overrides during data validation.
    """
    overrides = temp_data.get("feature_type_overrides") or {}
    return overrides.get(feat_name) == "categorical"


def _get_categorical_codes(series):
    """
    Get sorted unique integer codes from a numeric-coded categorical column.
    Examples: Stage 1-4 → [1, 2, 3, 4], Risk 0/1/2 → [0, 1, 2]
    """
    s = pd.to_numeric(series, errors="coerce").dropna()
    if len(s) == 0:
        return []

    # ensure all are integer-like
    rounded = s.round()
    if not np.allclose(s, rounded):
        # not pure integers — fallback to unique non-rounded
        return sorted(s.unique().tolist())

    return sorted([int(x) for x in rounded.unique()])
def _is_numeric_like(col, threshold=0.8):
    """
    Smart numeric detection.
    Returns True if dtype is numeric OR if most values can be parsed as numbers.
    Catches numeric columns stored as object dtype (e.g., "12.5" as string).
    """
    # use pandas' built-in dtype check (NOT recursive call)
    if pd.api.types.is_numeric_dtype(col):
        return True

    non_null = col.dropna()
    if len(non_null) == 0:
        return False

    converted = pd.to_numeric(non_null, errors="coerce")
    success_ratio = converted.notna().mean()

    return float(success_ratio) >= threshold


# ======================================================================
# ████████████████████████████████████████████████████████████████████
#
# API ENDPOINTS
#
# All functions below are Django REST Framework views decorated with
# @api_view. They implement the ApherAI ML pipeline step by step:
#
#   Step 1  — Upload & Data Ingestion
#   Step 2  — Data Validation
#   Step 3  — Feature Type Configuration
#   Step 4  — Imputation
#   Step 5  — Feature Ranking & Selection
#   Step 6  — Class Balancing
#   Step 7  — Hyperparameter Optimization
#   Step 8  — Model Training & Evaluation
#   Step 9  — Prediction
#   Step 10 — Explainability (XAI)
#   Step 11 — Model Export
#
# ████████████████████████████████████████████████████████████████████
# ======================================================================
# ----------------------------------------------------------------
# 1) Upload
# ----------------------------------------------------------------

# ------------------------------------------------------------
# Step 1 — Upload & Data Ingestion
# ------------------------------------------------------------

def _process_dataframe_upload(df, source_name="dataset"):
    """
    Shared ingestion logic used by both upload_file and load_demo_dataset.
    Accepts an already-parsed DataFrame, normalises it, stores it in temp_data,
    and returns the standard response dict expected by the frontend upload flow.
    """
    original_columns = list(df.columns)
    safe_names, safe_to_original, original_to_safe = _build_safe_column_mapping(original_columns)
    df.columns = safe_names

    temp_data["column_name_map"] = safe_to_original
    temp_data["reverse_column_name_map"] = original_to_safe

    df = df.applymap(_normalize_missing_token)
    for col in df.columns:
        converted = pd.to_numeric(df[col], errors="coerce")
        non_missing_original = df[col].notna().sum()
        non_missing_converted = converted.notna().sum()
        if non_missing_original > 0 and (non_missing_converted / non_missing_original) >= 0.85:
            df[col] = converted

    temp_data["current_df"] = df
    temp_data["balanced_store"] = {}
    temp_data["feature_type_overrides"] = {}
    temp_data["last_training_report"] = None
    temp_data["last_training_context"] = None
    temp_data["last_xai_results"] = {}
    temp_data["last_prediction_details"] = []
    temp_data["last_optimization_results"] = None
    temp_data["last_optimization_context"] = None
    temp_data["workflow_history"] = []

    _add_workflow_event(
        step="upload",
        action="file_uploaded",
        summary=f"Loaded '{source_name}' — {len(df)} rows, {len(df.columns)} columns",
        details={"filename": source_name, "rows": len(df), "columns": list(df.columns)},
    )

    return {
        "columns": _columns_info(df),
        "preview": _preview_df(_restore_original_column_names(df)),
        "row_count": len(df),
    }


def _read_supported_prediction_file(file):
    filename_lower = (file.name or "").lower()

    if filename_lower.endswith(".csv"):
        return pd.read_csv(file)

    if filename_lower.endswith(".xls"):
        try:
            return pd.read_excel(file, engine="xlrd")
        except ImportError:
            raise ValueError(
                "Reading .xls files requires the 'xlrd' library. Please convert your file to .xlsx or install xlrd."
            )
        except Exception as e:
            raise ValueError(f"Failed to read .xls file: {str(e)}. Try converting it to .xlsx.")

    if filename_lower.endswith(".xlsx") or filename_lower.endswith(".xlsm"):
        try:
            return pd.read_excel(file, engine="openpyxl")
        except Exception as e:
            raise ValueError(f"Failed to read Excel file: {str(e)}")

    raise ValueError("Unsupported file format. Supported formats: .csv, .xls, .xlsx, .xlsm.")


@api_view(['POST'])
def upload_file(request):
    file = request.FILES.get('file')
    if not file:
        return Response({"error": "No file uploaded"}, status=status.HTTP_400_BAD_REQUEST)

    try:
        filename_lower = file.name.lower()
        
        if filename_lower.endswith('.csv'):
            df = pd.read_csv(file)
        elif filename_lower.endswith('.xls'):
            
            try:
                df = pd.read_excel(file, engine='xlrd')
            except ImportError:
                return Response({
                    "error": (
                        "Reading .xls files requires the 'xlrd' library. "
                        "Please install it with: pip install xlrd==2.0.1, "
                        "or convert your file to .xlsx format."
                    )
                }, status=status.HTTP_400_BAD_REQUEST)
            except Exception as e:
                return Response({
                    "error": f"Failed to read .xls file: {str(e)}. Try converting it to .xlsx."
                }, status=status.HTTP_400_BAD_REQUEST)
        elif filename_lower.endswith('.xlsx') or filename_lower.endswith('.xlsm'):
            df = pd.read_excel(file, engine='openpyxl')


        elif filename_lower.endswith('.xls'):
            
            try:
                import io
                import tempfile
                
                
                with tempfile.NamedTemporaryFile(delete=False, suffix='.xls') as tmp:
                    for chunk in file.chunks():
                        tmp.write(chunk)
                    tmp_path = tmp.name
                
               
                try:
                    df = pd.read_excel(tmp_path, engine='xlrd')
                except Exception as xlrd_err:
                    
                    try:
                        dfs = pd.read_html(tmp_path)
                        if dfs:
                            df = dfs[0]
                        else:
                            raise ValueError("No tables found")
                    except Exception:
                        
                        try:
                            df = pd.read_excel(tmp_path, engine='calamine')
                        except Exception:
                            return Response({
                                "error": (
                                    f"Could not read this .xls file. The file may be corrupted, "
                                    f"password-protected, or saved in a non-standard format. "
                                    f"Please open it in Excel and save it as .xlsx, then try again. "
                                    f"Original error: {str(xlrd_err)}"
                                )
                            }, status=status.HTTP_400_BAD_REQUEST)
                finally:
                    
                    import os
                    try:
                        os.unlink(tmp_path)
                    except Exception:
                        pass
            except Exception as e:
                return Response({
                    "error": f"Failed to process .xls file: {str(e)}"
                }, status=status.HTTP_400_BAD_REQUEST)

        else:
            return Response({
                "error": (
                    f"Unsupported file format. "
                    f"Supported formats: .csv, .xlsx, .xls"
                )
            }, status=status.HTTP_400_BAD_REQUEST)

        if df.empty:
            return Response({
                "error": "The uploaded file is empty or contains no readable data."
            }, status=status.HTTP_400_BAD_REQUEST)

        # Convert Turkish/original column names to safe internal names
        original_columns = list(df.columns)
        safe_names, safe_to_original, original_to_safe = _build_safe_column_mapping(original_columns)

        result = _process_dataframe_upload(df, source_name=file.name)
        return Response(result, status=status.HTTP_200_OK)

    except Exception as e:
        return Response({"error": str(e)}, status=status.HTTP_400_BAD_REQUEST)


@api_view(['POST'])
def load_demo_dataset(request):
    """
    Load the built-in demo dataset without requiring a file upload.
    Uses the same _process_dataframe_upload helper as upload_file so
    temp_data is populated identically and the frontend upload flow
    receives the same response shape.
    """
    import os
    demo_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "sample_datasets",
        "apherai_demo.csv",
    )
    if not os.path.exists(demo_path):
        return Response({"error": "Demo dataset not found on server."}, status=404)
    try:
        df = pd.read_csv(demo_path)
        if df.empty:
            return Response({"error": "Demo dataset is empty."}, status=400)
        result = _process_dataframe_upload(df, source_name="apherai_demo.csv")
        return Response(result, status=status.HTTP_200_OK)
    except Exception as e:
        return Response({"error": str(e)}, status=status.HTTP_400_BAD_REQUEST)


# ----------------------------------------------------------------
# 1.5) Update feature types (AUTO: call this onChange from UI)
# ----------------------------------------------------------------

# ------------------------------------------------------------
# Step 2 — Data Validation & Feature Type Configuration
# ------------------------------------------------------------
@api_view(['POST'])
def update_feature_types(request):
    """
    Payload:
      {
        "overrides": { "colA": "numerical", "colB": "categorical" }
      }
    """
    df = _safe_df_from_temp()
    if df is None:
        return Response({"error": "No data found. Upload first."}, status=400)

    overrides = request.data.get("overrides") or {}
    cleaned = {}

    for k, v in overrides.items():
        if k in df.columns and str(v).lower() in ["numerical", "categorical"]:
            cleaned[k] = str(v).lower()

    temp_data["feature_type_overrides"] = cleaned

    # invalidate all downstream derived artifacts
    _reset_after_data_change()

    _add_workflow_event(
        step="feature_types",
        action="feature_types_updated",
        summary=f"Updated feature type overrides for {len(cleaned)} column(s)",
        details={"overrides": cleaned},
    )

    return Response({
        "columns": _columns_info(df),
        "saved_overrides": cleaned
    }, status=200)

@api_view(["GET"])
def numeric_invalid_diagnostics(request):
    df = _safe_df_from_temp()
    if df is None:
        return Response({"error": "No data found. Upload first."}, status=400)

    rows = []
    for col in df.columns:
        overrides = temp_data.get("feature_type_overrides") or {}
        auto_type = _infer_feature_type(df, col)
        selected_type = overrides.get(col, auto_type)
        

        if selected_type != "numerical":
            continue

        payload = _build_numeric_issue_payload(df, col)
        rows.append(payload)
        

    blocking = [r for r in rows if r["is_blocking"]]

    return Response({
        "summary": {
            "numerical_columns_checked": len(rows),
            "blocking_columns_count": len(blocking),
            "blocking_columns": [r["name"] for r in blocking],
        },
        "columns": rows,
    }, status=200)
@api_view(["POST"])
def apply_numeric_invalid_action(request):
    """
    Payload examples:

    {
      "column": "Age",
      "action": "set_invalid_to_missing"
    }

    {
      "column": "Glucose",
      "action": "replace_invalid_with_mean"
    }

    {
      "column": "BMI",
      "action": "replace_invalid_with_constant",
      "constant_value": 0
    }
    """
    df = _safe_df_from_temp()
    if df is None:
        return Response({"error": "No data found. Upload first."}, status=400)

    column = request.data.get("column")
    action = str(request.data.get("action", "")).strip().lower()
    constant_value = request.data.get("constant_value", None)

    if not column or column not in df.columns:
        return Response({"error": "Invalid column."}, status=400)

    overrides = temp_data.get("feature_type_overrides") or {}
    auto_type = _infer_feature_type(df, column)
    selected_type = overrides.get(column, auto_type)

    if selected_type != "numerical":
        return Response({
            "error": f"Column '{column}' is not currently selected as numerical."
        }, status=400)

    analysis = _analyze_numeric_column(df[column])
    normalized_series = analysis["normalized_series"].copy()
    invalid_mask = analysis["invalid_mask"].copy()

    if int(analysis["invalid_count"]) == 0:
        return Response({
            "message": f"Column '{column}' has no invalid numeric values.",
            "column": column,
            "columns": _columns_info(df),
            "preview": _preview_df(_restore_original_column_names(df)),
            "diagnostic": _build_numeric_issue_payload(df, column),
        }, status=200)

    valid_series = normalized_series[~invalid_mask].dropna()

    if action == "set_invalid_to_missing":
        fixed_series = normalized_series

    elif action == "replace_invalid_with_mean":
        if len(valid_series) == 0:
            return Response({"error": "No valid numeric values available to compute mean."}, status=400)
        fill_value = float(valid_series.mean())
        fixed_series = normalized_series.copy()
        fixed_series.loc[invalid_mask] = fill_value

    elif action == "replace_invalid_with_median":
        if len(valid_series) == 0:
            return Response({"error": "No valid numeric values available to compute median."}, status=400)
        fill_value = float(valid_series.median())
        fixed_series = normalized_series.copy()
        fixed_series.loc[invalid_mask] = fill_value

    elif action == "replace_invalid_with_zero":
        fixed_series = normalized_series.copy()
        fixed_series.loc[invalid_mask] = 0.0

    elif action == "replace_invalid_with_constant":
        try:
            fill_value = float(constant_value)
        except Exception:
            return Response({"error": "A valid numeric constant_value is required."}, status=400)

        fixed_series = normalized_series.copy()
        fixed_series.loc[invalid_mask] = fill_value

    else:
        return Response({
            "error": "Invalid action. Use one of: set_invalid_to_missing, replace_invalid_with_mean, replace_invalid_with_median, replace_invalid_with_zero, replace_invalid_with_constant."
        }, status=400)

    updated_df = df.copy()
    updated_df[column] = fixed_series

    temp_data["current_df"] = updated_df.copy()
    _reset_after_data_change()

    _add_workflow_event(
        step="data_cleaning",
        action="numeric_invalid_action_applied",
        summary=f"Invalid-value action '{action}' applied to '{_display_name(column)}' — {int(analysis['invalid_count'])} value(s) affected",
        details={
            "column_internal": column,
            "column_display": _display_name(column),
            "action": action,
            "affected": int(analysis["invalid_count"]),
        },
    )

    return Response({
        "message": f"Applied '{action}' to invalid values in column '{column}'.",
        "column": column,
        "columns": _columns_info(updated_df),
        "preview": _preview_df(_restore_original_column_names(updated_df)),
        "diagnostic": _build_numeric_issue_payload(updated_df, column),
    }, status=200)
    

@api_view(["POST"])
def apply_numeric_outlier_action(request):
    """
    Payload examples:

    {
      "column": "Age",
      "action": "set_outliers_to_missing"
    }

    {
      "column": "BMI",
      "action": "replace_outliers_with_median"
    }

    {
      "column": "Weight",
      "action": "replace_outliers_with_constant",
      "constant_value": 0
    }

    {
      "column": "Glucose",
      "action": "keep_as_is"
    }
    """
    df = _safe_df_from_temp()
    if df is None:
        return Response({"error": "No data found. Upload first."}, status=400)

    column = request.data.get("column")
    action = str(request.data.get("action", "")).strip().lower()
    constant_value = request.data.get("constant_value", None)

    if not column or column not in df.columns:
        return Response({"error": "Invalid column."}, status=400)

    overrides = temp_data.get("feature_type_overrides") or {}
    auto_type = _infer_feature_type(df, column)
    selected_type = overrides.get(column, auto_type)

    if selected_type != "numerical":
        return Response({
            "error": f"Column '{column}' is not currently selected as numerical."
        }, status=400)

    numeric_series = pd.to_numeric(df[column], errors="coerce")
    outlier_mask, lower, upper = _get_outlier_mask(numeric_series)

    if int(outlier_mask.sum()) == 0:
        return Response({
            "message": f"Column '{column}' has no detected outliers.",
            "column": column,
            "columns": _columns_info(df),
            "preview": _preview_df(_restore_original_column_names(df)),
            "diagnostic": _build_numeric_validation_diagnostic(df, column),
        }, status=200)

    updated_df = df.copy()
    valid_non_outliers = numeric_series[~outlier_mask].dropna()
    outlier_count = int(outlier_mask.sum())
    fill_value = None

    if action == "keep_as_is":
        pass

    elif action == "set_outliers_to_missing":
        updated_df.loc[outlier_mask, column] = np.nan

    elif action == "replace_outliers_with_mean":
        if len(valid_non_outliers) == 0:
            return Response({"error": "No valid non-outlier values available to compute mean."}, status=400)
        fill_value = float(valid_non_outliers.mean())
        updated_df.loc[outlier_mask, column] = fill_value

    elif action == "replace_outliers_with_median":
        if len(valid_non_outliers) == 0:
            return Response({"error": "No valid non-outlier values available to compute median."}, status=400)
        fill_value = float(valid_non_outliers.median())
        updated_df.loc[outlier_mask, column] = fill_value

    elif action == "replace_outliers_with_constant":
        try:
            fill_value = float(constant_value)
        except Exception:
            return Response({"error": "A valid numeric constant_value is required."}, status=400)
        updated_df.loc[outlier_mask, column] = fill_value

    else:
        return Response({
            "error": "Invalid action. Use one of: keep_as_is, set_outliers_to_missing, replace_outliers_with_mean, replace_outliers_with_median, replace_outliers_with_constant."
        }, status=400)

    temp_data["current_df"] = updated_df.copy()
    _reset_after_data_change()

    _event_details = {
        "column_internal": column,
        "column_display": _display_name(column),
        "action": action,
        "outliers_affected": outlier_count,
        "lower_bound": float(lower),
        "upper_bound": float(upper),
    }
    if fill_value is not None:
        _event_details["fill_value"] = fill_value

    _add_workflow_event(
        step="data_cleaning",
        action="outlier_action_applied",
        summary=f"Outlier action '{action}' applied to '{_display_name(column)}' — {outlier_count} outlier(s) affected",
        details=_event_details,
    )

    return Response({
        "message": f"Applied '{action}' to detected outliers in column '{column}'.",
        "column": column,
        "columns": _columns_info(updated_df),
        "preview": _preview_df(_restore_original_column_names(updated_df)),
        "diagnostic": _build_numeric_validation_diagnostic(updated_df, column),
    }, status=200)
# ----------------------------------------------------------------
# 1.6) Full validation overview
# ----------------------------------------------------------------
@api_view(["GET"])
def data_validation_overview(request):
    df = _safe_df_from_temp()
    if df is None:
        return Response({"error": "No data found. Upload first."}, status=400)

    diagnostics = [_build_feature_validation_diagnostic(df, col) for col in df.columns]
    summary = _build_validation_summary(df, diagnostics)
    gate = _validate_dataset_gate(diagnostics)

    return Response({
        "summary": summary,
        "gate": gate,
        "features": diagnostics,
        "columns": _columns_info(df),
        "preview": _preview_df(_restore_original_column_names(df)),
    }, status=200)


# ----------------------------------------------------------------
# 1.7) Drop column
# ----------------------------------------------------------------
@api_view(["POST"])
def drop_column(request):
    df = _safe_df_from_temp()
    if df is None:
        return Response({"error": "No data found. Upload first."}, status=400)

    column = request.data.get("column")
    if not column or column not in df.columns:
        return Response({"error": "Invalid column."}, status=400)

    updated_df = df.drop(columns=[column]).copy()
    safe_to_original = temp_data.get("column_name_map") or {}
    original_to_safe = temp_data.get("reverse_column_name_map") or {}

    original_name = safe_to_original.get(column)

    safe_to_original.pop(column, None)
    if original_name is not None:
        original_to_safe.pop(original_name, None)

    temp_data["column_name_map"] = safe_to_original
    temp_data["reverse_column_name_map"] = original_to_safe
    temp_data["current_df"] = updated_df

    overrides = temp_data.get("feature_type_overrides") or {}
    if column in overrides:
        del overrides[column]
    temp_data["feature_type_overrides"] = overrides

    shape_before = df.shape
    shape_after = updated_df.shape

    _reset_after_data_change()
    temp_data["last_optimization_results"] = None
    temp_data["last_optimization_context"] = None

    _add_workflow_event(
        step="data_cleaning",
        action="column_dropped",
        summary=f"Dropped column '{_display_name(column) or column}' — dataset now {shape_after[0]} rows × {shape_after[1]} cols",
        details={
            "column_internal": column,
            "column_display": original_name or column,
        },
        before={"rows": shape_before[0], "cols": shape_before[1]},
        after={"rows": shape_after[0], "cols": shape_after[1]},
    )

    diagnostics = [_build_feature_validation_diagnostic(updated_df, col) for col in updated_df.columns]
    summary = _build_validation_summary(updated_df, diagnostics)
    gate = _validate_dataset_gate(diagnostics)

    return Response({
        "message": f"Column '{column}' dropped successfully.",
        "summary": summary,
        "gate": gate,
        "features": diagnostics,
        "columns": _columns_info(updated_df),
        "preview": _preview_df(_restore_original_column_names(updated_df)),
    }, status=200)


# ----------------------------------------------------------------
# 1.8) Apply suggested fixes for text/categorical cleanup
# ----------------------------------------------------------------
@api_view(["POST"])
def apply_suggested_fixes(request):
    """
    Payload:
    {
      "column": "Gender",
      "fixes": ["trim_spaces", "lowercase", "collapse_spaces", "normalize_empty_to_nan"]
    }
    """
    df = _safe_df_from_temp()
    if df is None:
        return Response({"error": "No data found. Upload first."}, status=400)

    column = request.data.get("column")
    fixes = request.data.get("fixes") or []

    if not column or column not in df.columns:
        return Response({"error": "Invalid column."}, status=400)

    if not isinstance(fixes, list) or len(fixes) == 0:
        return Response({"error": "A non-empty fixes list is required."}, status=400)

    updated_df = df.copy()
    series = updated_df[column].copy()

    def _apply_fix(value):
        if pd.isna(value):
            return np.nan

        s = str(value)

        if "trim_spaces" in fixes:
            s = s.strip()

        if "lowercase" in fixes:
            s = s.lower()

        if "collapse_spaces" in fixes:
            s = re.sub(r"\s+", " ", s)

        if "remove_commas" in fixes:
            s = s.replace(",", "")

        if "normalize_empty_to_nan" in fixes:
            normalized = _normalize_missing_token(s)
            if pd.isna(normalized):
                return np.nan
            s = normalized

        return s

    updated_df[column] = series.apply(_apply_fix)
    temp_data["current_df"] = updated_df.copy()

    _reset_after_data_change()
    temp_data["last_optimization_results"] = None
    temp_data["last_optimization_context"] = None

    _add_workflow_event(
        step="data_cleaning",
        action="suggested_fixes_applied",
        summary=f"Applied {len(fixes)} fix(es) to column '{_display_name(column)}'",
        details={
            "column_internal": column,
            "column_display": _display_name(column),
            "fixes_applied": fixes,
        },
    )

    diagnostics = [_build_feature_validation_diagnostic(updated_df, col) for col in updated_df.columns]
    summary = _build_validation_summary(updated_df, diagnostics)
    gate = _validate_dataset_gate(diagnostics)

    return Response({
        "message": f"Suggested fixes applied to '{column}'.",
        "summary": summary,
        "gate": gate,
        "features": diagnostics,
        "columns": _columns_info(updated_df),
        "preview": _preview_df(_restore_original_column_names(updated_df)),
    }, status=200)


# ----------------------------------------------------------------
# 1.9) Encoding options for categorical -> numeric
# ----------------------------------------------------------------
@api_view(["POST"])
def column_encoding_options(request):
    df = _safe_df_from_temp()
    if df is None:
        return Response({"error": "No data found. Upload first."}, status=400)

    column = request.data.get("column")
    if not column or column not in df.columns:
        return Response({"error": "Invalid column."}, status=400)

    overrides = temp_data.get("feature_type_overrides") or {}
    auto_type = _infer_feature_type(df, column)
    selected_type = overrides.get(column, auto_type)

    series = df[column].apply(_normalize_category_value)
    categories = _get_clean_unique_categories(series)
    unique_count = len(categories)
    non_null = series.dropna()
    non_null_count = int(non_null.shape[0])
    unique_ratio = unique_count / max(non_null_count, 1)

    can_encode_text = unique_count >= 2

    eligible = selected_type == "categorical" and can_encode_text

    return Response({
        "column": column,
        "eligible": bool(eligible),
        "reason": None if eligible else "Only categorical columns with at least 2 unique groups can be converted.",
        "categories": categories,
        "unique_count": unique_count,
        "supports_binary": bool(eligible and unique_count >= 2),
        "supports_auto_numeric": bool(eligible),
        "warning": (
            "This column has many unique categories. Encoding it may make the model harder to interpret."
            if eligible and unique_count > 15 else None
        ),
    }, status=200)


# ----------------------------------------------------------------
# 1.10) Convert categorical -> numeric / binary
# ----------------------------------------------------------------
@api_view(["POST"])
def convert_categorical_to_numeric(request):
    """
    Modes:
      auto
      binary

    Payload auto:
    {
      "column": "Gender",
      "mode": "auto"
    }

    Payload binary:
    {
      "column": "RiskGroup",
      "mode": "binary",
      "positive_categories": ["High", "Very High"]
    }
    """
    df = _safe_df_from_temp()
    if df is None:
        return Response({"error": "No data found. Upload first."}, status=400)

    column = request.data.get("column")
    mode = str(request.data.get("mode", "auto")).lower().strip()

    if not column or column not in df.columns:
        return Response({"error": "Invalid column."}, status=400)

    overrides = temp_data.get("feature_type_overrides") or {}
    auto_type = _infer_feature_type(df, column)
    selected_type = overrides.get(column, auto_type)

    if selected_type != "categorical":
        return Response({"error": f"Column '{column}' is not categorical."}, status=400)

    series = df[column].apply(_normalize_category_value)
    categories = _get_clean_unique_categories(series)
    unique_count = len(categories)

    non_null = series.dropna()
    non_null_count = int(non_null.shape[0])
    unique_ratio = unique_count / max(non_null_count, 1)

    can_encode_text = unique_count >= 2

    if not can_encode_text:
        return Response({"error": "Only categorical columns with at least 2 unique values can be converted."}, status=400)

    if mode == "auto":
        mapping = {cat: idx for idx, cat in enumerate(categories)}

    elif mode == "binary":
        positive_categories = request.data.get("positive_categories") or []
        if not isinstance(positive_categories, list) or len(positive_categories) == 0:
            return Response({"error": "positive_categories must be a non-empty list."}, status=400)

        normalized_positive = {str(x).strip() for x in positive_categories}
        unknown = [x for x in normalized_positive if x not in categories]
        if unknown:
            return Response({
                "error": "Some selected categories do not exist in this column.",
                "unknown_categories": unknown,
            }, status=400)

        if len(normalized_positive) == len(categories):
            return Response({"error": "Binary mapping invalid: all categories cannot be 1."}, status=400)

        mapping = {cat: (1 if cat in normalized_positive else 0) for cat in categories}

    else:
        return Response({"error": "Invalid mode. Use 'auto' or 'binary'."}, status=400)


    encoded_values = sorted(set(mapping.values()))

    human_readable = {
        str(encoded_value): [
            str(category)
            for category, value in mapping.items()
            if value == encoded_value
        ]
        for encoded_value in encoded_values
    }

    mapping_payload = {
        "column": column,
        "display_name": _display_name(column),
        "type": "binary" if mode == "binary" else "categorical_auto",
        "encoding": {str(k): int(v) for k, v in mapping.items()},
        "human_readable": human_readable,
        "encoded_values": [int(v) for v in encoded_values],
    }

    updated_df = df.copy()
    updated_df[column] = series.map(mapping)

    overrides[column] = "categorical"
    temp_data["feature_type_overrides"] = overrides
    temp_data["current_df"] = updated_df.copy()

    temp_data.setdefault("column_encoding_mappings", {})
    temp_data["column_encoding_mappings"][column] = mapping_payload

    _reset_after_data_change()
    temp_data["last_optimization_results"] = None
    temp_data["last_optimization_context"] = None

    _add_workflow_event(
        step="data_cleaning",
        action="categorical_encoded",
        summary=f"Encoded column '{_display_name(column)}' via mode='{mode}' ({unique_count} unique categories → {len(encoded_values)} numeric value(s))",
        details={
            "column_internal": column,
            "column_display": _display_name(column),
            "mode": mode,
            "unique_category_count": unique_count,
            "encoded_values": encoded_values,
            "mapping_payload": mapping_payload,
        },
    )

    diagnostics = [_build_feature_validation_diagnostic(updated_df, col) for col in updated_df.columns]
    summary = _build_validation_summary(updated_df, diagnostics)
    gate = _validate_dataset_gate(diagnostics)

    return Response({
        "message": f"Column '{_display_name(column)}' converted successfully.",
        "mapping": mapping,
        "mapping_payload": mapping_payload,
        "summary": summary,
        "gate": gate,
        "features": diagnostics,
        "columns": _columns_info(updated_df),
        "preview": _preview_df(_restore_original_column_names(updated_df)),
    }, status=200)


# ----------------------------------------------------------------
# 1.11) Validation gate only
# ----------------------------------------------------------------
@api_view(["GET"])
def validate_dataset_gate(request):
    df = _safe_df_from_temp()
    if df is None:
        return Response({"error": "No data found. Upload first."}, status=400)

    diagnostics = [_build_feature_validation_diagnostic(df, col) for col in df.columns]
    gate = _validate_dataset_gate(diagnostics)
    return Response(gate, status=200)


# ----------------------------------------------------------------
# 2) Process Imputation
# ----------------------------------------------------------------

# ------------------------------------------------------------
# Step 4 — Imputation
# ------------------------------------------------------------
@api_view(['POST'])
def process_imputation(request):
    methods = request.data.get("methods") or {}
    df = _safe_df_from_temp()

    if df is None:
        return Response({"error": "Session expired. Please re-upload the file."}, status=400)

    if not isinstance(methods, dict):
        return Response({"error": "methods must be an object/dictionary."}, status=400)

    try:
        processed_df = df.copy()
        processor = DataProcessor(processed_df)

        # apply per-column methods sent from frontend
        for col_name, method in methods.items():
            if col_name not in processed_df.columns:
                continue

            method = str(method).strip().lower()

            if method == "none":
                continue

            # keep processor synced with latest dataframe after each change
            processor.df = processed_df
            processed_df = processor.apply_imputation(col_name, method)

        temp_data["current_df"] = processed_df.copy()

        # reset downstream derived artifacts after data change
        _reset_after_data_change()

        media_path = getattr(settings, "MEDIA_ROOT", os.path.join(os.getcwd(), "media"))
        os.makedirs(media_path, exist_ok=True)

        file_id = str(uuid4())[:8]
        filename = f"apherai_filled_data_{file_id}.csv"
        file_full_path = os.path.join(media_path, filename)

        download_df = _restore_original_column_names(processed_df)
        download_df.to_csv(file_full_path, index=False, encoding="utf-8-sig")

        download_url = request.build_absolute_uri(
            f"{settings.MEDIA_URL}{filename}"
        )

        updated_preview = _preview_df(
            _restore_original_column_names(processed_df),
            limit=10000
        )

        applied = {c: m for c, m in methods.items() if c in processed_df.columns and str(m).strip().lower() != "none"}
        _add_workflow_event(
            step="imputation",
            action="imputation_applied",
            summary=f"Applied imputation to {len(applied)} column(s)",
            details={"applied_methods": applied},
        )

        return Response({
            "preview": updated_preview,
            "columns": _columns_info(processed_df),
            "download_url": download_url,
            "applied_methods": methods,
        }, status=status.HTTP_200_OK)

    except Exception as e:
        return Response({"error": str(e)}, status=500)


@api_view(['GET'])
def export_current_data(request):
    df = _safe_df_from_temp()
    if df is None:
        return Response({"error": "No data found. Please upload/process first."}, status=400)

    try:
        media_path = getattr(settings, "MEDIA_ROOT", os.path.join(os.getcwd(), "media"))
        os.makedirs(media_path, exist_ok=True)

        file_id = str(uuid4())[:8]
        filename = f"apherai_current_data_{file_id}.csv"
        file_full_path = os.path.join(media_path, filename)

        download_df = _restore_original_column_names(df)
        download_df.to_csv(file_full_path, index=False, encoding="utf-8-sig")

        download_url = request.build_absolute_uri(
            f"{settings.MEDIA_URL}{filename}"
        )

        return Response({
            "download_url": download_url,
            "filename": filename,
        }, status=status.HTTP_200_OK)

    except Exception as e:
        return Response({"error": str(e)}, status=500)

# ----------------------------------------------------------------
# 2.5) Label Stats
# ----------------------------------------------------------------
@api_view(['POST'])
def label_stats(request):
    df = _safe_df_from_temp()
    target_column = request.data.get("target")

    if df is None:
        return Response({"error": "No data found. Please upload/process first."}, status=400)

    if not target_column or target_column not in df.columns:
        return Response({"error": "Invalid target column."}, status=400)

    try:
        X_raw, y, le = _build_X_y_any(df, target_column)
        stats = _label_stats_from_y(y, le)

        return Response({
            "target": target_column,
            "n_classes": int(len(np.unique(y))),
            **stats
        }, status=status.HTTP_200_OK)

    except Exception as e:
        return Response({"error": str(e)}, status=400)


# ------------------------------------------------------------
# Step 5 — Feature Ranking & Selection
# ------------------------------------------------------------
@api_view(['POST'])
def feature_ranking(request):
    df = _safe_df_from_temp()
    target_column = request.data.get("target")
    method = (request.data.get("method") or "anova").lower()
    limit = int(request.data.get("limit", 25))

    # NEW — must match training strategy
    evaluation_mode = (
        request.data.get("evaluation_mode")
        or request.data.get("mode")
        or "split"
    ).lower()
    test_size = float(request.data.get("test_size", 0.2))
    k_folds = int(request.data.get("k_folds", 5))

    if df is None:
        return Response({"error": "No data found. Please upload/process first."}, status=400)
    if not target_column or target_column not in df.columns:
        return Response({"error": "Invalid target column."}, status=400)
    if method not in ["anova", "chi2", "mutual_info", "kruskal", "mrmr"]:
        return Response({"error": "Invalid feature selection method."}, status=400)
    if evaluation_mode not in ["split", "kfold", "split_kfold"]:
        return Response({"error": "Invalid evaluation_mode."}, status=400)

    if limit < 1:
        limit = 25

    try:
        ranked = _compute_feature_ranking(
            df, target_column,
            method=method,
            evaluation_mode=evaluation_mode,
            test_size=test_size,
            k_folds=k_folds,
        )

        limited = ranked[:limit]

        top_features = [r["name"] for r in limited[:5]] if limited else []
        _add_workflow_event(
            step="feature_ranking",
            action="features_ranked",
            summary=f"Ranked {len(ranked)} features using '{method}' — top: {', '.join(top_features)}",
            details={"method": method, "target": target_column, "total_features": len(ranked), "top_5": top_features},
        )

        temp_data["last_feature_ranking"] = {
            "method": method,
            "scoring": None,
            "scores": {
                str(r.get("display_name") or r.get("name")): float(r.get("score") or 0.0)
                for r in ranked
                if r.get("score") is not None
            },
            "ranked_features": ranked,
            "displayed_features": limited,
            "total_features": len(ranked),
        }
        return Response({
            "target": target_column,
            "method": method,
            "evaluation_mode": evaluation_mode,
            "total_features": len(ranked),
            "displayed_features": len(limited),
            "chart_data": limited,
            "ranked_features": limited,
        }, status=200)

    except Exception as e:
        return Response({"error": str(e)}, status=500)
# ----------------------------------------------------------------
# 2.6) Apply Balancing
# ----------------------------------------------------------------

# ------------------------------------------------------------
# Step 6 — Class Balancing
# ------------------------------------------------------------
@api_view(['POST'])
def apply_balancing(request):
    df = _safe_df_from_temp()
    target_column = request.data.get("target")
    method = (request.data.get("method") or "").lower()
    params = request.data.get("params") or {}
    strategy = (params.get("strategy") or "auto").lower()

    if df is None:
        return Response({"error": "No data found. Please upload/process first."}, status=400)

    if not target_column or target_column not in df.columns:
        return Response({"error": "Invalid target column."}, status=400)

    if method not in ["random_oversample", "random_undersample", "smote", "adasyn"]:
        return Response({"error": "Invalid balancing method."}, status=400)

    try:
        X_raw, y, le = _build_X_y_any(df, target_column)
        before_stats = _label_stats_from_y(y, le)

        preprocess, _, _ = _build_preprocess_pipeline(df, target_column)
        X_matrix = preprocess.fit_transform(X_raw)
        X_matrix = pd.DataFrame(X_matrix)

        if method == "random_oversample":
            Xb, yb = _random_oversample_multiclass(X_matrix, y)

        elif method == "random_undersample":
            Xb, yb = _random_undersample_multiclass(X_matrix, y)

        elif method == "smote":
            if not IMBLEARN_AVAILABLE:
                return Response({"error": "SMOTE requires 'imbalanced-learn'. Run: pip install imbalanced-learn"}, status=400)
            sm = SMOTE(sampling_strategy=strategy, random_state=42)
            Xb, yb = sm.fit_resample(X_matrix, y)

        elif method == "adasyn":
            if not IMBLEARN_AVAILABLE:
                return Response({"error": "ADASYN requires 'imbalanced-learn'. Run: pip install imbalanced-learn"}, status=400)
            ad = ADASYN(sampling_strategy=strategy, random_state=42)
            Xb, yb = ad.fit_resample(X_matrix, y)

        after_stats = _label_stats_from_y(yb, le)

        # Store balancing metadata for use during model training
        store = temp_data.get("balanced_store") or {}
        store[target_column] = {
            "before": before_stats,
            "after": after_stats,
            "method": method,
            "strategy": strategy,
        }
        temp_data["balanced_store"] = store

        # Optional: allow downloading the balanced dataset
        media_path = getattr(settings, 'MEDIA_ROOT', os.path.join(os.getcwd(), 'media'))
        os.makedirs(media_path, exist_ok=True)

        balanced_df = pd.DataFrame(Xb).copy()
        balanced_df[target_column] = [
            le.inverse_transform([int(v)])[0] if le is not None else v for v in yb
        ]

        filename = f"balanced_{method}_{target_column}.csv"
        full_path = os.path.join(media_path, filename)
        balanced_df.to_csv(full_path, index=False)

        download_url = request.build_absolute_uri(
            f"{settings.MEDIA_URL}{filename}"
        ) + f"?t={int(time.time())}"

        _add_workflow_event(
            step="balancing",
            action="balancing_applied",
            summary=f"Applied '{method}' balancing on target '{target_column}'",
            details={"method": method, "target": target_column, "strategy": strategy},
            before=before_stats,
            after=after_stats,
        )

        return Response({
            "target": target_column,
            "method": method,
            "before": before_stats,
            "after": after_stats,
            "download_url": download_url
        }, status=200)

    except Exception as e:
        return Response({"error": str(e)}, status=400)

# ------------------------------------------------------------
# Step 7 — Hyperparameter Optimization
# ------------------------------------------------------------
@api_view(["POST"])
def optimize_models(request):
    df = _safe_df_from_temp()
    if df is None or df.empty:
        return Response({"error": "No dataset uploaded yet."}, status=400)

    try:
        target = request.data.get("target")
        mode = (request.data.get("mode") or "split").lower()
        test_size = float(request.data.get("test_size", 0.2))
        k_folds = int(request.data.get("k_folds", 5))
        selected_models = request.data.get("selected_models", [])
        use_feature_selection = bool(request.data.get("use_feature_selection", False))
        selected_features = request.data.get("selected_features", []) or []

        optimization_method = request.data.get("optimization_method", "random")
        optimization_metric = request.data.get("optimization_metric", "f1")
        optimization_level = request.data.get("optimization_level", "balanced")
        random_seed = int(request.data.get("random_seed", 42))

        # validation
        if not target:
            return Response({"error": "Target column is required."}, status=400)
        if not selected_models:
            return Response({"error": "Please select at least one model."}, status=400)
        if mode not in ["split", "kfold", "split_kfold"]:
            return Response({"error": "Invalid mode."}, status=400)
        if optimization_level not in ["fast", "balanced", "deep"]:
            return Response({"error": "Invalid optimization_level."}, status=400)

        X_raw, y, le = _build_X_y_any(df, target)
        n_classes = int(len(np.unique(y)))

        # balancing — applied flag check
        balance_info = temp_data.get("balanced_store", {}).get(target)
        use_balanced = balance_info is not None
        balance_method = balance_info.get("method") if use_balanced else None
        balance_strategy = balance_info.get("strategy", "auto") if use_balanced else "auto"

        results = []
        errors = []

        for model_name in selected_models:
            model_obj = _get_model_by_name(model_name)
            if model_obj is None:
                errors.append({
                    "model_name": model_name,
                    "error": "Unsupported model.",
                })
                continue

            # model-specific preprocess
            preprocess, _, _ = _build_preprocess_pipeline(
                df, target, model_name=model_name
            )

            try:
                # mode-aware optimization
                if mode == "split":
                    result = _optimize_one_model_split(
                        model_name=model_name,
                        model=model_obj,
                        X_raw=X_raw,
                        y=y,
                        preprocess=preprocess,
                        test_size=test_size,
                        use_feature_selection=use_feature_selection,
                        selected_features=selected_features,
                        use_balanced=use_balanced,
                        balance_method=balance_method,
                        balance_strategy=balance_strategy,
                        optimization_method=optimization_method,
                        optimization_metric=optimization_metric,
                        optimization_cv=OPTIMIZATION_CV,
                        optimization_level=optimization_level,
                        num_trials=0,  # ignored — comes from level
                        random_seed=random_seed,
                        n_classes=n_classes,
                    )
                elif mode == "kfold":
                    result = _optimize_one_model_kfold(
                        model_name=model_name,
                        model=model_obj,
                        X_raw=X_raw,
                        y=y,
                        preprocess=preprocess,
                        k_folds=k_folds,
                        use_feature_selection=use_feature_selection,
                        selected_features=selected_features,
                        use_balanced=use_balanced,
                        balance_method=balance_method,
                        balance_strategy=balance_strategy,
                        optimization_method=optimization_method,
                        optimization_metric=optimization_metric,
                        optimization_cv=OPTIMIZATION_CV,
                        optimization_level=optimization_level,
                        num_trials=0,
                        random_seed=random_seed,
                        n_classes=n_classes,
                    )
                elif mode == "split_kfold":
                    result = _optimize_one_model_split_kfold(
                        model_name=model_name,
                        model=model_obj,
                        X_raw=X_raw,
                        y=y,
                        preprocess=preprocess,
                        test_size=test_size,
                        k_folds=k_folds,
                        use_feature_selection=use_feature_selection,
                        selected_features=selected_features,
                        use_balanced=use_balanced,
                        balance_method=balance_method,
                        balance_strategy=balance_strategy,
                        optimization_method=optimization_method,
                        optimization_metric=optimization_metric,
                        optimization_cv=OPTIMIZATION_CV,
                        optimization_level=optimization_level,
                        num_trials=0,
                        random_seed=random_seed,
                        n_classes=n_classes,
                    )

                results.append(result)

            except Exception as e:
                errors.append({
                    "model_name": model_name,
                    "error": str(e),
                })

        results = sorted(
            results,
            key=lambda x: (-999 if x.get("best_score") is None else -x["best_score"])
        )

        num_trials_used = OPTIMIZATION_TRIALS_BY_LEVEL.get(optimization_level, 35)
        for item in results:
            item["final_training_mode"] = (
                "optimized"
                if item.get("optimization_status") == "success"
                else "default"
            )
            # Stamp per-request metadata onto each result so it survives merging
            item.setdefault("optimization_metric", optimization_metric)
            item.setdefault("optimization_method", optimization_method)
            item.setdefault("optimization_level", optimization_level)
            item.setdefault("num_trials", num_trials_used)
            item.setdefault("random_seed", random_seed)

        # Merge with existing results keyed by model_name (new beats old)
        existing = list(temp_data.get("last_optimization_results") or [])
        result_map = {r["model_name"]: r for r in existing}
        for r in results:
            result_map[r["model_name"]] = r
        merged = sorted(
            result_map.values(),
            key=lambda x: (-999 if x.get("best_score") is None else -x["best_score"]),
        )

        recommended_model = merged[0]["model_name"] if merged else None

        temp_data["last_optimization_results"] = merged
        temp_data["last_optimization_context"] = {
            "target": target,
            "mode": mode,
            "test_size": test_size,
            "k_folds": k_folds,
            "selected_models": list(selected_models),
            "use_feature_selection": use_feature_selection,
            "selected_features": list(selected_features),
            "used_balanced_data": use_balanced,
            "balancing_info": balance_method,
            "optimization_method": optimization_method,
            "optimization_metric": optimization_metric,
            "optimization_cv": OPTIMIZATION_CV,
            "optimization_level": optimization_level,
            "num_trials": OPTIMIZATION_TRIALS_BY_LEVEL.get(optimization_level, 35),
            "random_seed": random_seed,
            "n_classes": n_classes,
            "recommended_model": recommended_model,
        }

        successful = [r["model_name"] for r in results if r.get("optimization_status") == "success"]
        _add_workflow_event(
            step="optimization",
            action="models_optimized",
            summary=f"Optimized {len(successful)}/{len(results)} model(s) — level: {optimization_level}",
            details={
                "target": target,
                "method": optimization_method,
                "level": optimization_level,
                "models_attempted": list(selected_models),
                "models_optimized": successful,
                "recommended_model": recommended_model,
            },
        )

        return Response({
            "optimization_results": results,
            "recommended_model": recommended_model,
            "errors": errors,
        }, status=200)

    except Exception as e:
        return Response({"error": str(e)}, status=500)
    
    
def _build_models_from_selected_training_models(selected_training_models):
    if not isinstance(selected_training_models, list):
        raise ValueError("selected_training_models must be a list.")

    final_models = {}

    for item in selected_training_models:
        model_name = item.get("model_name")
        mode = (item.get("mode") or "default").lower()
        params = item.get("params") or {}

        if not model_name:
            continue

        if mode == "excluded":
            continue

        model = _get_model_by_name(model_name)
        if model is None:
            raise ValueError(f"Unsupported model: {model_name}")

        if mode == "optimized" and params:
            clean_params = {}
            for k, v in params.items():
                clean_key = k.replace("classifier__", "")

                # Fix 1: convert string-encoded tuples back to actual Python tuples
                if isinstance(v, str) and v.startswith("(") and v.endswith(")"):
                    try:
                        import ast
                        v = ast.literal_eval(v)
                    except Exception:
                        pass

                # Fix 2: skip None/null values coming from JSON
                if v is None:
                    continue

                clean_params[clean_key] = v

            try:
                model.set_params(**clean_params)
            except Exception as e:
                # Fix 3: if set_params fails, fall back to default params instead of crashing
                import logging
                logging.warning(
                    f"[ApherAI] Failed to apply optimized params for {model_name}: {e}. "
                    f"Falling back to default params."
                )
                model = _get_model_by_name(model_name)  # reset to default

        final_models[model_name] = model

    return final_models
def _sanitize_json_value(v):
    """Convert inf/nan to None for JSON compliance."""
    if v is None:
        return None
    try:
        f = float(v)
        if f != f or f == float('inf') or f == float('-inf'):  # nan or inf
            return None
        return f
    except (TypeError, ValueError):
        return v


def _sanitize_model_result(result: dict) -> dict:
    """Recursively sanitize a model result dict for JSON compliance."""
    sanitized = {}
    for k, v in result.items():
        if isinstance(v, dict):
            sanitized[k] = _sanitize_model_result(v)
        elif isinstance(v, list):
            sanitized[k] = [
                _sanitize_model_result(i) if isinstance(i, dict)
                else (_sanitize_json_value(i) if isinstance(i, (int, float)) else i)
                for i in v
            ]
        elif isinstance(v, float):
            sanitized[k] = _sanitize_json_value(v)
        else:
            sanitized[k] = v
    return sanitized

def _safe_round(v, digits=4):
    if v is None:
        return None
    try:
        return round(float(v), digits)
    except Exception:
        return None


def _looks_like_leakage_name(col_name: str, target_name: str) -> bool:
    col_lower = str(col_name).strip().lower()
    target_lower = str(target_name).strip().lower()

    suspicious_keywords = {
        "target", "label", "class", "outcome", "result",
        "final", "prediction", "pred", "status", "diagnosis"
    }

    if col_lower == target_lower:
        return True

    if target_lower and target_lower in col_lower:
        return True

    return any(k in col_lower for k in suspicious_keywords)


def _detect_leakage_flags(df: pd.DataFrame, target_column: str):
    """
    Conservative leakage scan:
    - exact duplicate of target
    - suspicious column names
    - identifier-like columns
    This is intentionally risk-based, not a hard verdict.
    """
    if target_column not in df.columns:
        return []

    target_series = df[target_column].astype(str).fillna("__missing__")
    flags = []

    for col in df.columns:
        if col == target_column:
            continue

        reasons = []

        try:
            col_series = df[col]

            # exact/near duplicate after string normalization
            col_as_str = col_series.astype(str).fillna("__missing__")
            same_ratio = float((col_as_str == target_series).mean())
            if same_ratio >= 0.98:
                reasons.append("This column is almost identical to the target.")

            # suspicious naming
            if _looks_like_leakage_name(col, target_column):
                reasons.append("Column name looks closely related to the target or final outcome.")

            # id-like already known as a potential leakage source
            if _looks_like_id_column(col_series, col):
                reasons.append("This column looks identifier-like and may leak row identity.")

            if reasons:
                risk = "high" if len(reasons) >= 2 or same_ratio >= 0.98 else "medium"
                flags.append({
                    "feature": col,
                    "risk": risk,
                    "reasons": reasons[:2],
                })
        except Exception:
            continue

    # sort high first, keep UI concise later
    flags = sorted(flags, key=lambda x: (x["risk"] != "high", x["feature"]))
    return flags


def _safe_round_or_none(v, digits=4):
    if v is None:
        return None
    try:
        v = float(v)
        if np.isnan(v) or np.isinf(v):
            return None
        return round(v, digits)
    except Exception:
        return None


def _compute_classification_metrics(y_true, y_pred, y_proba=None, n_classes=None):
    if n_classes is None:
        n_classes = len(np.unique(y_true))

    avg = "binary" if n_classes == 2 else "macro"

    metrics = {
        "accuracy": _safe_round_or_none(accuracy_score(y_true, y_pred)),
        "precision": _safe_round_or_none(
            precision_score(y_true, y_pred, average=avg, zero_division=0)
        ),
        "recall": _safe_round_or_none(
            recall_score(y_true, y_pred, average=avg, zero_division=0)
        ),
        "f1": _safe_round_or_none(
            f1_score(y_true, y_pred, average=avg, zero_division=0)
        ),
        "auc": None,
    }

    if y_proba is not None:
        try:
            if n_classes == 2:
                metrics["auc"] = _safe_round_or_none(
                    roc_auc_score(y_true, y_proba[:, 1])
                )
            else:
                metrics["auc"] = _safe_round_or_none(
                    roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro")
                )
        except Exception:
            metrics["auc"] = None

    return metrics


def _build_overfitting_summary(train_metrics, eval_metrics, evaluation_mode: str):
    """
    General overfitting summary for all metrics:
    accuracy, precision, recall, f1, auc.
    Works for split, kfold, and split_kfold.
    """

    metric_keys = ["accuracy", "precision", "recall", "f1", "auc"]

    gaps = {}
    abs_gaps = {}

    for m in metric_keys:
        train_v = train_metrics.get(m) if train_metrics else None
        eval_v = eval_metrics.get(m) if eval_metrics else None

        if train_v is None or eval_v is None:
            gaps[m] = None
            abs_gaps[m] = None
        else:
            gap = float(train_v) - float(eval_v)
            gaps[m] = _safe_round_or_none(gap)
            abs_gaps[m] = _safe_round_or_none(abs(gap))

    valid_abs_gaps = [v for v in abs_gaps.values() if v is not None]
    largest_gap = max(valid_abs_gaps) if valid_abs_gaps else 0.0

    status = "good"
    title = "Healthy Generalization"
    message = "Training and evaluation performance are reasonably close."

    if largest_gap >= 0.12:
        status = "warning"
        title = "Possible Overfitting"
        message = "At least one training/evaluation metric has a noticeable gap."
    elif largest_gap >= 0.07:
        status = "attention"
        title = "Slight Training Gap"
        message = "There is a mild gap between training and evaluation performance."

    return {
        "status": status,
        "title": title,
        "message": message,
        "evaluation_mode": evaluation_mode,

        "train_metrics": train_metrics,
        "eval_metrics": eval_metrics,
        "gaps": gaps,
        "abs_gaps": abs_gaps,

        # Backward compatibility fields for older frontend versions
        "train_accuracy": train_metrics.get("accuracy") if train_metrics else None,
        "test_accuracy": eval_metrics.get("accuracy") if eval_metrics else None,
        "train_precision": train_metrics.get("precision") if train_metrics else None,
        "test_precision": eval_metrics.get("precision") if eval_metrics else None,
        "train_recall": train_metrics.get("recall") if train_metrics else None,
        "test_recall": eval_metrics.get("recall") if eval_metrics else None,
        "train_f1": train_metrics.get("f1") if train_metrics else None,
        "test_f1": eval_metrics.get("f1") if eval_metrics else None,
        "train_auc": train_metrics.get("auc") if train_metrics else None,
        "test_auc": eval_metrics.get("auc") if eval_metrics else None,

        "gap_accuracy": gaps.get("accuracy"),
        "gap_precision": gaps.get("precision"),
        "gap_recall": gaps.get("recall"),
        "gap_f1": gaps.get("f1"),
        "gap_auc": gaps.get("auc"),
    }

def _build_leakage_summary(flags, test_f1, test_acc):
    """
    Conservative user-facing message.
    Strong performance alone is NOT leakage.
    """
    top_flags = flags[:3]

    if not top_flags:
        return {
            "status": "good",
            "title": "No Clear Leakage Signs",
            "message": "No obvious target-related or identifier-like columns were flagged.",
            "flagged_count": 0,
            "flagged_features": [],
        }

    status = "attention"
    title = "Review Recommended"
    message = "Some columns look too close to the target or row identity and should be reviewed."

    high_count = sum(1 for f in top_flags if f["risk"] == "high")
    if high_count > 0:
        status = "warning"
        title = "Potential Data Leakage"
        message = "At least one flagged column looks strongly suspicious and should be reviewed."

    return {
        "status": status,
        "title": title,
        "message": message,
        "flagged_count": len(flags),
        "flagged_features": top_flags,
    }

# ------------------------------------------------------------
# Step 8 — Model Training & Evaluation
# ------------------------------------------------------------
@api_view(['POST'])
def train_models(request):
    df = _safe_df_from_temp()
    target_column = request.data.get('target')

    if df is None:
        return Response({"error": "No data found. Please upload first."}, status=400)

    if not target_column or target_column not in df.columns:
        return Response({"error": "Invalid target column."}, status=400)

    import traceback
    try:
        balanced_store = temp_data.get("balanced_store") or {}
        balance_cfg = balanced_store.get(target_column)
        use_balanced = balance_cfg is not None

        X_raw, y, le = _build_X_y_any(df, target_column)
        n_classes = int(len(np.unique(y)))
        if n_classes < 2:
            return Response({"error": "Target must have at least 2 classes."}, status=400)

        leakage_flags = _detect_leakage_flags(df, target_column)
        mode = (request.data.get("mode") or "split").lower()
        test_size = float(request.data.get("test_size", 0.2))
        k_folds = int(request.data.get("k_folds", 5))

        if mode not in ["split", "kfold", "split_kfold"]:
            return Response(
                {"error": "mode must be either 'split', 'kfold', or 'split_kfold'"},
                status=400
            )

        if mode in ["split", "split_kfold"] and (test_size <= 0 or test_size >= 1):
            return Response({"error": "test_size must be between 0 and 1"}, status=400)

        if mode in ["kfold", "split_kfold"] and (k_folds < 2 or k_folds > 10):
            return Response({"error": "k_folds must be between 2 and 10"}, status=400)

        

        # -----------------------------
        # Model selection
        # -----------------------------
        selected_training_models = request.data.get("selected_training_models") or []
        selected_models = request.data.get("selected_models") or []

        if selected_training_models:
            try:
                models = _build_models_from_selected_training_models(selected_training_models)
            except Exception as e:
                return Response({"error": str(e)}, status=400)

            if not models:
                return Response(
                    {"error": "No models left for training after exclusions."},
                    status=400
                )

            selected_models = list(models.keys())

        else:
            available_model_names = [
                "Decision Tree",
                "Logistic Regression",
                "KNN",
                "SVM",
                "Naive Bayes",
                "Neural Network",
                "XGBoost",
                "CatBoost",
                "LightGBM",
                "AdaBoost",
                "Random Forest",
            ]

            models = {
                name: _get_model_by_name(name)
                for name in available_model_names
            }
            

            if not isinstance(selected_models, list):
                return Response({"error": "selected_models must be a list"}, status=400)

            invalid_models = [m for m in selected_models if m not in models]
            if invalid_models:
                return Response(
                    {"error": f"Invalid model names: {invalid_models}"},
                    status=400
                )

            if len(selected_models) == 0:
                return Response({"error": "Please select at least one model."}, status=400)

            models = {k: v for k, v in models.items() if k in selected_models}

        class_names = [str(c) for c in le.classes_]
        model_results = []
        
        
        
        # -----------------------------
        # Feature selection (with per-model support)
        # -----------------------------
        selected_features = request.data.get("selected_features") or []
        selected_features_per_model = request.data.get("selected_features_per_model") or {}

        use_feature_selection = (
            len(selected_features) > 0 
            or len(selected_features_per_model) > 0
        )
        use_per_model_selection = len(selected_features_per_model) > 0

        def _get_features_for_model(model_name):
            """Priority: per_model > global > none"""
            if use_per_model_selection and model_name in selected_features_per_model:
                return selected_features_per_model[model_name]
            if selected_features:
                return selected_features
            return None
        

        # -----------------------------
        # Balancing
        # -----------------------------
        balance_method = balance_cfg.get("method") if use_balanced else None
        balance_strategy = balance_cfg.get("strategy", "auto") if use_balanced else "auto"

        # optimization is handled by separate endpoint now
        use_optimization = any(
            item.get("mode") == "optimized"
            for item in selected_training_models
        ) if selected_training_models else False

        # =========================================================
        # MODE: SPLIT
        # =========================================================
        if mode == "split":
            X_train_raw, X_test_raw, y_train, y_test = train_test_split(
                X_raw, y, test_size=test_size, stratify=y, random_state=42
            )

            for name, model in models.items():
                preprocess, num_cols, cat_cols = _build_preprocess_pipeline(
                    df, target_column, model_name=name
                )

                X_train_proc = preprocess.fit_transform(X_train_raw)
                X_test_proc = preprocess.transform(X_test_raw)

                try:
                    proc_feature_names = list(preprocess.get_feature_names_out())
                except Exception:
                    proc_feature_names = [f"Feature_{i}" for i in range(X_train_proc.shape[1])]

                X_train_proc = pd.DataFrame(X_train_proc, columns=proc_feature_names).astype(float)
                X_test_proc = pd.DataFrame(X_test_proc, columns=proc_feature_names).astype(float)

                model_features = _get_features_for_model(name) 

                if model_features:
                    X_train_proc, X_test_proc = _filter_selected_features(
                        X_train_proc,
                        X_test_proc,
                        preprocess=preprocess,
                        selected_features=model_features
                    )

                y_train_model = y_train.copy()

                if use_balanced:
                    X_train_proc, y_train_model = _apply_balance_method(
                        X_train_proc,
                        y_train_model,
                        balance_method,
                        balance_strategy
                    )

                pipe = Pipeline([
                    ("classifier", clone(model))
                ])

                pipe.fit(X_train_proc, y_train_model)
                # ===== NEW: store trained artifact =====
                temp_data["trained_artifacts"][name] = {
                    "model": pipe,
                    "preprocess": preprocess,
                    "selected_features": list(model_features) if model_features else None,
                    "feature_names": list(X_train_proc.columns),
                    "target": target_column,
                    "mode": mode,
                    "n_classes": n_classes,
                    "class_names": class_names,
                    "numeric_features": list(num_cols),
                    "categorical_features": list(cat_cols),

                    "raw_feature_schema": _build_raw_feature_schema(
                        X_raw,
                        num_cols=num_cols,
                        cat_cols=cat_cols,
                    ),
                    "feature_type_overrides": dict(temp_data.get("feature_type_overrides", {})),
                    "target_mapping": _get_target_mapping(target_column),

                    "X_train": X_train_proc.copy(),
                    "y_train": np.array(y_train_model).copy(),

                    "X_eval": X_test_proc.copy(),
                    "y_eval": np.array(y_test).copy(),

                    "X_train_raw": X_train_raw.reset_index(drop=True).copy(),
                    "X_eval_raw": X_test_raw.reset_index(drop=True).copy(),
                }
                # =======================================
                best_params = model.get_params()
                best_opt_score = None

                y_pred = pipe.predict(X_test_proc)

                y_proba = None
                try:
                    y_proba = pipe.predict_proba(X_test_proc)
                except Exception:
                    y_proba = None

                y_true_eval = y_test
                cm_matrix = confusion_matrix(y_true_eval, y_pred).tolist()

                acc = accuracy_score(y_true_eval, y_pred)
                if n_classes == 2:
                    prec = precision_score(y_true_eval, y_pred, zero_division=0)
                    rec = recall_score(y_true_eval, y_pred, zero_division=0)
                    f1 = f1_score(y_true_eval, y_pred, zero_division=0)
                else:
                    prec = precision_score(y_true_eval, y_pred, average="macro", zero_division=0)
                    rec = recall_score(y_true_eval, y_pred, average="macro", zero_division=0)
                    f1 = f1_score(y_true_eval, y_pred, average="macro", zero_division=0)

                auc = None
                errors = None

                if y_proba is not None:
                    try:
                        if n_classes == 2:
                            auc = roc_auc_score(y_true_eval, y_proba[:, 1])
                        else:
                            auc = roc_auc_score(y_true_eval, y_proba, multi_class="ovr", average="macro")
                        
                        # Guard against inf/nan values in AUC before serialization
                        if auc is not None and (auc != auc or auc == float('inf') or auc == float('-inf')):
                            auc = None
                        elif auc is not None:
                            auc = round(float(auc), 4)
                    except Exception:
                        auc = None

                if y_proba is not None and n_classes == 2:
                    y_score = y_proba[:, 1]
                    mae = mean_absolute_error(y_true_eval, y_score)
                    mse = mean_squared_error(y_true_eval, y_score)
                    rmse = float(np.sqrt(mse))
                    mxerr = max_error(y_true_eval, y_score)
                    errors = {
                        "mae": round(float(mae), 6),
                        "mse": round(float(mse), 6),
                        "rmse": round(float(rmse), 6),
                        "max_error": round(float(mxerr), 6),
                    }

                cm_binary = None
                if n_classes == 2:
                    tn, fp, fn, tp = confusion_matrix(y_true_eval, y_pred, labels=[0, 1]).ravel()
                    cm_binary = {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}

                train_acc = None
                train_f1 = None

                try:
                    y_train_pred = pipe.predict(X_train_proc)
                    train_acc = accuracy_score(y_train_model, y_train_pred)

                    if n_classes == 2:
                        train_f1 = f1_score(y_train_model, y_train_pred, zero_division=0)
                    else:
                        train_f1 = f1_score(y_train_model, y_train_pred, average="macro", zero_division=0)
                except Exception:
                    train_acc = None
                    train_f1 = None

                train_proba = None
                try:
                    if hasattr(pipe, "predict_proba"):
                        train_proba = pipe.predict_proba(X_train_proc)
                except Exception:
                    train_proba = None

                train_metrics = _compute_classification_metrics(
                    y_true=y_train_model,
                    y_pred=y_train_pred,
                    y_proba=train_proba,
                    n_classes=n_classes,
                )

                eval_metrics = {
                    "accuracy": round(float(acc), 4),
                    "precision": round(float(prec), 4),
                    "recall": round(float(rec), 4),
                    "f1": round(float(f1), 4),
                    "auc": None if auc is None else round(float(auc), 4),
                }

                overfitting_summary = _build_overfitting_summary(
                    train_metrics=train_metrics,
                    eval_metrics=eval_metrics,
                    evaluation_mode=mode,
                )

                leakage_summary = _build_leakage_summary(
                    flags=leakage_flags,
                    test_f1=f1,
                    test_acc=acc,
                )

                model_results.append({
                    "model_name": name,
                    "accuracy": round(float(acc), 4),
                    "precision": round(float(prec), 4),
                    "recall": round(float(rec), 4),
                    "f1": round(float(f1), 4),
                    "auc": None if auc is None else round(float(auc), 4),
                    "train_accuracy": train_metrics.get("accuracy"),
                    "train_precision": train_metrics.get("precision"),
                    "train_recall": train_metrics.get("recall"),
                    "train_f1": train_metrics.get("f1"),
                    "train_auc": train_metrics.get("auc"),
                    "diagnostics": {
                        "overfitting": overfitting_summary,
                        "data_leakage": leakage_summary,
                    },
                    
                    "cm_matrix": cm_matrix,
                    "cm_labels": class_names,
                    "n_classes": n_classes,
                    "cm": cm_binary,
                    "optimized": bool(
                        selected_training_models and
                        any(
                            item.get("model_name") == name and item.get("mode") == "optimized"
                            for item in selected_training_models
                        )
                    ),
                    "best_params": best_params,
                    "optimization_score": None if best_opt_score is None else round(float(best_opt_score), 4),
                    "errors": errors
                })

        # =========================================================
        # MODE: KFOLD
        # =========================================================
        elif mode == "kfold":
            skf = StratifiedKFold(n_splits=k_folds, shuffle=True, random_state=42)

            for name, model in models.items():
                prec_list, rec_list, f1_list, acc_list = [], [], [], []
                train_prec_list, train_rec_list, train_f1_list, train_acc_list = [], [], [], []
                auc_list, train_auc_list = [], []
                all_y_true = []
                all_y_pred = []
                all_y_proba = []

                best_params = {}
                best_opt_score = None

                for train_idx, test_idx in skf.split(X_raw, y):
                    X_train_raw = X_raw.iloc[train_idx].copy()
                    X_test_raw = X_raw.iloc[test_idx].copy()
                    y_train = y[train_idx]
                    y_test = y[test_idx]

                    preprocess, num_cols, cat_cols = _build_preprocess_pipeline(
                        df, target_column, model_name=name
                    )

                    X_train_proc = preprocess.fit_transform(X_train_raw)
                    X_test_proc = preprocess.transform(X_test_raw)

                    try:
                        proc_feature_names = list(preprocess.get_feature_names_out())
                    except Exception:
                        proc_feature_names = [f"Feature_{i}" for i in range(X_train_proc.shape[1])]

                    X_train_proc = pd.DataFrame(X_train_proc, columns=proc_feature_names).astype(float)
                    X_test_proc = pd.DataFrame(X_test_proc, columns=proc_feature_names).astype(float)

                    model_features = _get_features_for_model(name)
                    if model_features:
                        X_train_proc, X_test_proc = _filter_selected_features(
                            X_train_proc,
                            X_test_proc,
                            preprocess=preprocess,
                            selected_features=model_features
                        )

                    y_train_model = y_train.copy()

                    if use_balanced:
                        X_train_proc, y_train_model = _apply_balance_method(
                            X_train_proc,
                            y_train_model,
                            balance_method,
                            balance_strategy
                        )

                    pipe = Pipeline([
                        ("classifier", clone(model))
                    ])

                    pipe.fit(X_train_proc, y_train_model)
                    y_pred_fold = pipe.predict(X_test_proc)

                    y_train_pred_fold = pipe.predict(X_train_proc)

                    y_proba_fold = None
                    y_train_proba_fold = None

                    try:
                        if hasattr(pipe, "predict_proba"):
                            y_proba_fold = pipe.predict_proba(X_test_proc)
                            y_train_proba_fold = pipe.predict_proba(X_train_proc)
                    except Exception:
                        y_proba_fold = None
                        y_train_proba_fold = None

                    fold_eval_metrics = _compute_classification_metrics(
                        y_true=y_test,
                        y_pred=y_pred_fold,
                        y_proba=y_proba_fold,
                        n_classes=n_classes,
                    )

                    fold_train_metrics = _compute_classification_metrics(
                        y_true=y_train_model,
                        y_pred=y_train_pred_fold,
                        y_proba=y_train_proba_fold,
                        n_classes=n_classes,
                    )

                    train_acc_list.append(fold_train_metrics["accuracy"])
                    train_prec_list.append(fold_train_metrics["precision"])
                    train_rec_list.append(fold_train_metrics["recall"])
                    train_f1_list.append(fold_train_metrics["f1"])
                    if fold_train_metrics["auc"] is not None:
                        train_auc_list.append(fold_train_metrics["auc"])

                    if fold_eval_metrics["auc"] is not None:
                        auc_list.append(fold_eval_metrics["auc"])

                    all_y_true.extend(y_test.tolist())
                    all_y_pred.extend(y_pred_fold.tolist())

                    if n_classes == 2:
                        prec_list.append(precision_score(y_test, y_pred_fold, zero_division=0))
                        rec_list.append(recall_score(y_test, y_pred_fold, zero_division=0))
                        f1_list.append(f1_score(y_test, y_pred_fold, zero_division=0))
                        acc_list.append(accuracy_score(y_test, y_pred_fold))
                    else:
                        prec_list.append(precision_score(y_test, y_pred_fold, average="macro", zero_division=0))
                        rec_list.append(recall_score(y_test, y_pred_fold, average="macro", zero_division=0))
                        f1_list.append(f1_score(y_test, y_pred_fold, average="macro", zero_division=0))
                        acc_list.append(accuracy_score(y_test, y_pred_fold))

                    try:
                        y_proba_fold = pipe.predict_proba(X_test_proc)
                        all_y_proba.append(y_proba_fold)
                    except Exception:
                        pass

                # ===== NEW: train final model on ALL data for XAI =====
                final_preprocess, final_num_cols, final_cat_cols = _build_preprocess_pipeline(
                    df, target_column, model_name=name
                )

                X_full_proc = final_preprocess.fit_transform(X_raw)

                try:
                    final_proc_feature_names = list(final_preprocess.get_feature_names_out())
                except Exception:
                    final_proc_feature_names = [f"Feature_{i}" for i in range(X_full_proc.shape[1])]

                X_full_proc = pd.DataFrame(X_full_proc, columns=final_proc_feature_names).astype(float)

                # apply feature selection if enabled
                model_features = _get_features_for_model(name) 
                if model_features :
                    X_full_proc, _ = _filter_selected_features(
                        X_full_proc,
                        None,
                        preprocess=final_preprocess,
                        selected_features=model_features
                    )

                y_full = y.copy()

                # apply balancing if enabled
                if use_balanced:
                    X_full_proc, y_full = _apply_balance_method(
                        X_full_proc, y_full, balance_method, balance_strategy
                    )

                # train final model
                final_pipe = Pipeline([
                    ("classifier", clone(model))
                ])
                final_pipe.fit(X_full_proc, y_full)

                # store artifact
                temp_data["trained_artifacts"][name] = {
                    "model": final_pipe,
                    "preprocess": final_preprocess,
                    "selected_features": list(model_features) if model_features else None,
                    "feature_names": list(X_full_proc.columns),
                    "target": target_column,
                    "mode": mode,
                    "n_classes": n_classes,
                    "class_names": class_names,
                    "numeric_features": list(final_num_cols),
                    "categorical_features": list(final_cat_cols),

                
                    "raw_feature_schema": _build_raw_feature_schema(
                        X_raw,
                        num_cols=final_num_cols,
                        cat_cols=final_cat_cols,
                    ),
                    "feature_type_overrides": dict(temp_data.get("feature_type_overrides", {})),
                    "target_mapping": _get_target_mapping(target_column),

                    "X_train": X_full_proc.copy(),
                    "y_train": np.array(y_full).copy(),

                    "X_eval": X_full_proc.copy(),
                    "y_eval": np.array(y).copy(),

                    "X_train_raw": X_raw.reset_index(drop=True).copy(),
                    "X_eval_raw": X_raw.reset_index(drop=True).copy(),
                }
                # ======================================================

                y_true_eval = np.array(all_y_true)
                y_pred = np.array(all_y_pred)

                y_proba = None
                if len(all_y_proba) > 0:
                    y_proba = np.vstack(all_y_proba)

                cm_matrix = confusion_matrix(y_true_eval, y_pred).tolist()

                acc = float(np.mean(acc_list))
                prec = float(np.mean(prec_list))
                rec = float(np.mean(rec_list))
                f1 = float(np.mean(f1_list))

                auc = None
                errors = None

                if y_proba is not None:
                    try:
                        if n_classes == 2:
                            auc = roc_auc_score(y_true_eval, y_proba[:, 1])
                        else:
                            auc = roc_auc_score(y_true_eval, y_proba, multi_class="ovr", average="macro")
                        
                        # Guard against inf/nan values in AUC before serialization
                        if auc is not None and (auc != auc or auc == float('inf') or auc == float('-inf')):
                            auc = None
                        elif auc is not None:
                            auc = round(float(auc), 4)
                    except Exception:
                        auc = None

                if y_proba is not None and n_classes == 2:
                    y_score = y_proba[:, 1]
                    mae = mean_absolute_error(y_true_eval, y_score)
                    mse = mean_squared_error(y_true_eval, y_score)
                    rmse = float(np.sqrt(mse))
                    mxerr = max_error(y_true_eval, y_score)
                    errors = {
                        "mae": round(float(mae), 6),
                        "mse": round(float(mse), 6),
                        "rmse": round(float(rmse), 6),
                        "max_error": round(float(mxerr), 6),
                    }

                cm_binary = None
                if n_classes == 2:
                    tn, fp, fn, tp = confusion_matrix(
                        y_true_eval,
                        y_pred,
                        labels=[0, 1]
                    ).ravel()

                    cm_binary = {
                        "tn": int(tn),
                        "fp": int(fp),
                        "fn": int(fn),
                        "tp": int(tp),
                    }
                leakage_summary = _build_leakage_summary(
                    flags=leakage_flags,
                    test_f1=f1,
                    test_acc=acc,
                )


                def _mean_clean(values):
                    vals = [float(v) for v in values if v is not None]
                    return _safe_round_or_none(np.mean(vals)) if vals else None

                train_metrics = {
                    "accuracy": _mean_clean(train_acc_list),
                    "precision": _mean_clean(train_prec_list),
                    "recall": _mean_clean(train_rec_list),
                    "f1": _mean_clean(train_f1_list),
                    "auc": _mean_clean(train_auc_list),
                }

                eval_metrics = {
                    "accuracy": round(float(acc), 4),
                    "precision": round(float(prec), 4),
                    "recall": round(float(rec), 4),
                    "f1": round(float(f1), 4),
                    "auc": None if auc is None else round(float(auc), 4),
                }

                overfitting_summary = _build_overfitting_summary(
                    train_metrics=train_metrics,
                    eval_metrics=eval_metrics,
                    evaluation_mode=mode,
                )
                
                model_results.append({
                    "model_name": name,
                    "accuracy": round(float(acc), 4),
                    "precision": round(float(prec), 4),
                    "recall": round(float(rec), 4),
                    "f1": round(float(f1), 4),
                    
                    "train_accuracy": train_metrics.get("accuracy"),
                    "train_precision": train_metrics.get("precision"),
                    "train_recall": train_metrics.get("recall"),
                    "train_f1": train_metrics.get("f1"),
                    "train_auc": train_metrics.get("auc"),
                    "diagnostics": {
                        "overfitting": overfitting_summary,
                        "data_leakage": leakage_summary,
                    },
                    "auc": None if auc is None else round(float(auc), 4),
                    "cm_matrix": cm_matrix,
                    "cm_labels": class_names,
                    "n_classes": n_classes,
                    "cm": cm_binary,
                    "optimized": bool(
                        selected_training_models and
                        any(
                            item.get("model_name") == name and item.get("mode") == "optimized"
                            for item in selected_training_models
                        )
                    ),
                    "best_params": best_params,
                    "optimization_score": None if best_opt_score is None else round(float(best_opt_score), 4),
                    "errors": errors
                })

        # =========================================================
        # MODE: SPLIT + KFOLD
        # =========================================================
        elif mode == "split_kfold":
            X_train_outer_raw, X_test_outer_raw, y_train_outer, y_test_outer = train_test_split(
                X_raw, y, test_size=test_size, stratify=y, random_state=42
            )

            skf = StratifiedKFold(n_splits=k_folds, shuffle=True, random_state=42)

            for name, model in models.items():
                prec_list, rec_list, f1_list, acc_list = [], [], [], []

                # -------- inner CV on training only --------
                for train_idx, val_idx in skf.split(X_train_outer_raw, y_train_outer):
                    X_fold_train_raw = X_train_outer_raw.iloc[train_idx].copy()
                    X_fold_val_raw = X_train_outer_raw.iloc[val_idx].copy()
                    y_fold_train = y_train_outer[train_idx]
                    y_fold_val = y_train_outer[val_idx]
                    
                    preprocess, _, _ = _build_preprocess_pipeline(
                        df, target_column, model_name=name
                    )

                    X_fold_train_proc = preprocess.fit_transform(X_fold_train_raw)
                    X_fold_val_proc = preprocess.transform(X_fold_val_raw)

                    try:
                        proc_feature_names = list(preprocess.get_feature_names_out())
                    except Exception:
                        proc_feature_names = [f"Feature_{i}" for i in range(X_fold_train_proc.shape[1])]

                    X_fold_train_proc = pd.DataFrame(X_fold_train_proc, columns=proc_feature_names).astype(float)
                    X_fold_val_proc = pd.DataFrame(X_fold_val_proc, columns=proc_feature_names).astype(float)

                    model_features = _get_features_for_model(name) 

                    if model_features:
                        X_fold_train_proc, X_fold_val_proc = _filter_selected_features(
                            X_fold_train_proc,
                            X_fold_val_proc,
                            preprocess=preprocess,
                            selected_features=model_features
                        )

                    y_fold_train_model = y_fold_train.copy()

                    if use_balanced:
                        X_fold_train_proc, y_fold_train_model = _apply_balance_method(
                            X_fold_train_proc,
                            y_fold_train_model,
                            balance_method,
                            balance_strategy
                        )

                    pipe = Pipeline([
                        ("classifier", clone(model))
                    ])

                    pipe.fit(X_fold_train_proc, y_fold_train_model)
                    y_val_pred = pipe.predict(X_fold_val_proc)

                    if n_classes == 2:
                        prec_list.append(precision_score(y_fold_val, y_val_pred, zero_division=0))
                        rec_list.append(recall_score(y_fold_val, y_val_pred, zero_division=0))
                        f1_list.append(f1_score(y_fold_val, y_val_pred, zero_division=0))
                        acc_list.append(accuracy_score(y_fold_val, y_val_pred))
                    else:
                        prec_list.append(precision_score(y_fold_val, y_val_pred, average="macro", zero_division=0))
                        rec_list.append(recall_score(y_fold_val, y_val_pred, average="macro", zero_division=0))
                        f1_list.append(f1_score(y_fold_val, y_val_pred, average="macro", zero_division=0))
                        acc_list.append(accuracy_score(y_fold_val, y_val_pred))

                # -------- final train on full outer train --------
                preprocess, num_cols, cat_cols = _build_preprocess_pipeline(
                    df, target_column, model_name=name
                )
                X_train_final_proc = preprocess.fit_transform(X_train_outer_raw)
                X_test_final_proc = preprocess.transform(X_test_outer_raw)

                try:
                    proc_feature_names = list(preprocess.get_feature_names_out())
                except Exception:
                    proc_feature_names = [f"Feature_{i}" for i in range(X_train_final_proc.shape[1])]

                X_train_final_proc = pd.DataFrame(X_train_final_proc, columns=proc_feature_names).astype(float)
                X_test_final_proc = pd.DataFrame(X_test_final_proc, columns=proc_feature_names).astype(float)

                model_features = _get_features_for_model(name)  

                if model_features:
                    X_train_final_proc, X_test_final_proc = _filter_selected_features(
                        X_train_final_proc,
                        X_test_final_proc,
                        preprocess=preprocess,
                        selected_features=model_features
                    )

                y_train_outer_final = y_train_outer.copy()

                if use_balanced:
                    X_train_final_proc, y_train_outer_final = _apply_balance_method(
                        X_train_final_proc,
                        y_train_outer_final,
                        balance_method,
                        balance_strategy
                    )

                pipe = Pipeline([
                    ("classifier", clone(model))
                ])

                pipe.fit(X_train_final_proc, y_train_outer_final)
                
                # ===== NEW: store trained artifact =====
                temp_data["trained_artifacts"][name] = {
                    "model": pipe,
                    "preprocess": preprocess,
                    "selected_features": list(model_features) if model_features else None,
                    "feature_names": list(X_train_final_proc.columns),
                    "target": target_column,
                    "mode": mode,
                    "n_classes": n_classes,
                    "class_names": class_names,
                    "numeric_features": list(num_cols),
                    "categorical_features": list(cat_cols),


                    "raw_feature_schema": _build_raw_feature_schema(
                        X_raw,
                        num_cols=num_cols,
                        cat_cols=cat_cols,
                    ),
                    "feature_type_overrides": dict(temp_data.get("feature_type_overrides", {})),
                    "target_mapping": _get_target_mapping(target_column),

                    "X_train": X_train_final_proc.copy(),
                    "y_train": np.array(y_train_outer_final).copy(),

                    "X_eval": X_test_final_proc.copy(),
                    "y_eval": np.array(y_test_outer).copy(),

                    "X_train_raw": X_train_outer_raw.reset_index(drop=True).copy(),
                    "X_eval_raw": X_test_outer_raw.reset_index(drop=True).copy(),
                }
                # =======================================
                best_params = {}
                best_opt_score = None

                # -------- evaluate on outer test --------
                y_pred = pipe.predict(X_test_final_proc)

                y_proba = None
                try:
                    y_proba = pipe.predict_proba(X_test_final_proc)
                except Exception:
                    y_proba = None

                y_true_eval = y_test_outer
                cm_matrix = confusion_matrix(y_true_eval, y_pred).tolist()

                acc = accuracy_score(y_true_eval, y_pred)
                if n_classes == 2:
                    prec = precision_score(y_true_eval, y_pred, zero_division=0)
                    rec = recall_score(y_true_eval, y_pred, zero_division=0)
                    f1 = f1_score(y_true_eval, y_pred, zero_division=0)
                else:
                    prec = precision_score(y_true_eval, y_pred, average="macro", zero_division=0)
                    rec = recall_score(y_true_eval, y_pred, average="macro", zero_division=0)
                    f1 = f1_score(y_true_eval, y_pred, average="macro", zero_division=0)

                auc = None
                errors = None

                if y_proba is not None:
                    try:
                        if n_classes == 2:
                            auc = roc_auc_score(y_true_eval, y_proba[:, 1])
                        else:
                            auc = roc_auc_score(y_true_eval, y_proba, multi_class="ovr", average="macro")
                        
                        # Guard against inf/nan values in AUC before serialization
                        if auc is not None and (auc != auc or auc == float('inf') or auc == float('-inf')):
                            auc = None
                        elif auc is not None:
                            auc = round(float(auc), 4)
                    except Exception:
                        auc = None

                if y_proba is not None and n_classes == 2:
                    y_score = y_proba[:, 1]
                    mae = mean_absolute_error(y_true_eval, y_score)
                    mse = mean_squared_error(y_true_eval, y_score)
                    rmse = float(np.sqrt(mse))
                    mxerr = max_error(y_true_eval, y_score)
                    errors = {
                        "mae": round(float(mae), 6),
                        "mse": round(float(mse), 6),
                        "rmse": round(float(rmse), 6),
                        "max_error": round(float(mxerr), 6),
                    }

                cm_binary = None
                if n_classes == 2:
                    tn, fp, fn, tp = confusion_matrix(y_true_eval, y_pred, labels=[0, 1]).ravel()
                    cm_binary = {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}

                train_acc = None
                train_f1 = None

                try:
                    y_train_pred = pipe.predict(X_train_final_proc)
                    train_acc = accuracy_score(y_train_outer_final, y_train_pred)

                    if n_classes == 2:
                        train_f1 = f1_score(y_train_outer_final, y_train_pred, zero_division=0)
                    else:
                        train_f1 = f1_score(
                            y_train_outer_final,
                            y_train_pred,
                            average="macro",
                            zero_division=0
                        )
                except Exception:
                    train_acc = None
                    train_f1 = None

                train_proba = None
                try:
                    if hasattr(pipe, "predict_proba"):
                        train_proba = pipe.predict_proba(X_train_final_proc)
                except Exception:
                    train_proba = None

                train_metrics = _compute_classification_metrics(
                    y_true=y_train_outer_final,
                    y_pred=y_train_pred,
                    y_proba=train_proba,
                    n_classes=n_classes,
                )

                eval_metrics = {
                    "accuracy": round(float(acc), 4),
                    "precision": round(float(prec), 4),
                    "recall": round(float(rec), 4),
                    "f1": round(float(f1), 4),
                    "auc": None if auc is None else round(float(auc), 4),
                }

                overfitting_summary = _build_overfitting_summary(
                    train_metrics=train_metrics,
                    eval_metrics=eval_metrics,
                    evaluation_mode=mode,
                )

                leakage_summary = _build_leakage_summary(
                    flags=leakage_flags,
                    test_f1=f1,
                    test_acc=acc,
                )

                model_results.append({
                    "model_name": name,
                    "accuracy": round(float(acc), 4),
                    "precision": round(float(prec), 4),
                    "recall": round(float(rec), 4),
                    "f1": round(float(f1), 4),
                    "auc": None if auc is None else round(float(auc), 4),
                    "train_accuracy": train_metrics.get("accuracy"),
                    "train_precision": train_metrics.get("precision"),
                    "train_recall": train_metrics.get("recall"),
                    "train_f1": train_metrics.get("f1"),
                    "train_auc": train_metrics.get("auc"),
                    "diagnostics": {
                        "overfitting": overfitting_summary,
                        "data_leakage": leakage_summary,
                    },
                    
                    "cm_matrix": cm_matrix,
                    "cm_labels": class_names,
                    "n_classes": n_classes,
                    "cm": cm_binary,
                    "optimized": bool(
                        selected_training_models and
                        any(
                            item.get("model_name") == name and item.get("mode") == "optimized"
                            for item in selected_training_models
                        )
                    ),
                    "best_params": best_params,
                    "optimization_score": None if best_opt_score is None else round(float(best_opt_score), 4),
                    "errors": errors,
                    "inner_cv_accuracy": round(float(np.mean(acc_list)), 4) if acc_list else None,
                    "inner_cv_precision": round(float(np.mean(prec_list)), 4) if prec_list else None,
                    "inner_cv_recall": round(float(np.mean(rec_list)), 4) if rec_list else None,
                    "inner_cv_f1": round(float(np.mean(f1_list)), 4) if f1_list else None,
                })

        # -----------------------------
        # Final output
        # -----------------------------
        sorted_results = sorted(model_results, key=lambda x: x['f1'], reverse=True)
        sorted_results = [_sanitize_model_result(r) for r in sorted_results]

        temp_data["last_training_report"] = {
            "target": target_column,
            "n_classes": n_classes,
            "evaluation_mode": mode,
            "selected_models": list(models.keys()),
            "rows": _build_report_rows(sorted_results),
        }

        try:
            all_feature_names = list(preprocess.get_feature_names_out())
            all_feature_count = len(all_feature_names)
        except Exception:
            all_feature_count = None

        effective_feature_count = len(selected_features) if use_feature_selection else all_feature_count
        effective_feature_mode = "selected" if use_feature_selection else "all"

        temp_data["last_prediction_details"] = []
        temp_data["last_training_context"] = {
            "target": target_column,
            "n_classes": n_classes,
            "evaluation_mode": mode,
            "test_size": test_size if mode in ["split", "split_kfold"] else None,
            "k_folds": k_folds if mode in ["kfold", "split_kfold"] else None,
            "selected_models": list(models.keys()),
            "selected_features": selected_features,
            "selected_feature_count": len(selected_features),
            "selected_features_per_model": selected_features_per_model if use_per_model_selection else {},
            "feature_selection_mode": "per_model" if use_per_model_selection else ("global" if use_feature_selection else None),
            "use_feature_selection": bool(use_feature_selection),
            "all_feature_count": all_feature_count,
            "effective_feature_count": effective_feature_count,
            "effective_feature_mode": effective_feature_mode,
            "use_optimization": bool(use_optimization),
            "optimization_mode": "external_endpoint" if use_optimization else "default",
            "optimization_method": None,
            "optimization_metric": None,
            "optimization_cv": None,
            "optimization_level": None,
            "optimization_scope": None,
            "used_balanced_data": bool(use_balanced),
            "balancing_info": balance_method if use_balanced else None,
            "selected_training_models": selected_training_models,
            "model_results": sorted_results,
        }

        best = sorted_results[0] if sorted_results else {}
        _add_workflow_event(
            step="training",
            action="models_trained",
            summary=f"Trained {len(sorted_results)} model(s) — best: {best.get('model_name', '?')} (F1={best.get('f1')})",
            details={
                "target": target_column,
                "evaluation_mode": mode,
                "models": [r["model_name"] for r in sorted_results],
                "best_model": best.get("model_name"),
                "best_f1": best.get("f1"),
            },
        )

        return Response({
            "target": target_column,
            "n_classes": n_classes,
            "used_balanced_data": bool(use_balanced),
            "balancing_info": balance_method if use_balanced else None,
            "evaluation_mode": mode,
            "test_size": test_size if mode in ["split", "split_kfold"] else None,
            "k_folds": k_folds if mode in ["kfold", "split_kfold"] else None,
            "selected_models": list(models.keys()),
            "selected_feature_count": len(selected_features),
            "model_results": sorted_results,
            "use_optimization": bool(use_optimization),
            "optimization_mode": "external_endpoint" if use_optimization else "default",
            "optimization_method": None,
            "optimization_metric": None,
            "optimization_cv": None,
            "optimization_level": None,
            "optimization_scope": None
        }, status=200)

    except Exception as e:
        logger.error("TRAIN ERROR: %s", traceback.format_exc())
        return Response({
            "error": str(e),
            "traceback": traceback.format_exc()
        }, status=500)
@api_view(['POST'])
def export_results_report(request):
    report = temp_data.get("last_training_report")
    training_context = temp_data.get("last_training_context") or {}

    if not report or not report.get("rows"):
        return Response({"error": "No training results found. Train models first."}, status=400)

    try:
        media_path = getattr(settings, 'MEDIA_ROOT', os.path.join(os.getcwd(), 'media'))
        reports_dir = os.path.join(media_path, "reports")
        os.makedirs(reports_dir, exist_ok=True)

        file_id = str(uuid4())[:8]
        filename = f"training_results_{report['target']}_{file_id}.xlsx"
        full_path = os.path.join(reports_dir, filename)

        model_results = training_context.get("model_results") or []
        n_classes = int(training_context.get("n_classes") or report.get("n_classes") or 0)

        with pd.ExcelWriter(full_path, engine="openpyxl") as writer:
            if n_classes > 2 and model_results:
                df_report = pd.DataFrame([
                    {
                        "MODEL": res.get("model_name"),
                        "ACCURACY": res.get("accuracy"),
                        "PRECISION": res.get("precision"),
                        "RECALL": res.get("recall"),
                        "F1": res.get("f1"),
                        "AUC_ROC": res.get("auc"),
                        "OPTIMIZED": res.get("optimized"),
                    }
                    for res in model_results
                ])
                df_report.to_excel(writer, index=False, sheet_name="Main Metrics")

                df_breakdown = pd.DataFrame(_build_multiclass_confusion_breakdown_rows(model_results))
                df_breakdown.to_excel(writer, index=False, sheet_name="Per-Class TP_TN_FP_FN")

                for sheet_name in ["Main Metrics", "Per-Class TP_TN_FP_FN"]:
                    ws = writer.book[sheet_name]
                    for cell in ws[1]:
                        cell.font = cell.font.copy(bold=True)

                metric_widths = {
                    "A": 24,
                    "B": 14,
                    "C": 14,
                    "D": 14,
                    "E": 14,
                    "F": 14,
                    "G": 12,
                }
                for col_letter, width in metric_widths.items():
                    writer.book["Main Metrics"].column_dimensions[col_letter].width = width

                breakdown_widths = {
                    "A": 24,
                    "B": 18,
                    "C": 14,
                    "D": 10,
                    "E": 10,
                    "F": 10,
                    "G": 10,
                }
                for col_letter, width in breakdown_widths.items():
                    writer.book["Per-Class TP_TN_FP_FN"].column_dimensions[col_letter].width = width

            else:
                df_report = pd.DataFrame(report["rows"])
                df_report.to_excel(writer, index=False, sheet_name="Results")

                ws = writer.book["Results"]

                # Apply bold formatting to the header row
                for cell in ws[1]:
                    cell.font = cell.font.copy(bold=True)

                # Set explicit column widths for readability
                widths = {
                    "A": 24,  # ML ALGORITHMS
                    "B": 10,  # TN
                    "C": 10,  # FP
                    "D": 10,  # FN
                    "E": 10,  # TP
                    "F": 14,  # PRECISION
                    "G": 14,  # RECALL
                    "H": 14,  # F-MEASURE
                    "I": 14,  # ACCURACY
                    "J": 14,  # AUC_ROC
                    "K": 12,  # OPTIMIZED
                }
                for col_letter, width in widths.items():
                    ws.column_dimensions[col_letter].width = width

        download_url = request.build_absolute_uri(
            f"{settings.MEDIA_URL}reports/{filename}"
        ) + f"?t={int(time.time())}"

        return Response({
            "download_url": download_url,
            "filename": filename
        }, status=200)

    except Exception as e:
        return Response({"error": str(e)}, status=500)


@api_view(['POST'])
def export_errors_report(request):
    training_context = temp_data.get("last_training_context")

    if not training_context or not training_context.get("model_results"):
        return Response({"error": "No training results found. Train models first."}, status=400)

    try:
        rows = []
        for item in training_context.get("model_results", []):
            err = item.get("errors") or {}
            if not err:
                continue

            rows.append({
                "MODEL": item.get("model_name"),
                "MAE": err.get("mae"),
                "MSE": err.get("mse"),
                "RMSE": err.get("rmse"),
                "MAX_ERROR": err.get("max_error"),
            })

        if not rows:
            return Response({"error": "No error metrics available for export."}, status=400)

        media_path = getattr(settings, 'MEDIA_ROOT', os.path.join(os.getcwd(), 'media'))
        reports_dir = os.path.join(media_path, "reports")
        os.makedirs(reports_dir, exist_ok=True)

        file_id = str(uuid4())[:8]
        filename = f"errors_report_{training_context['target']}_{file_id}.xlsx"
        full_path = os.path.join(reports_dir, filename)

        df_report = pd.DataFrame(rows)

        with pd.ExcelWriter(full_path, engine="openpyxl") as writer:
            df_report.to_excel(writer, index=False, sheet_name="Errors")
            ws = writer.book["Errors"]
            for cell in ws[1]:
                cell.font = cell.font.copy(bold=True)

            widths = {
                "A": 24,
                "B": 14,
                "C": 14,
                "D": 14,
                "E": 16,
            }
            for col_letter, width in widths.items():
                ws.column_dimensions[col_letter].width = width

        download_url = request.build_absolute_uri(
            f"{settings.MEDIA_URL}reports/{filename}"
        ) + f"?t={int(time.time())}"

        return Response({
            "download_url": download_url,
            "filename": filename
        }, status=200)

    except Exception as e:
        return Response({"error": str(e)}, status=500)


@api_view(["POST"])
def export_overfitting_results(request):
    training_context = temp_data.get("last_training_context") or {}
    model_results = training_context.get("model_results") or []
    if not model_results:
        return Response(
            {"error": "No training results found. Please train models first."},
            status=400,
        )

    def _assess(train_v, eval_v):
        if train_v is None or eval_v is None:
            return "N/A", "Metric not available for this model."
        tv, ev = float(train_v), float(eval_v)
        gap = abs(tv - ev)
        if tv < 0.65 and ev < 0.65:
            return "Weak Model / Possible Underfitting", "Both training and evaluation scores are low for this metric."
        if gap >= 0.12 and tv > ev:
            return "Possible Overfitting", "The metric is noticeably higher on training data than evaluation data."
        if gap >= 0.07 and tv > ev:
            return "Slight Training Gap", "There is a mild gap between training and evaluation performance."
        return "Healthy Generalization", "Training and evaluation performance are reasonably close."

    try:
        from openpyxl.styles import Font
        media_path = getattr(settings, "MEDIA_ROOT", os.path.join(os.getcwd(), "media"))
        reports_dir = os.path.join(media_path, "reports")
        os.makedirs(reports_dir, exist_ok=True)

        file_id = str(uuid4())[:8]
        filename = f"apherai_overfitting_results_{file_id}.xlsx"
        full_path = os.path.join(reports_dir, filename)

        metric_configs = [
            ("F1", "f1", "Training F1", "Evaluation F1"),
            ("Accuracy", "accuracy", "Training Accuracy", "Evaluation Accuracy"),
            ("Precision", "precision", "Training Precision", "Evaluation Precision"),
            ("Recall", "recall", "Training Recall", "Evaluation Recall"),
            ("AUC", "auc", "Training AUC", "Evaluation AUC"),
        ]

        with pd.ExcelWriter(full_path, engine="openpyxl") as writer:
            summary_rows = []
            for sheet_name, metric_key, train_col, eval_col in metric_configs:
                rows = []
                for r in model_results:
                    model_name = r.get("model_name", "—")
                    over = (r.get("diagnostics") or {}).get("overfitting") or {}
                    train_metrics = over.get("train_metrics") or {}
                    eval_metrics = over.get("eval_metrics") or {}
                    train_v = train_metrics.get(metric_key) or over.get(f"train_{metric_key}")
                    eval_v = eval_metrics.get(metric_key) or over.get(f"test_{metric_key}")
                    if train_v is not None and eval_v is not None:
                        train_display = round(float(train_v), 4)
                        eval_display = round(float(eval_v), 4)
                        gap_display = round(float(train_v) - float(eval_v), 4)
                    else:
                        train_display = eval_display = gap_display = "N/A"
                    assessment, msg = _assess(
                        train_v if train_display != "N/A" else None,
                        eval_v if eval_display != "N/A" else None,
                    )
                    rows.append({
                        "Model": model_name,
                        train_col: train_display,
                        eval_col: eval_display,
                        "Gap": gap_display,
                        "Assessment": assessment,
                        "Message": msg,
                    })
                df = pd.DataFrame(rows)
                df.to_excel(writer, index=False, sheet_name=sheet_name)
                ws = writer.book[sheet_name]
                for cell in ws[1]:
                    cell.font = Font(bold=True)
                ws.freeze_panes = "A2"
                for col_letter, width in {"A": 26, "B": 18, "C": 18, "D": 12, "E": 32, "F": 60}.items():
                    ws.column_dimensions[col_letter].width = width

            for r in model_results:
                model_name = r.get("model_name", "—")
                over = (r.get("diagnostics") or {}).get("overfitting") or {}
                train_metrics = over.get("train_metrics") or {}
                eval_metrics = over.get("eval_metrics") or {}
                row = {"Model": model_name}
                for _, metric_key, _, _ in metric_configs:
                    tv = train_metrics.get(metric_key) or over.get(f"train_{metric_key}")
                    ev = eval_metrics.get(metric_key) or over.get(f"test_{metric_key}")
                    assessment, _ = _assess(tv, ev)
                    row[f"{metric_key.upper()} Assessment"] = assessment
                summary_rows.append(row)
            df_summary = pd.DataFrame(summary_rows)
            df_summary.to_excel(writer, index=False, sheet_name="Summary")
            ws_sum = writer.book["Summary"]
            for cell in ws_sum[1]:
                cell.font = Font(bold=True)
            ws_sum.freeze_panes = "A2"
            for col in ws_sum.columns:
                ws_sum.column_dimensions[col[0].column_letter].width = 30

        download_url = request.build_absolute_uri(
            f"{settings.MEDIA_URL}reports/{filename}"
        ) + f"?t={int(time.time())}"

        return Response({
            "download_url": download_url,
            "filename": "apherai_overfitting_results.xlsx",
        }, status=200)

    except Exception as e:
        return Response({"error": str(e)}, status=500)


# ------------------------------------------------------------
# Step 9 — Prediction
# ------------------------------------------------------------
@api_view(["GET"])
def prediction_schema(request):
    """
    Return prediction-ready schema for trained models.
    Used by frontend to build manual input form and model selector.
    """
    try:
        training_context = temp_data.get("last_training_context")
        if not training_context:
            return Response(
                {"error": "No training context found. Train models first."},
                status=400,
            )

        artifacts = temp_data.get("trained_artifacts") or {}
        if not artifacts:
            return Response(
                {"error": "No trained artifacts found. Train models first."},
                status=400,
            )

        available_models = []
        for model_name, artifact in artifacts.items():
            available_models.append({
                "model_name": model_name,
                "target": artifact.get("target"),
                "class_names": artifact.get("class_names") or [],
                "n_classes": artifact.get("n_classes"),
                "raw_feature_schema": artifact.get("raw_feature_schema") or {},
                "numeric_features": artifact.get("numeric_features") or [],
                "categorical_features": artifact.get("categorical_features") or [],
                "target_mapping": artifact.get("target_mapping"),
            })

        return Response({
            "available_models": available_models,
            "recommended_model": (
                training_context.get("recommended_model")
                or (available_models[0]["model_name"] if available_models else None)
            ),
        }, status=200)

    except Exception as e:
        import traceback
        return Response({
            "error": str(e),
            "traceback": traceback.format_exc(),
        }, status=500)

@api_view(["POST"])
def predict_new_data(request):
    """
    Predict new data using a trained model from current session.

    Supports:
    - Manual single row (input_type="manual"):
        { "model_name": "...", "input_type": "manual", "data": {...} }

    - Multiple rows as JSON (input_type="rows"):
        { "model_name": "...", "input_type": "rows", "data": [{...}, ...] }

    - Uploaded file (CSV/XLS/XLSX/XLSM):
        multipart form-data with model_name + file=<file>.
        input_type is auto-detected as "file" when a file is uploaded.
    """
    try:
        model_name = request.data.get("model_name")
        input_type = request.data.get("input_type", "manual")

        if not model_name:
            return Response({"error": "model_name is required."}, status=400)

        artifact = _get_trained_artifact(model_name)

        # 1) File upload takes precedence over any input_type field
        uploaded_file = request.FILES.get("file")

        if uploaded_file:
            try:
                input_df = _read_supported_prediction_file(uploaded_file)
            except ValueError as e:
                return Response({"error": str(e)}, status=400)

            if input_df is None or input_df.empty:
                return Response(
                    {"error": "The uploaded file is empty or contains no readable data."},
                    status=400,
                )
            input_type = "file"

        elif input_type == "manual":
            row = request.data.get("data") or {}
            if not isinstance(row, dict):
                return Response(
                    {"error": "Manual input must be an object/dictionary."},
                    status=400,
                )
            input_df = pd.DataFrame([row])

        elif input_type == "rows":
            rows = request.data.get("data") or []
            if not isinstance(rows, list) or len(rows) == 0:
                return Response(
                    {"error": "Rows input must be a non-empty list."},
                    status=400,
                )
            input_df = pd.DataFrame(rows)

        else:
            return Response(
                {"error": "Unsupported input_type. Use 'manual', 'rows', or upload a file."},
                status=400,
            )

        # 2) Prepare + predict
        prepared_df, warnings = _prepare_prediction_dataframe(input_df, artifact)
        predictions = _predict_with_artifact(artifact, prepared_df)

        # 3) Store session for the PDF report
        import datetime as _dt_pred
        _PREV_LIMIT = 20
        _input_records = input_df.to_dict("records")
        _dist_raw = {}
        for _p in predictions:
            _lbl = _p.get("predicted_label") or _p.get("predicted_encoded") or "—"
            _dist_raw[_lbl] = _dist_raw.get(_lbl, 0) + 1
        _total_p = max(len(predictions), 1)
        _add_prediction_session({
            "timestamp": _dt_pred.datetime.now().isoformat(timespec="seconds"),
            "model_name": model_name,
            "input_type": input_type,
            "n_rows": len(predictions),
            "class_names": artifact.get("class_names") or [],
            "target_mapping": artifact.get("target_mapping"),
            "input_preview": _input_records[:_PREV_LIMIT],
            "predictions": predictions[:_PREV_LIMIT],
            "prediction_distribution": [
                {"label": lbl, "count": cnt, "pct": round(cnt / _total_p, 4)}
                for lbl, cnt in sorted(_dist_raw.items(), key=lambda x: -x[1])
            ],
            "warnings": warnings,
        })

        _add_workflow_event(
            step="prediction",
            action="predictions_made",
            summary=f"Made {len(predictions)} prediction(s) using '{model_name}'",
            details={
                "model_name": model_name,
                "input_type": input_type,
                "n_rows": len(predictions),
            },
        )

        return Response({
            "model_name": model_name,
            "target": artifact.get("target"),
            "class_names": artifact.get("class_names") or [],
            "target_mapping": artifact.get("target_mapping"),
            "n_rows": len(predictions),
            "warnings": warnings,
            "predictions": predictions,
        }, status=200)

    except ValueError as e:
        return Response({"error": str(e)}, status=400)

    except Exception as e:
        import traceback
        return Response({
            "error": str(e),
            "traceback": traceback.format_exc(),
        }, status=500)



# ------------------------------------------------------------
# Step 10 — Explainability (XAI)
# ------------------------------------------------------------
@api_view(['GET'])
def xai_setup(request):
    training_context = temp_data.get("last_training_context")

    if not training_context:
        return Response(
            {"error": "No training context found. Train models first."},
            status=400
        )

    payload = _build_xai_setup_payload(training_context)
    return Response(payload, status=200)
@api_view(['POST'])
def run_xai_analysis(request):
    training_context = temp_data.get("last_training_context")
    df = _safe_df_from_temp()

    if df is None:
        return Response({"error": "No data found. Upload/train first."}, status=400)

    if not training_context:
        return Response({"error": "No training context found. Train models first."}, status=400)

    model_name = request.data.get("model_name")
    methods = request.data.get("methods") or []

    if not model_name:
        return Response({"error": "model_name is required."}, status=400)

    if not isinstance(methods, list) or len(methods) == 0:
        return Response({"error": "methods must be a non-empty list."}, status=400)

    allowed_methods = {"shap", "permutation"}
    invalid_methods = [m for m in methods if m not in allowed_methods]
    if invalid_methods:
        return Response({"error": f"Invalid XAI methods: {invalid_methods}"}, status=400)

    available_models = [m.get("model_name") for m in (training_context.get("model_results") or [])]
    if model_name not in available_models:
        return Response({"error": "Selected model is not available in the last trained models."}, status=400)

    try:
        model = _get_model_by_name(model_name)
        if model is None:
            return Response({"error": "Unsupported model for XAI."}, status=400)

        prepared = _prepare_xai_training_data(df, training_context, model_name)

        X_train = prepared["X_train"]
        X_test = prepared["X_test"]
        y_train = prepared["y_train"]
        y_test = prepared["y_test"]
        feature_names = prepared["feature_names"]

        model.fit(X_train, y_train)

        payload = {
            "model_name": model_name,
            "recommended_xai_model": _get_recommended_xai_model(training_context.get("model_results") or []),
            "methods_requested": methods,
            "results": {}
        }

        if "permutation" in methods:
            payload["results"]["permutation"] = _run_permutation_importance(
                model, X_test, y_test, feature_names
            )

        if "shap" in methods:
            shap_supported_models = _get_shap_supported_models()

            if model_name not in shap_supported_models:
                return Response({
                    "error": (
                        f"SHAP is not currently supported reliably for '{model_name}' "
                        f"in this configuration. Please choose one of: "
                        f"{', '.join(sorted(shap_supported_models))}."
                    )
                }, status=400)

            payload["results"]["shap"] = _run_shap_analysis(
                model, X_train, X_test, feature_names
            )
        temp_data["last_xai_results"][model_name] = payload
        return Response(payload, status=200)

    except Exception as e:
        return Response({"error": str(e)}, status=500)
    
    
@api_view(['POST'])
def run_pia_analysis(request):
    """
    Permutation Importance Analysis (PIA).
    Uses the already-trained model — does NOT retrain.

    Optional payload:
      - model_name (required)
      - top_n (optional, default 25)
      - n_repeats (optional, default 30)
    """
    training_context = temp_data.get("last_training_context")

    if not training_context:
        return Response(
            {"error": "No training context found. Train models first."},
            status=400
        )

    model_name = request.data.get("model_name")
    if not model_name:
        return Response({"error": "model_name is required."}, status=400)

    available_models = [
        m.get("model_name")
        for m in (training_context.get("model_results") or [])
    ]
    if model_name not in available_models:
        return Response(
            {"error": "Selected model is not available in the last trained models."},
            status=400
        )

    try:
        top_n = int(request.data.get("top_n", 25))
        if top_n < 1:
            top_n = 25
    except (TypeError, ValueError):
        top_n = 25

    try:
        n_repeats = int(request.data.get("n_repeats", 30))
        if n_repeats < 1:
            n_repeats = 30
        n_repeats = min(n_repeats, 200)
    except (TypeError, ValueError):
        n_repeats = 30

    try:
        artifact = _get_trained_artifact(
            model_name,
            target_column=training_context.get("target")
        )
    except ValueError as e:
        return Response({"error": str(e)}, status=400)

    try:
        pia_result = _run_permutation_importance(
            model=artifact["model"],
            X_test=artifact["X_eval"],
            y_test=artifact["y_eval"],
            feature_names=artifact["feature_names"],
            model_name=model_name,
            n_repeats=n_repeats,
            n_classes=artifact.get("n_classes"),
            top_n=top_n,
        )

        payload = {
            "model_name": model_name,
            "method": "pia",
            "result": pia_result,
        }

        _upsert_xai_result("pia", payload, ["model_name"])

        _add_workflow_event(
            step="xai",
            action="pia_analysis_run",
            summary=f"Ran Permutation Importance Analysis for '{model_name}'",
            details={"model_name": model_name, "top_n": top_n, "n_repeats": n_repeats},
        )

        return Response(payload, status=200)

    except Exception as e:
        return Response({"error": str(e)}, status=500)

@api_view(['POST'])
def run_shap_analysis(request):
    """
    SHAP Global Analysis.
    Uses already-trained model — does NOT retrain.
    """
    training_context = temp_data.get("last_training_context")

    if not training_context:
        return Response(
            {"error": "No training context found. Train models first."},
            status=400,
        )

    model_name = request.data.get("model_name")

    if not model_name:
        return Response(
            {"error": "model_name is required."},
            status=400,
        )

    available_models = [
        m.get("model_name")
        for m in (training_context.get("model_results") or [])
    ]

    if model_name not in available_models:
        return Response(
            {"error": "Selected model is not available in the last trained models."},
            status=400,
        )

    shap_supported_models = _get_shap_supported_models()

    if model_name not in shap_supported_models:
        return Response({
            "error": (
                f"SHAP is not currently supported reliably for '{model_name}'. "
                f"Please choose one of: {', '.join(sorted(shap_supported_models))}."
            )
        }, status=400)

    try:
        top_n = int(request.data.get("top_n", 25))
        if top_n < 1:
            top_n = 25
    except (TypeError, ValueError):
        top_n = 25

    try:
        max_samples = int(request.data.get("max_samples", 150))
        if max_samples < 1:
            max_samples = 150
    except (TypeError, ValueError):
        max_samples = 150

    # Optional class selection
    class_index = None
    raw_ci = request.data.get("class_index", None)
    if raw_ci is not None:
        try:
            class_index = int(raw_ci)
        except (TypeError, ValueError):
            class_index = None

    try:
        artifact = _get_trained_artifact(
            model_name,
            target_column=training_context.get("target"),
        )
    except ValueError as e:
        return Response({"error": str(e)}, status=400)

    # Validate class_index against artifact class_names
    artifact_class_names = artifact.get("class_names") or []
    if class_index is not None and (class_index < 0 or class_index >= len(artifact_class_names)):
        class_index = None  # silently fall back to default

    # Compute available rows and effective sample size (backend is authoritative)
    x_eval_raw = artifact.get("X_eval_raw")
    available_rows = len(x_eval_raw) if x_eval_raw is not None else max_samples
    requested_max_samples = max_samples
    effective_max_samples = min(max_samples, available_rows)

    try:
        shap_result = _run_shap_analysis(
            model=artifact["model"],
            preprocess=artifact["preprocess"],
            X_eval_raw=artifact["X_eval_raw"],
            feature_names=artifact.get("feature_names"),
            model_name=model_name,
            numeric_features=artifact.get("numeric_features"),
            categorical_features=artifact.get("categorical_features"),
            max_samples=effective_max_samples,
            top_n=top_n,
            class_index=class_index,
        )

        # Attach sample size metadata to the result
        shap_result["sample_size_info"] = {
            "requested_sample_size": requested_max_samples,
            "effective_sample_size": effective_max_samples,
            "max_allowed_sample_size": available_rows,
            "sample_size_clamped": effective_max_samples < requested_max_samples,
        }

        payload = {
            "model_name": model_name,
            "method": "shap",
            "result": shap_result,
        }

        _upsert_xai_result("shap", payload, ["model_name"])

        _add_workflow_event(
            step="xai",
            action="shap_analysis_run",
            summary=f"Ran SHAP analysis for '{model_name}'",
            details={
                "model_name": model_name,
                "top_n": top_n,
                "max_samples": effective_max_samples,
                "class_index": class_index,
            },
        )

        return Response(payload, status=200)

    except Exception as e:
        return Response({"error": str(e)}, status=500)

@api_view(['POST'])
def run_lime_analysis(request):
    """
    LIME analysis endpoint.

    Modes:
      - "global": Aggregate LIME across many samples to produce a global
                  feature importance ranking + Excel summary.
                  Computed on (training + eval) combined.

      - "local":  Explain a single sample chosen by the user.

    Payload (global):
      {
        "model_name": "...",
        "mode": "global",
        "n_samples": 300,        // optional, default 300
        "top_n": 20              // optional, default 20
      }

    Payload (local):
      {
        "model_name": "...",
        "mode": "local",
        "sample_index": 5,
        "top_n": 20,                    // optional, default 20
        "target_label_index": 1         // optional, default = predicted class
      }
    """
    training_context = temp_data.get("last_training_context")

    if not training_context:
        return Response(
            {"error": "No training context found. Train models first."},
            status=400,
        )

    model_name = request.data.get("model_name")
    mode = (request.data.get("mode") or "global").lower()

    if not model_name:
        return Response({"error": "model_name is required."}, status=400)

    if mode not in ["global", "local"]:
        return Response({"error": "mode must be 'global' or 'local'."}, status=400)

    available_models = [
        m.get("model_name")
        for m in (training_context.get("model_results") or [])
    ]
    if model_name not in available_models:
        return Response(
            {"error": "Selected model is not available in the last trained models."},
            status=400,
        )

    try:
        artifact = _get_trained_artifact(
            model_name,
            target_column=training_context.get("target"),
        )
    except ValueError as e:
        return Response({"error": str(e)}, status=400)

    try:
        top_n = int(request.data.get("top_n", 20))
        if top_n < 1:
            top_n = 20
    except (TypeError, ValueError):
        top_n = 20

    try:
        # =========================================================
        # GLOBAL MODE
        # =========================================================
        if mode == "global":
            try:
                n_samples = int(request.data.get("n_samples", 300))
                if n_samples < 10:
                    n_samples = 300
            except (TypeError, ValueError):
                n_samples = 300

            # Optional class selection
            lime_class_index = None
            raw_lci = request.data.get("class_index", None)
            if raw_lci is not None:
                try:
                    lime_class_index = int(raw_lci)
                except (TypeError, ValueError):
                    lime_class_index = None
                if lime_class_index is not None:
                    cn = artifact.get("class_names") or []
                    if lime_class_index < 0 or lime_class_index >= len(cn):
                        lime_class_index = None  # fall back to default

            # Combine training + eval (full dataset).
            X_full = pd.concat(
                [artifact["X_train"], artifact["X_eval"]],
                axis=0,
                ignore_index=True,
            )

            if (
                artifact.get("X_train_raw") is not None
                and artifact.get("X_eval_raw") is not None
            ):
                X_full_raw = pd.concat(
                    [artifact["X_train_raw"], artifact["X_eval_raw"]],
                    axis=0,
                    ignore_index=True,
                )
            else:
                X_full_raw = artifact.get("X_eval_raw")

            global_result = _run_lime_global(
                model=artifact["model"],
                X_train=artifact["X_train"],
                X_eval=X_full,
                X_eval_raw=X_full_raw,
                feature_names=artifact["feature_names"],
                class_names=artifact["class_names"],
                numeric_features=artifact.get("numeric_features"),
                categorical_features=artifact.get("categorical_features"),
                model_name=model_name,
                n_samples=n_samples,
                top_n=top_n,
                target_class_index=lime_class_index,
            )

            payload = {
                "model_name": model_name,
                "method": "lime",
                "mode": "global",
                "result": global_result,
            }

            _upsert_xai_result("lime_global", payload, ["model_name"])

            _add_workflow_event(
                step="xai",
                action="lime_global_analysis_run",
                summary=f"Ran LIME global analysis for '{model_name}' ({n_samples} samples)",
                details={
                    "model_name": model_name,
                    "mode": "global",
                    "n_samples": n_samples,
                    "top_n": top_n,
                    "class_index": lime_class_index,
                },
            )

            return Response(payload, status=200)

        # =========================================================
        # LOCAL MODE
        # =========================================================
        else:
            sample_index = request.data.get("sample_index")
            if sample_index is None:
                return Response(
                    {"error": "sample_index is required for local mode."},
                    status=400,
                )

            try:
                sample_index = int(sample_index)
            except (TypeError, ValueError):
                return Response(
                    {"error": "sample_index must be an integer."},
                    status=400,
                )

            target_label_index = request.data.get("target_label_index", None)

            local_result = _run_lime_local(
                model=artifact["model"],
                X_train=artifact["X_train"],
                X_eval=artifact["X_eval"],
                X_eval_raw=artifact.get("X_eval_raw"),
                feature_names=artifact["feature_names"],
                class_names=artifact["class_names"],
                sample_index=sample_index,
                model_name=model_name,
                top_n=top_n,
                target_label_index=target_label_index,
            )

            payload = {
                "model_name": model_name,
                "method": "lime",
                "mode": "local",
                "sample_index": sample_index,
                "result": local_result,
            }

            _upsert_xai_result("lime_local", payload, ["model_name", "sample_index"])

            _add_workflow_event(
                step="xai",
                action="lime_local_analysis_run",
                summary=f"Ran LIME local explanation for '{model_name}' (sample #{sample_index})",
                details={"model_name": model_name, "mode": "local", "sample_index": sample_index, "top_n": top_n},
            )

            return Response(payload, status=200)

    except ValueError as ve:
        return Response({"error": str(ve)}, status=400)
    except Exception as e:
        return Response({"error": str(e)}, status=500)

@api_view(['POST'])
def lime_samples_preview(request):
    """
    Return the evaluation samples (raw values + predicted/actual class) so the
    user can pick one for local LIME explanation.

    Payload:
      {
        "model_name": "...",
        "limit": 1000          // optional
      }

    Response:
      {
        "model_name": "...",
        "target": "...",
        "class_names": ["Failure", "Success"],
        "total_samples": 250,
        "displayed_samples": 250,
        "columns": [
          { "name": "age", "display_name": "Age" },
          ...
        ],
        "rows": [
          {
            "sample_index": 0,
            "values": { "age": 56, "sex": "M", ... },
            "actual_class": "Success",
            "predicted_class": "Success",
            "predicted_proba": 0.83,
            "is_correct": true
          },
          ...
        ]
      }
    """
    training_context = temp_data.get("last_training_context")

    if not training_context:
        return Response(
            {"error": "No training context found. Train models first."},
            status=400,
        )

    model_name = request.data.get("model_name")
    if not model_name:
        return Response({"error": "model_name is required."}, status=400)

    try:
        limit = int(request.data.get("limit", 1000))
        if limit < 1:
            limit = 1000
    except (TypeError, ValueError):
        limit = 1000

    try:
        artifact = _get_trained_artifact(
            model_name,
            target_column=training_context.get("target"),
        )
    except ValueError as e:
        return Response({"error": str(e)}, status=400)

    try:
        X_eval = artifact["X_eval"]
        X_eval_raw = artifact.get("X_eval_raw")
        y_eval = artifact.get("y_eval")
        class_names = artifact["class_names"]
        model = artifact["model"]

        if X_eval_raw is None:
            return Response(
                {"error": "Raw evaluation data not available for this model."},
                status=400,
            )

        n_total = len(X_eval_raw)
        n_show = min(limit, n_total)

        # predict on the processed eval set
        try:
            y_pred_all = model.predict(X_eval)
            y_proba_all = None
            if hasattr(model, "predict_proba"):
                y_proba_all = model.predict_proba(X_eval)
        except Exception:
            y_pred_all = None
            y_proba_all = None

        # columns metadata
        columns_meta = []
        for col in X_eval_raw.columns:
            columns_meta.append({
                "name": str(col),
                "display_name": _display_name(str(col)),
            })

        # rows
        rows = []
        for i in range(n_show):
            raw_row = X_eval_raw.iloc[i]

            values = {}
            for col in X_eval_raw.columns:
                v = raw_row[col]
                if pd.isna(v):
                    values[str(col)] = None
                else:
                    values[str(col)] = (
                        v.item() if hasattr(v, "item") else v
                    )

            actual_class = None
            actual_class_index = None
            if y_eval is not None and i < len(y_eval):
                actual_class_index = int(y_eval[i])
                actual_class = (
                    str(class_names[actual_class_index])
                    if actual_class_index < len(class_names)
                    else str(actual_class_index)
                )

            predicted_class = None
            predicted_class_index = None
            predicted_proba = None
            if y_pred_all is not None and i < len(y_pred_all):
                predicted_class_index = int(y_pred_all[i])
                predicted_class = (
                    str(class_names[predicted_class_index])
                    if predicted_class_index < len(class_names)
                    else str(predicted_class_index)
                )
                if y_proba_all is not None:
                    predicted_proba = float(np.max(y_proba_all[i]))

            is_correct = None
            if actual_class_index is not None and predicted_class_index is not None:
                is_correct = bool(actual_class_index == predicted_class_index)

            rows.append({
                "sample_index": i,
                "values": values,
                "actual_class": actual_class,
                "predicted_class": predicted_class,
                "predicted_proba": predicted_proba,
                "is_correct": is_correct,
            })

        return Response({
            "model_name": model_name,
            "target": training_context.get("target"),
            "class_names": class_names,
            "total_samples": n_total,
            "displayed_samples": n_show,
            "columns": columns_meta,
            "rows": rows,
        }, status=200)

    except Exception as e:
        return Response({"error": str(e)}, status=500)

# =========================================================
# DiCE — ENDPOINTS
# =========================================================



@api_view(['GET'])
def dice_setup(request):
    """Basic info: available models, recommended model, class names."""
    try:
        training_context = temp_data.get("last_training_context")
        if not training_context:
            return Response(
                {"error": "No training context found. Train models first."},
                status=400,
            )

        available_models = [
            m.get("model_name")
            for m in (training_context.get("model_results") or [])
        ]
        recommended_model = _get_recommended_xai_model(
            training_context.get("model_results") or []
        )

        # try to fetch class names from any available trained artifact
        class_names = []
        artifacts = temp_data.get("trained_artifacts") or {}

        for model_name in available_models:
            artifact = artifacts.get(model_name)
            if not artifact:
                continue
            cn = artifact.get("class_names") or []
            if cn:
                class_names = [str(x) for x in cn]
                break

        # also try the training context as a fallback
        if not class_names:
            ctx_classes = training_context.get("class_names") or []
            if ctx_classes:
                class_names = [str(x) for x in ctx_classes]

        n_classes = len(class_names)
        failure_class_index = 0 if n_classes >= 2 else None
        success_class_index = (n_classes - 1) if n_classes >= 2 else None

        return Response({
            "available_models": available_models,
            "recommended_model": recommended_model,
            "class_names": class_names,
            "n_classes": n_classes,
            "failure_class_index": failure_class_index,
            "success_class_index": success_class_index,
            "failure_class_name": (
                class_names[failure_class_index]
                if failure_class_index is not None else None
            ),
            "success_class_name": (
                class_names[success_class_index]
                if success_class_index is not None else None
            ),
            "default_target_class_index": success_class_index,
        }, status=200)

    except Exception as e:
        import traceback
        return Response({
            "error": str(e),
            "traceback": traceback.format_exc(),
        }, status=500)


@api_view(['POST'])
def dice_feature_suggestions(request):
    """
    Return feature ranking for a SPECIFIC model + raw column metadata.
    """
    try:
        training_context = temp_data.get("last_training_context")
        if not training_context:
            return Response({"error": "No training context found."}, status=400)

        model_name = request.data.get("model_name")
        if not model_name:
            return Response({"error": "model_name is required."}, status=400)

        try:
            artifact = _get_trained_artifact(
                model_name,
                target_column=training_context.get("target"),
            )
        except ValueError as e:
            return Response({"error": str(e)}, status=400)

        X_eval_raw = artifact.get("X_eval_raw")
        if X_eval_raw is None:
            return Response(
                {"error": "Raw evaluation data not available for this model."},
                status=400,
            )

        raw_columns = list(X_eval_raw.columns)

        # ranked feature names (from SHAP/PIA/fallback, with cross-model fallback)
        feature_names = artifact.get("feature_names") or raw_columns

        ranked, ranking_source, ranking_source_model = _get_feature_ranking_for_model(
            model_name=model_name,
            fallback_features=feature_names,
        )
        ranked = ranked or []

        ranked_raw = _map_processed_features_to_raw(ranked, raw_columns)
        ranked_raw = ranked_raw or []

        # build full feature info
        features_info = []
        for feat in raw_columns:
            try:
                col = X_eval_raw[feat]
                feat_type = _get_dice_feature_type(feat, artifact, col)
            except Exception:
                feat_type = "categorical"

            rank = (ranked_raw.index(feat) + 1) if feat in ranked_raw else None

            features_info.append({
                "name": feat,
                "display_name": _display_name(feat),
                "type": feat_type,
                "importance_rank": rank,
            })

        # sort by importance, unranked at the end
        features_info.sort(
            key=lambda x: (x["importance_rank"] is None, x["importance_rank"] or 999)
        )

        return Response({
            "model_name": model_name,
            "ranking_source": ranking_source,
            "ranking_source_model": ranking_source_model,
            "features": features_info,
        }, status=200)

    except Exception as e:
        import traceback
        return Response({
            "error": str(e),
            "traceback": traceback.format_exc(),
        }, status=500)

@api_view(['POST'])
def dice_failing_samples(request):
    """
    Return only samples the model PREDICTED as Failure (class 0).
    Each row shows predicted, actual, correctness, and confidence.

    Payload: { "model_name": "...", "limit": 1000 }
    """
    training_context = temp_data.get("last_training_context")
    if not training_context:
        return Response({"error": "No training context found."}, status=400)

    model_name = request.data.get("model_name")
    if not model_name:
        return Response({"error": "model_name is required."}, status=400)

    try:
        limit = int(request.data.get("limit", 1000))
        if limit < 1:
            limit = 1000
    except (TypeError, ValueError):
        limit = 1000

    try:
        artifact = _get_trained_artifact(
            model_name,
            target_column=training_context.get("target"),
        )
    except ValueError as e:
        return Response({"error": str(e)}, status=400)

    try:
        X_eval = artifact["X_eval"]
        X_eval_raw = artifact.get("X_eval_raw")
        y_eval = artifact.get("y_eval")
        class_names = artifact["class_names"]
        model = artifact["model"]

        if X_eval_raw is None:
            return Response({"error": "Raw evaluation data not available."}, status=400)

        y_pred_all = model.predict(X_eval)
        y_proba_all = (
            model.predict_proba(X_eval)
            if hasattr(model, "predict_proba") else None
        )

        # determine the "non-target" class (failure side)
        try:
            target_class_index = int(request.data.get("target_class_index", 1))
        except (TypeError, ValueError):
            target_class_index = 1

        if target_class_index < 0 or target_class_index >= len(class_names):
            return Response(
                {"error": f"target_class_index must be between 0 and {len(class_names)-1}."},
                status=400,
            )

        # "failing" = predicted as anything OTHER than target
        failing_indices = [
            i for i in range(len(y_pred_all))
            if int(y_pred_all[i]) != target_class_index
        ]

        n_total = len(failing_indices)
        n_show = min(limit, n_total)

        columns_meta = [
            {"name": str(c), "display_name": _display_name(str(c))}
            for c in X_eval_raw.columns
        ]

        rows = []
        for i in failing_indices[:n_show]:
            raw_row = X_eval_raw.iloc[i]

            values = {}
            for col in X_eval_raw.columns:
                v = raw_row[col]
                values[str(col)] = (
                    None if pd.isna(v)
                    else (v.item() if hasattr(v, "item") else v)
                )

            actual_idx = int(y_eval[i]) if y_eval is not None and i < len(y_eval) else None
            actual_class = (
                str(class_names[actual_idx])
                if actual_idx is not None and actual_idx < len(class_names)
                else None
            )

            predicted_idx = int(y_pred_all[i])
            predicted_class_name = (
                class_names[predicted_idx]
                if predicted_idx < len(class_names) else str(predicted_idx)
            )

            # confidence in the predicted (non-target) class
            predicted_proba = (
                float(y_proba_all[i][predicted_idx])
                if y_proba_all is not None else None
            )

            rows.append({
                "sample_index": int(i),
                "values": values,
                "actual_class": actual_class,
                "predicted_class": predicted_class_name,
                "predicted_proba": predicted_proba,
                "is_correct": (actual_idx == predicted_idx) if actual_idx is not None else None,
            })

        return Response({
            "model_name": model_name,
            "target": training_context.get("target"),
            "class_names": class_names,
            "total_eval_samples": len(X_eval_raw),
            "total_failing_samples": n_total,
            "displayed_samples": len(rows),
            "columns": columns_meta,
            "rows": rows,
        }, status=200)

    except Exception as e:
        return Response({"error": str(e)}, status=500)


@api_view(['POST'])
def dice_feature_bounds(request):
    """
    Return auto bounds (realistic + hard) for a list of actionable features.
    Frontend uses this to pre-fill the bounds editor.

    Payload:
      {
        "model_name": "...",
        "actionable_features": ["age", "weight", ...]
      }
    """
    training_context = temp_data.get("last_training_context")
    if not training_context:
        return Response({"error": "No training context found."}, status=400)

    model_name = request.data.get("model_name")
    actionable_features = request.data.get("actionable_features") or []

    if not model_name:
        return Response({"error": "model_name is required."}, status=400)
    if not isinstance(actionable_features, list) or not actionable_features:
        return Response({"error": "actionable_features must be a non-empty list."}, status=400)

    try:
        artifact = _get_trained_artifact(
            model_name,
            target_column=training_context.get("target"),
        )
    except ValueError as e:
        return Response({"error": str(e)}, status=400)

    try:
        X_eval = artifact["X_eval"]
        X_eval_raw = artifact["X_eval_raw"]
        y_eval = artifact.get("y_eval")
        model = artifact["model"]
        class_names = artifact["class_names"]

        if len(class_names) < 2:
            return Response({"error": "DiCE needs at least 2 classes."}, status=400)

        try:
            target_class_index = int(request.data.get("target_class_index", 1))
        except (TypeError, ValueError):
            target_class_index = 1

        if target_class_index < 0 or target_class_index >= len(class_names):
            return Response(
                {"error": f"target_class_index must be between 0 and {len(class_names)-1}."},
                status=400,
            )

        success_mask = _build_success_mask_for_dice(
            model, X_eval, y_eval, target_class_index
        )

        bounds_info = []
        for feat in actionable_features:
            if feat not in X_eval_raw.columns:
                bounds_info.append({
                    "feature": feat,
                    "display_name": _display_name(feat),
                    "error": "Feature not found in dataset.",
                })
                continue

            col = X_eval_raw[feat]
            feat_type = _get_dice_feature_type(feat, artifact, col)

            if feat_type == "numeric":
                # =========== TRUE NUMERIC ===========
                hard_lo, hard_hi = _compute_hard_bounds_from_outliers(col)
                real_lo, real_hi = _compute_realistic_bounds_from_success(col, success_mask)

                if real_lo is not None and hard_lo is not None:
                    real_lo = max(real_lo, hard_lo)
                if real_hi is not None and hard_hi is not None:
                    real_hi = min(real_hi, hard_hi)

                step, is_int_like = _detect_step_size(col)

                bounds_info.append({
                    "feature": feat,
                    "display_name": _display_name(feat),
                    "type": "numeric",
                    "is_int_like": is_int_like,
                    "step": step,
                    "auto_realistic_lower": real_lo,
                    "auto_realistic_upper": real_hi,
                    "hard_lower": hard_lo,
                    "hard_upper": hard_hi,
                    "data_min": float(col.min()) if col.notna().any() else None,
                    "data_max": float(col.max()) if col.notna().any() else None,
                })

            else:
                # =========== CATEGORICAL (text or numeric-coded) ===========
                if _is_numeric_like(col):
                    # numeric-coded categorical (e.g., Stage 1-4)
                    success_codes = _get_categorical_codes(col[success_mask])
                    all_codes = _get_categorical_codes(col)

                    if not success_codes:
                        success_codes = all_codes

                    bounds_info.append({
                        "feature": feat,
                        "display_name": _display_name(feat),
                        "type": "categorical",
                        "subtype": "numeric_coded",
                        "auto_allowed_categories": success_codes,
                        "all_categories": all_codes,
                    })
                else:
                    # text categorical
                    success_cats = (
                        col[success_mask].dropna().astype(str).unique().tolist()
                    )
                    all_cats = col.dropna().astype(str).unique().tolist()

                    if not success_cats:
                        success_cats = all_cats

                    bounds_info.append({
                        "feature": feat,
                        "display_name": _display_name(feat),
                        "type": "categorical",
                        "subtype": "text",
                        "auto_allowed_categories": success_cats,
                        "all_categories": all_cats,
                    })

        return Response({
            "model_name": model_name,
            "actionable_features": actionable_features,
            "bounds": bounds_info,
        }, status=200)

    except Exception as e:
        return Response({"error": str(e)}, status=500)


def _get_progressive_subset_sizes(n_features):
    """
    Return a list of feature-subset sizes to try in order.

    Strategy: start small (most-important features first), expand gradually.
    Stops at n_features (the full set).

    Examples:
      5  → [5]
      8  → [5, 8]
      12 → [5, 8, 12]
      20 → [5, 8, 12, 16, 20]
      30 → [5, 8, 12, 16, 22, 30]
    """
    if n_features <= 5:
        return [n_features]

    steps = [5, 8, 12, 16]
    # add one intermediate step at ~75% if the total is large
    if n_features > 20:
        mid = int(round(n_features * 0.75))
        if mid not in steps and mid > steps[-1]:
            steps.append(mid)
    steps.append(n_features)

    # keep only those <= n_features, deduplicate, preserve order
    seen = set()
    result = []
    for s in steps:
        if s <= n_features and s not in seen:
            seen.add(s)
            result.append(s)
    if n_features not in seen:
        result.append(n_features)
    return result


@api_view(['POST'])
def run_dice_analysis(request):
    """
    Run DiCE Hybrid counterfactual analysis.

    Payload:
      {
        "model_name": "CatBoost",
        "sample_index": 12,
        "actionable_features": ["age", "weight", "bmi"],
        "bounds_mode": "auto" | "manual",
        "manual_bounds": {                                (only if bounds_mode == "manual")
          "age":    { "lower": 30, "upper": 60 },
          "weight": { "lower": 60, "upper": 90 },
          "diet":   { "allowed_categories": ["A", "B"] }
        },
        "num_counterfactuals": 4,
        "beam_width": 5
      }
    """
    training_context = temp_data.get("last_training_context")
    if not training_context:
        return Response({"error": "No training context found."}, status=400)

    model_name = request.data.get("model_name")
    sample_index = request.data.get("sample_index")
    actionable_features = request.data.get("actionable_features") or []
    bounds_mode = (request.data.get("bounds_mode") or "auto").lower()
    manual_bounds = request.data.get("manual_bounds") or {}

    if not model_name:
        return Response({"error": "model_name is required."}, status=400)
    if sample_index is None:
        return Response({"error": "sample_index is required."}, status=400)
    if not isinstance(actionable_features, list) or not actionable_features:
        return Response(
            {"error": "actionable_features must be a non-empty list."},
            status=400,
        )
    if bounds_mode not in ("auto", "manual"):
        return Response({"error": "bounds_mode must be 'auto' or 'manual'."}, status=400)

    try:
        sample_index = int(sample_index)
    except (TypeError, ValueError):
        return Response({"error": "sample_index must be an integer."}, status=400)

    try:
        num_counterfactuals = int(request.data.get("num_counterfactuals", 4))
        num_counterfactuals = max(1, min(num_counterfactuals, 20))
    except (TypeError, ValueError):
        num_counterfactuals = 4

    ranking_strategy = (request.data.get("ranking_strategy") or "minimum_changes").lower()
    if ranking_strategy not in ("minimum_changes", "maximum_confidence"):
        ranking_strategy = "minimum_changes"

    try:
        artifact = _get_trained_artifact(
            model_name,
            target_column=training_context.get("target"),
        )
    except ValueError as e:
        return Response({"error": str(e)}, status=400)

    try:
        model = artifact["model"]
        preprocess = artifact["preprocess"]
        feature_names = artifact["feature_names"]
        selected_features = artifact.get("selected_features")
        class_names = artifact["class_names"]
        X_eval = artifact["X_eval"]
        X_eval_raw = artifact["X_eval_raw"]
        y_eval = artifact.get("y_eval")

        if len(class_names) < 2:
            return Response({"error": "DiCE needs at least 2 classes."}, status=400)

        if X_eval_raw is None:
            return Response({"error": "Raw evaluation data not available."}, status=400)

        if sample_index < 0 or sample_index >= len(X_eval_raw):
            return Response(
                {"error": f"sample_index must be between 0 and {len(X_eval_raw)-1}."},
                status=400,
            )

        # validate actionable features
        invalid_feats = [
            f for f in actionable_features if f not in X_eval_raw.columns
        ]
        if invalid_feats:
            return Response({
                "error": f"Some actionable features are not in the dataset: {invalid_feats}"
            }, status=400)

        try:
            target_class_index = int(request.data.get("target_class_index", 1))
        except (TypeError, ValueError):
            target_class_index = 1

        if target_class_index < 0 or target_class_index >= len(class_names):
            return Response(
                {"error": f"target_class_index must be between 0 and {len(class_names)-1}."},
                status=400,
            )

        target_class_name = class_names[target_class_index]
        # the "failure" class is whatever the model originally predicted (not target)
        # we'll set failure_class_name from the actual prediction below

        # Build raw_query_df from iloc[[idx]] to preserve DataFrame dtypes.
        # Do NOT use pd.DataFrame([series]) — Pandas upcasts int→float in a Series,
        # which then stringifies to "1.0" instead of "1" for categorical features.
        raw_query_df = X_eval_raw.iloc[[sample_index]].copy()
        raw_query_row = raw_query_df.iloc[0].copy()

        original_pred_idx, original_proba = _predict_via_pipeline(
            model, preprocess, raw_query_df,
            feature_names, selected_features,
        )

        if original_pred_idx == target_class_index:
            return Response({
                "message": (
                    f"This sample is already predicted as '{target_class_name}'. "
                    f"DiCE only runs on samples NOT predicted as the target class."
                ),
                "original_prediction": class_names[original_pred_idx],
                "original_proba": float(original_proba[original_pred_idx]),
            }, status=200)

        failure_class_name = (
            class_names[original_pred_idx]
            if original_pred_idx < len(class_names) else str(original_pred_idx)
        )

        # rank actionable features by importance for this model
        actionable_ranked = _rank_actionable_features_by_importance(
            actionable_features=actionable_features,
            model_name=model_name,
            fallback_features=feature_names,
        )

        # build success mask for realistic bounds
        success_mask = _build_success_mask_for_dice(
            model, X_eval, y_eval, target_class_index
        )

        if not success_mask.any():
            return Response({
                "error": "No success cases found in the evaluation data."
            }, status=400)

        # build search space (realistic + extended values) for each actionable feature
        search_space = _build_actionable_search_space(
            actionable_features_ranked=actionable_ranked,
            X_raw=X_eval_raw,
            success_mask=success_mask,
            raw_query_row=raw_query_row,
            bounds_mode=bounds_mode,
            manual_bounds=manual_bounds,
            artifact=artifact,
        )

        if not search_space:
            return Response(
                {"error": "Could not build a search space from the actionable features."},
                status=500,
            )

        # original target-class probability (before any changes)
        original_target_probability = (
            float(original_proba[target_class_index])
            if target_class_index < len(original_proba) else 0.0
        )

        # ── progressive search: try increasing feature subsets ─────────────
        subset_sizes = _get_progressive_subset_sizes(len(actionable_ranked))
        all_found_states = []
        all_near_miss_states = []
        cumulative_diagnostics = {
            "candidates_raw": 0,
            "candidates_after_clip": 0,
            "candidates_reaching_target": 0,
            "candidates_near_miss": 0,
            "top_target_probability_found": 0.0,
            "dice_error": None,
            "subset_attempts": [],
        }
        seen_global_sigs = set()

        for subset_size in subset_sizes:
            subset_features = actionable_ranked[:subset_size]

            new_found, new_near_miss, diag = _run_dice_genetic(
                model=model,
                preprocess=preprocess,
                feature_names=feature_names,
                selected_features=selected_features,
                raw_query_row=raw_query_row,
                target_class_index=target_class_index,
                search_space=search_space,
                X_eval_raw=X_eval_raw,
                y_eval=y_eval,
                training_context=training_context,
                actionable_features_ranked=subset_features,
                num_counterfactuals=num_counterfactuals,
                original_target_probability=original_target_probability,
                artifact=artifact,
                raw_query_df=raw_query_df,
            )

            # accumulate diagnostics
            for k in ("candidates_raw", "candidates_after_clip",
                      "candidates_reaching_target", "candidates_near_miss"):
                cumulative_diagnostics[k] += diag.get(k, 0)
            if diag.get("top_target_probability_found", 0) > cumulative_diagnostics["top_target_probability_found"]:
                cumulative_diagnostics["top_target_probability_found"] = diag["top_target_probability_found"]
            if diag.get("dice_error"):
                cumulative_diagnostics["dice_error"] = diag["dice_error"]
            cumulative_diagnostics["subset_attempts"].append({
                "subset_size": subset_size,
                "found": len(new_found),
                "near_miss": len(new_near_miss),
            })

            # deduplicate across subsets
            for state in new_found:
                sig = _change_signature(state["changes"])
                if sig not in seen_global_sigs:
                    seen_global_sigs.add(sig)
                    all_found_states.append(state)
            for state in new_near_miss:
                sig = _change_signature(state["changes"])
                if sig not in seen_global_sigs:
                    seen_global_sigs.add(sig)
                    all_near_miss_states.append(state)

            # stop if we already have more than enough successful CFs
            if len(all_found_states) >= num_counterfactuals * 2:
                break

        found_states = all_found_states

        if not found_states:
            # build a helpful near-miss summary if available
            best_near_miss = None
            if all_near_miss_states:
                nm_sorted = sorted(
                    all_near_miss_states,
                    key=lambda s: -s["target_proba"]
                )
                nm = nm_sorted[0]
                best_near_miss = {
                    "num_changes": nm["num_changes"],
                    "target_probability": round(float(nm["target_proba"]), 4),
                    "probability_gain": round(
                        float(nm["target_proba"]) - original_target_probability, 4
                    ),
                }

            return Response({
                "message": (
                    f"No counterfactuals could fully convert this sample to '{target_class_name}'. "
                    f"Try expanding the actionable features, widening the bounds, or "
                    f"selecting a different ranking strategy."
                ),
                "model_name": model_name,
                "sample_index": sample_index,
                "original_prediction": failure_class_name,
                "target_class": target_class_name,
                "actionable_features_ranked": actionable_ranked,
                "actionable_feature_count": len(actionable_ranked),
                "bounds_mode": bounds_mode,
                "ranking_source": cumulative_diagnostics.get("dice_error") and "error" or None,
                "counterfactuals": [],
                "near_miss_candidates": len(all_near_miss_states),
                "best_near_miss": best_near_miss,
                "diagnostics": {
                    "candidates_generated": cumulative_diagnostics["candidates_raw"],
                    "candidates_after_bounds_clip": cumulative_diagnostics["candidates_after_clip"],
                    "candidates_reaching_target": cumulative_diagnostics["candidates_reaching_target"],
                    "candidates_near_miss": cumulative_diagnostics["candidates_near_miss"],
                    "top_target_probability_found": round(
                        cumulative_diagnostics["top_target_probability_found"], 4
                    ),
                    "original_target_probability": round(original_target_probability, 4),
                    "subset_attempts": cumulative_diagnostics["subset_attempts"],
                    "error": cumulative_diagnostics.get("dice_error"),
                },
            }, status=200)

        # rank by user-selected strategy (with diversity deduplication)
        ranked_cfs = _rank_counterfactuals(
            found_states=found_states,
            search_space=search_space,
            X_raw=X_eval_raw,
            success_mask=success_mask,
            strategy=ranking_strategy,
        )

        # take top N
        top_cfs = ranked_cfs[:num_counterfactuals]

        # format for frontend
        formatted_cfs = []
        for j, cf in enumerate(top_cfs, start=1):
            changes_formatted = []
            for c in cf["changes"]:
                feat_info = search_space.get(c[0], {})
                is_cat = feat_info.get("type") == "categorical"
                changes_formatted.append(
                    _format_dice_change(c[0], c[1], c[2], is_categorical=is_cat)
                )
            target_p = round(float(cf["target_proba"]), 4)
            formatted_cfs.append({
                "option_id": f"Option {j}",
                "rank": j,
                "num_changes": cf["num_changes"],
                "changes_count": cf["num_changes"],
                "confidence": target_p,
                "target_probability": target_p,
                "probability_gain": round(target_p - original_target_probability, 4),
                "plausibility": round(float(cf["plausibility"]), 4),
                "magnitude": round(float(cf["magnitude"]), 4),
                "bounds_violations_fixed": cf.get("bounds_violations_fixed", 0),
                "prediction_index": cf.get("prediction_index", target_class_index),
                "status": "success",
                "target_class": target_class_name,
                "ranking_strategy_used": ranking_strategy,
                "changes": changes_formatted,
            })

        # original values for response
        original_values = {}
        for col in X_eval_raw.columns:
            v = raw_query_row[col]
            original_values[str(col)] = (
                None if pd.isna(v) else (v.item() if hasattr(v, "item") else v)
            )

        # generate viz + Excel
        out_dir = os.path.join(settings.MEDIA_ROOT, "xai", "dice")
        os.makedirs(out_dir, exist_ok=True)
        run_id = uuid.uuid4().hex[:10]

        heatmap_url, recipe_url = _generate_dice_visualization(
            counterfactuals=formatted_cfs,
            target_class_name=target_class_name,
            model_name=model_name,
            out_dir=out_dir,
            run_id=run_id,
        )

        excel_url = _generate_dice_excel(
            counterfactuals=formatted_cfs,
            original_values=original_values,
            original_prediction=failure_class_name,
            target_class_name=target_class_name,
            model_name=model_name,
            sample_index=sample_index,
            out_dir=out_dir,
            run_id=run_id,
        )

        # search space summary for transparency
        search_space_summary = []
        for feat, info in search_space.items():
            search_space_summary.append({
                "feature": feat,
                "display_name": _display_name(feat),
                "type": info["type"],
                "n_realistic_values": len(info["realistic_values"]),
                "n_extended_values": len(info["extended_values"]),
                "bounds": info["bounds"],
                "stats": info.get("stats", {}),
            })

        # ranking source for transparency — use the same helper used during feature ranking
        _, ranking_source, ranking_source_model = _get_feature_ranking_for_model(
            model_name=model_name,
            fallback_features=feature_names,
        )

        # original class info
        original_class_index = int(original_pred_idx)
        original_class_name = failure_class_name
        original_target_prob_for_payload = round(float(original_target_probability), 4)

        payload = {
            "model_name": model_name,
            "sample_index": sample_index,
            "target_class_index": target_class_index,
            "target_class_name": target_class_name,
            "original_class_index": original_class_index,
            "original_class_name": original_class_name,
            "bounds_mode": bounds_mode,
            "ranking_strategy": ranking_strategy,
            "ranking_source": ranking_source,
            "ranking_source_model": ranking_source_model,
            "method": "dice",
            "algorithm": "genetic_counterfactual_search",
            "result": {
                "original_prediction": failure_class_name,
                "original_class_index": original_class_index,
                "original_class_name": original_class_name,
                "original_target_probability": original_target_prob_for_payload,
                "original_probabilities": [
                    {
                        "class_index": i,
                        "class_name": (
                            class_names[i] if i < len(class_names) else str(i)
                        ),
                        "probability": float(original_proba[i]),
                    }
                    for i in range(len(original_proba))
                ],
                "target_class": target_class_name,
                "target_class_index": target_class_index,
                "original_values": original_values,
                "actionable_features_ranked": actionable_ranked,
                "actionable_feature_count": len(actionable_ranked),
                "ranking_source": ranking_source,
                "ranking_source_model": ranking_source_model,
                "ranking_strategy": ranking_strategy,
                "bounds_mode": bounds_mode,
                "search_space": search_space_summary,
                "counterfactuals": formatted_cfs,
                "best_counterfactual": formatted_cfs[0] if formatted_cfs else None,
                "best_option_summary": _build_best_option_summary(
                    formatted_cfs, ranking_strategy
                ) if formatted_cfs else None,
                "plots": {
                    "heatmap": heatmap_url,
                    "recipe": recipe_url,
                },
                "downloads": {
                    "heatmap": heatmap_url,
                    "recipe": recipe_url,
                    "excel": excel_url,
                },
            },
        }

        _upsert_xai_result("dice", payload, ["model_name", "sample_index", "target_class_index"])

        _add_workflow_event(
            step="xai",
            action="dice_analysis_run",
            summary=f"Ran DiCE counterfactual analysis for '{model_name}' (sample #{sample_index}, {len(formatted_cfs)} CF(s) found)",
            details={
                "model_name": model_name,
                "sample_index": sample_index,
                "target_class": target_class_name,
                "n_counterfactuals": len(formatted_cfs),
            },
        )

        return Response(payload, status=200)

    except Exception as e:
        import traceback
        return Response({
            "error": str(e),
            "traceback": traceback.format_exc(),
        }, status=500)


# =========================================================
# AUTO-K ENDPOINTS
# =========================================================

@api_view(['POST'])
def auto_k_selection(request):
    """
    General Auto-K Selection (one model for all).
    
    Payload:
    {
        "target": "...",
        "ranking_method": "anova",
        "evaluation_mode": "kfold",
        "k_folds": 5,
        "test_size": 0.2,
        "max_k": null,
        "quick_model": "Random Forest",
        "scoring": "f1"
    }
    """
    df = _safe_df_from_temp()
    if df is None:
        return Response({"error": "No data found. Please upload first."}, status=400)

    target_column = request.data.get("target")
    if not target_column or target_column not in df.columns:
        return Response({"error": "Invalid target column."}, status=400)

    ranking_method = (request.data.get("ranking_method") or "anova").lower()
    evaluation_mode = (request.data.get("evaluation_mode") or "kfold").lower()
    test_size = float(request.data.get("test_size", 0.2))
    k_folds = int(request.data.get("k_folds", 5))
    quick_model = request.data.get("quick_model") or "Random Forest"
    scoring = (request.data.get("scoring") or "f1").lower()

    max_k = request.data.get("max_k")
    if max_k is not None:
        try:
            max_k = int(max_k)
        except (TypeError, ValueError):
            max_k = None

    if ranking_method not in ["anova", "chi2", "mutual_info", "kruskal", "mrmr"]:
        return Response({"error": "Invalid ranking_method."}, status=400)

    if evaluation_mode not in ["split", "kfold", "split_kfold"]:
        return Response({"error": "Invalid evaluation_mode."}, status=400)

    if scoring not in ["f1", "accuracy", "precision", "recall"]:
        return Response(
            {"error": "scoring must be: f1, accuracy, precision, or recall."},
            status=400
        )

    try:
        result = _run_auto_k_selection(
            df=df,
            target_column=target_column,
            ranking_method=ranking_method,
            evaluation_mode=evaluation_mode,
            test_size=test_size,
            k_folds=k_folds,
            max_k=max_k,
            quick_model_name=quick_model,
            scoring=scoring,
        )

        return Response({
            "target": target_column,
            **result,
        }, status=200)

    except Exception as e:
        import traceback
        return Response({
            "error": str(e),
            "traceback": traceback.format_exc(),
        }, status=500)


@api_view(['POST'])
def auto_k_per_model_analysis(request):
    """
    Per-Model Auto-K Analysis with Hybrid speed strategy.
    
    Payload:
    {
        "target": "...",
        "selected_models": ["Random Forest", "XGBoost", ...],
        "ranking_method": "anova",
        "evaluation_mode": "kfold",
        "k_folds": 5,
        "test_size": 0.2,
        "max_k": null,
        "metric": "f1",
        "use_hybrid_speed": true
    }
    """
    df = _safe_df_from_temp()
    if df is None:
        return Response({"error": "No data found. Please upload first."}, status=400)

    target = request.data.get("target")
    if not target or target not in df.columns:
        return Response({"error": "Invalid target column."}, status=400)

    selected_models = request.data.get("selected_models") or []
    if not selected_models or not isinstance(selected_models, list):
        return Response(
            {"error": "selected_models must be a non-empty list."},
            status=400
        )

    ranking_method = (request.data.get("ranking_method") or "anova").lower()
    evaluation_mode = (request.data.get("evaluation_mode") or "kfold").lower()
    test_size = float(request.data.get("test_size", 0.2))
    k_folds = int(request.data.get("k_folds", 5))
    metric = (request.data.get("metric") or "f1").lower()
    use_hybrid_speed = bool(request.data.get("use_hybrid_speed", True))

    max_k = request.data.get("max_k")
    if max_k is not None:
        try:
            max_k = int(max_k)
        except (TypeError, ValueError):
            max_k = None

    if ranking_method not in ["anova", "chi2", "mutual_info", "kruskal", "mrmr"]:
        return Response({"error": "Invalid ranking_method."}, status=400)

    if evaluation_mode not in ["split", "kfold", "split_kfold"]:
        return Response({"error": "Invalid evaluation_mode."}, status=400)

    if metric not in ["f1", "accuracy", "precision", "recall"]:
        return Response(
            {"error": "metric must be: f1, accuracy, precision, or recall."},
            status=400
        )

    valid_models = list(MODEL_PROFILES.keys())
    invalid = [m for m in selected_models if m not in valid_models]
    if invalid:
        return Response(
            {"error": f"Invalid models: {invalid}."},
            status=400
        )

    try:
        result = _run_auto_k_per_model(
            df=df,
            target_column=target,
            selected_models=selected_models,
            ranking_method=ranking_method,
            evaluation_mode=evaluation_mode,
            test_size=test_size,
            k_folds=k_folds,
            max_k=max_k,
            metric=metric,
            use_hybrid_speed=use_hybrid_speed,
        )

        return Response({
            "target": target,
            "selected_models": selected_models,
            **result,
        }, status=200)

    except Exception as e:
        import traceback
        return Response({
            "error": str(e),
            "traceback": traceback.format_exc(),
        }, status=500)


@api_view(['POST'])
def feature_stability_analysis(request):
    """
    Feature Stability Analysis (kept for future use).
    
    Payload:
    {
        "target": "...",
        "method": "anova",
        "k_folds": 5,
        "top_k_threshold": null
    }
    """
    df = _safe_df_from_temp()
    if df is None:
        return Response({"error": "No data found. Please upload first."}, status=400)

    target_column = request.data.get("target")
    if not target_column or target_column not in df.columns:
        return Response({"error": "Invalid target column."}, status=400)

    method = (request.data.get("method") or "anova").lower()
    k_folds = int(request.data.get("k_folds", 5))
    top_k_threshold = request.data.get("top_k_threshold")

    if top_k_threshold is not None:
        try:
            top_k_threshold = int(top_k_threshold)
        except (TypeError, ValueError):
            top_k_threshold = None

    if method not in ["anova", "chi2", "mutual_info", "kruskal", "mrmr"]:
        return Response({"error": "Invalid method."}, status=400)

    if k_folds < 3 or k_folds > 10:
        return Response({"error": "k_folds must be between 3 and 10."}, status=400)

    try:
        stability_data = _compute_feature_stability(
            df=df,
            target_column=target_column,
            method=method,
            k_folds=k_folds,
            top_k_threshold=top_k_threshold,
        )

        stability_list = []
        for name, info in stability_data.items():
            stability_list.append({
                "name": name,
                "display_name": _display_name(name),
                **info,
            })

        stability_list.sort(
            key=lambda x: (-x["selection_frequency"], x["avg_rank"])
        )

        n_stable = sum(1 for s in stability_list if s["stability_label"] == "stable")
        n_moderate = sum(1 for s in stability_list if s["stability_label"] == "moderate")
        n_unstable = sum(1 for s in stability_list if s["stability_label"] == "unstable")

        return Response({
            "target": target_column,
            "method": method,
            "k_folds": k_folds,
            "summary": {
                "total_features": len(stability_list),
                "stable_count": n_stable,
                "moderate_count": n_moderate,
                "unstable_count": n_unstable,
            },
            "features": stability_list,
        }, status=200)

    except Exception as e:
        import traceback
        return Response({
            "error": str(e),
            "traceback": traceback.format_exc(),
        }, status=500)

# ----------------------------------------------------------------
# 4) Export model
# ----------------------------------------------------------------

# ------------------------------------------------------------
# Step 11 — Model Export
# ------------------------------------------------------------
@api_view(['POST'])
def export_model(request):
    """
    Train final model on FULL dataset (balanced if exists) and export as .joblib
    Payload: { target: "...", model_name: "LightGBM" }
    """
    df = _safe_df_from_temp()
    target_column = request.data.get("target")
    model_name = request.data.get("model_name")

    if df is None:
        return Response({"error": "No data found. Upload first."}, status=400)

    if not target_column or target_column not in df.columns:
        return Response({"error": "Invalid target column."}, status=400)

    models = {
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Logistic Regression": LogisticRegression(max_iter=2000),
        "KNN": KNeighborsClassifier(n_neighbors=7),
        "SVM": SVC(kernel="rbf", probability=True),
        "Naive Bayes": GaussianNB(),
        "Neural Network": MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=1000, random_state=42),
        "XGBoost": XGBClassifier(n_estimators=300, learning_rate=0.05, random_state=42, n_jobs=1),
        "CatBoost": CatBoostClassifier(iterations=300, depth=6, learning_rate=0.05, verbose=False, random_seed=42),
        "LightGBM": lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, random_state=42, n_jobs=1, verbose=-1),
        "AdaBoost": AdaBoostClassifier(n_estimators=150, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    }

    if model_name not in models:
        return Response({"error": "Invalid model name."}, status=400)

    try:
        balanced_store = temp_data.get("balanced_store") or {}
        use_balanced = target_column in balanced_store

        media_path = getattr(settings, 'MEDIA_ROOT', os.path.join(os.getcwd(), 'media'))
        models_dir = os.path.join(media_path, "exported_models")
        os.makedirs(models_dir, exist_ok=True)

        file_id = str(uuid4())[:8]
        filename = f"{model_name.replace(' ', '_')}_{target_column}_{file_id}.joblib"
        full_path = os.path.join(models_dir, filename)

        if use_balanced:
            balance_cfg = balanced_store.get(target_column, {})
            balance_method = balance_cfg.get("method")
            balance_strategy = balance_cfg.get("strategy", "auto")

            X_raw, y, le = _build_X_y_any(df, target_column)
            preprocess, _, _ = _build_preprocess_pipeline(df, target_column)

            X_proc = preprocess.fit_transform(X_raw)
            X_proc = pd.DataFrame(X_proc).astype(float)

            X_proc, y = _apply_balance_method(X_proc, y, balance_method, balance_strategy)

            pipe = Pipeline([
                ('classifier', models[model_name])
            ])
            pipe.fit(X_proc, y)

            payload = {
                "pipeline": pipe,
                "label_encoder": le,
                "feature_columns": list(X_proc.columns),
                "target": target_column,
                "model_name": model_name,
                "used_balanced_data": True,
                "balancing_info": balance_method
            }
        else:
            X_raw, y, le = _build_X_y_any(df, target_column)
            preprocess, _, _ = _build_preprocess_pipeline(df, target_column)

            pipe = Pipeline([
                ("prep", preprocess),
                ("clf", models[model_name])
            ])
            pipe.fit(X_raw, y)

            payload = {
                "pipeline": pipe,
                "label_encoder": le,
                "raw_feature_columns": list(X_raw.columns),
                "feature_type_overrides": temp_data.get("feature_type_overrides") or {},
                "target": target_column,
                "model_name": model_name,
                "used_balanced_data": False,
                "balancing_info": None
            }

        joblib.dump(payload, full_path)

        # IMPORTANT: build absolute URL instead of hardcode
        download_url = request.build_absolute_uri(
            f"{settings.MEDIA_URL}exported_models/{filename}"
        ) + f"?t={int(time.time())}"

        return Response({
            "download_url": download_url,
            "filename": filename
        }, status=200)

    except Exception as e:
        return Response({"error": str(e)}, status=500)


# ======================================================================
# SECTION — WORKFLOW HISTORY
# ======================================================================

@api_view(["GET"])
def get_workflow_history_api(request):
    """Return the full in-memory workflow history for the current session."""
    history = _get_workflow_history()
    return Response({
        "workflow_history": history,
        "total_events": len(history),
        "latest_event": history[-1] if history else None,
    }, status=200)


# ======================================================================
# SECTION — WORKFLOW REPORT EXPORT
# ======================================================================

def _aggregate_report_context(request=None):
    """
    Build the context dict expected by build_workflow_report().
    Reads exclusively from temp_data — never mutates it.
    All keys use .get() with safe defaults so missing data yields None,
    not a crash.
    """
    import shutil

    df = temp_data.get("current_df")
    training_ctx = temp_data.get("last_training_context") or {}
    opt_results = temp_data.get("last_optimization_results") or []
    xai_raw = temp_data.get("last_xai_results") or {}
    history = _get_workflow_history()

    # ── Upload event ──────────────────────────────────────────────────
    upload_event = next(
        (e for e in history if e.get("action") == "file_uploaded"), None
    )
    upload_details = (upload_event or {}).get("details") or {}
    dataset_filename = upload_details.get("filename")
    initial_rows = upload_details.get("rows")
    initial_columns = upload_details.get("columns") or []

    # ── Dataset preview (only when narrow enough to be readable) ──────
    final_rows = len(df) if df is not None else None
    dataset_preview = None
    if df is not None and df.shape[1] <= 12:
        try:
            dataset_preview = (
                _restore_original_column_names(df).head(10).to_dict("records")
            )
        except Exception:
            pass

    # ── Variable descriptions (reuse _infer_feature_type) ─────────────
    variable_descriptions = []
    if df is not None:
        overrides = temp_data.get("feature_type_overrides") or {}
        for col in df.columns:
            try:
                inferred = _infer_feature_type(df, col)
                selected_type = overrides.get(col, inferred)
                n_unique = int(df[col].nunique())
                n_missing = int(df[col].isna().sum())
                examples = [
                    str(v) for v in df[col].dropna().unique()[:4]
                ]
                variable_descriptions.append({
                    "name": _display_name(col),
                    "type": selected_type,
                    "n_unique": n_unique,
                    "missing": n_missing,
                    "examples": examples,
                })
            except Exception:
                pass

    # ── Target distribution ────────────────────────────────────────────
    target = training_ctx.get("target")
    n_classes = training_ctx.get("n_classes")
    target_distribution = None
    if df is not None and target and target in df.columns:
        try:
            counts = df[target].value_counts()
            total = len(df)
            target_distribution = [
                {
                    "label": str(lbl),
                    "count": int(cnt),
                    "ratio": float(cnt) / total,
                }
                for lbl, cnt in counts.items()
            ]
        except Exception:
            pass

    # ── Class labels (from encoding map if target was encoded) ────────
    class_labels = None
    encoding_mappings = temp_data.get("column_encoding_mappings") or {}
    if target and target in encoding_mappings:
        human = (encoding_mappings[target] or {}).get("human_readable") or {}
        if human:
            try:
                max_idx = max(int(k) for k in human.keys())
                class_labels = [
                    str(human.get(str(i), f"Class {i}"))
                    for i in range(max_idx + 1)
                ]
            except Exception:
                pass

    # ── Imputation summary ────────────────────────────────────────────
    imp_events = [e for e in history if e.get("step") == "imputation"]
    imputation_summary = None
    if imp_events:
        latest_imp = imp_events[-1]
        applied = (latest_imp.get("details") or {}).get("applied_methods") or {}
        cols_imp = []
        for col, method_name in applied.items():
            n_miss = None
            final_type = None
            if df is not None and col in df.columns:
                n_miss = int(df[col].isna().sum())
                try:
                    final_type = _infer_feature_type(df, col)
                except Exception:
                    pass
            cols_imp.append({
                "name": _display_name(col),
                "method": method_name,
                "missing_count": n_miss,
                "final_type": final_type,
            })
        imputation_summary = {"strategy": "global", "columns": cols_imp}

    # ── Training config ───────────────────────────────────────────────
    evaluation_mode = training_ctx.get("evaluation_mode")
    test_size = training_ctx.get("test_size")
    k_folds = training_ctx.get("k_folds")
    selected_models = training_ctx.get("selected_models") or []
    random_state = 42

    # ── Feature selection ─────────────────────────────────────────────
    use_feature_selection = training_ctx.get("use_feature_selection", False)
    raw_selected_features = training_ctx.get("selected_features") or []
    selected_features = [_display_name(f) for f in raw_selected_features]

    raw_per_model = training_ctx.get("selected_features_per_model") or {}
    per_model_features = None
    if raw_per_model:
        per_model_features = {
            model: [_display_name(f) for f in feats]
            for model, feats in raw_per_model.items()
        }

    saved_fs_mode = training_ctx.get("feature_selection_mode")
    if saved_fs_mode:
        fs_mode = saved_fs_mode
    elif per_model_features:
        fs_mode = "per_model"
    elif use_feature_selection:
        fs_mode = "global"
    else:
        fs_mode = None

    # Feature ranking method from workflow history (scores not persisted)
    stored_ranking = temp_data.get("last_feature_ranking")

    feature_ranking_ctx = None
    if stored_ranking:
        feature_ranking_ctx = {
            "method": stored_ranking.get("method"),
            "scoring": stored_ranking.get("scoring"),
            "scores": stored_ranking.get("scores"),
        }
    else:
        fs_events = [e for e in history if e.get("action") == "features_ranked"]
        if fs_events:
            det = fs_events[-1].get("details") or {}
            feature_ranking_ctx = {
                "method": det.get("method"),
                "scoring": None,
                "scores": None,
            }

    # ── Balancing ─────────────────────────────────────────────────────
    used_balanced_data = training_ctx.get("used_balanced_data", False)
    balancing_method = training_ctx.get("balancing_info")

    # ── Optimization ──────────────────────────────────────────────────
    use_optimization = training_ctx.get("use_optimization", False)
    stored_training_models = training_ctx.get("selected_training_models") or []
    optimized_used_models = [
        item["model_name"] for item in stored_training_models
        if item.get("mode") == "optimized"
    ]
    use_optimized_params = bool(optimized_used_models) or (use_optimization and bool(opt_results))

    # ── Training results ──────────────────────────────────────────────
    model_results = training_ctx.get("model_results") or []
    sort_metric = (
        (request.data.get("sort_metric") if request and hasattr(request, "data") else None)
        or "f1"
    )
    try:
        confusion_matrix_count = int(
            (request.data.get("confusion_matrix_count") if request and hasattr(request, "data") else None)
            or 3
        )
    except Exception:
        confusion_matrix_count = 3
    confusion_matrix_count = max(1, min(10, confusion_matrix_count))

    # ── XAI — pass through flat {method: [entry]} structure,
    #          converting media URLs → absolute filesystem paths per entry ──
    xai_results = {}
    _media_url_prefix = settings.MEDIA_URL.rstrip("/")
    for method_key, entries in xai_raw.items():
        if not isinstance(entries, list):
            continue
        xai_results[method_key] = []
        for payload in entries:
            if not isinstance(payload, dict):
                continue
            entry = dict(payload)
            if method_key in ("pia", "shap", "lime_global", "lime_local", "dice"):
                result_obj = entry.get("result") or {}
                plots = result_obj.get("plots") or {}
                abs_plots = {}
                for plot_key, url in plots.items():
                    if url and isinstance(url, str) and url.startswith(_media_url_prefix):
                        rel = url[len(_media_url_prefix):].lstrip("/").replace("/", os.sep)
                        abs_plots[plot_key] = os.path.join(settings.MEDIA_ROOT, rel)
                if abs_plots:
                    entry["abs_plots"] = abs_plots
            xai_results[method_key].append(entry)
    return {
        # Dataset
        "dataset_filename": dataset_filename,
        "initial_rows": initial_rows,
        "initial_columns": initial_columns,
        "final_rows": final_rows,
        "dataset_preview": dataset_preview,
        "variable_descriptions": variable_descriptions,
        # Target
        "target": target,
        "n_classes": n_classes,
        "class_labels": class_labels,
        "target_distribution": target_distribution,
        # Imputation
        "imputation_summary": imputation_summary,
        "imputation_type_changes": None,
        # Training config
        "evaluation_mode": evaluation_mode,
        "test_size": test_size,
        "k_folds": k_folds,
        "random_state": random_state,
        "selected_models": selected_models,
        # Feature selection
        "use_feature_selection": use_feature_selection,
        "feature_selection_mode": fs_mode,
        "feature_selection_origin": None,
        "selected_features": selected_features,
        "per_model_features": per_model_features,
        "feature_ranking": feature_ranking_ctx,
        # Balancing
        "used_balanced_data": used_balanced_data,
        "balancing_method": balancing_method,
        # Optimization
        "use_optimization": use_optimization,
        "use_optimized_params": use_optimized_params,
        "optimized_used_models": optimized_used_models,
        "optimization_results": opt_results,
        # Training
        "sort_metric": sort_metric,
        "confusion_matrix_count": confusion_matrix_count,
        "model_results": model_results,
        # XAI
        "xai_results": xai_results,
        # Predictions
        "prediction_details": list(temp_data.get("last_prediction_details") or []),
        "feature_display_names": dict(temp_data.get("column_name_map") or {}),
        # Workflow audit log
        "workflow_history": history,
    }


@api_view(["POST"])
def export_workflow_report(request):
    """Generate a comprehensive workflow PDF and return a download URL."""
    import traceback as _tb
    import shutil

    try:
        # Require at least a completed training step
        if not temp_data.get("last_training_context"):
            return Response(
                {"error": "No trained models found. Complete the training step first."},
                status=400,
            )

        # Set up reports directory
        reports_dir = os.path.join(settings.MEDIA_ROOT, "reports")
        os.makedirs(reports_dir, exist_ok=True)

        # Clean up reports older than 24 hours
        try:
            now = time.time()
            for fname in os.listdir(reports_dir):
                fp = os.path.join(reports_dir, fname)
                if os.path.isfile(fp) and now - os.path.getmtime(fp) > 86400:
                    os.remove(fp)
        except Exception:
            pass

        # Aggregate context from temp_data
        context = _aggregate_report_context(request)

        # Output PDF path
        filename = f"apherai_report_{uuid.uuid4().hex[:8]}.pdf"
        output_path = os.path.join(reports_dir, filename)

        # Isolated tmp dir for intermediate chart images
        tmp_dir = os.path.join(reports_dir, f"_tmp_{uuid.uuid4().hex[:6]}")

        # Generate the PDF
        import traceback

        try:
            print("### export_workflow_report endpoint called")
            print("### build_workflow_report function file:", build_workflow_report.__code__.co_filename)
            print("### context keys:", list(context.keys()))

            build_workflow_report(output_path, context, tmp_dir=tmp_dir)

        except Exception as e:
            print("### WORKFLOW REPORT ERROR ###")
            traceback.print_exc()
            return Response(
                {"error": str(e)},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR
            )

        # Delete intermediate chart images
        shutil.rmtree(tmp_dir, ignore_errors=True)

        # Build download URL (normalize separators for Windows)
        media_url = settings.MEDIA_URL.rstrip("/")
        download_url = request.build_absolute_uri(
            f"{media_url}/reports/{filename}"
        )

        return Response(
            {"success": True, "download_url": download_url, "filename": filename},
            status=200,
        )

    except Exception as exc:
        logger.error(f"export_workflow_report failed:\n{_tb.format_exc()}")
        return Response(
            {"error": str(exc), "traceback": _tb.format_exc()},
            status=500,
        )
