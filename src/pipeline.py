"""Spesifikasi preprocessing identik untuk RLB, Random Forest, dan XGBoost.
Semua transformasi di-fit di dalam fold CV (tanpa kebocoran data).
"""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

TARGET = "price"
CATEGORICAL = ["district", "city"]
NUMERICAL = ["bed_rooms", "bath_rooms",
             "carport", "land_area", "building_area"]
FEATURES = CATEGORICAL + NUMERICAL


def make_pipeline(estimator):
    preprocess = ColumnTransformer(
        transformers=[
            ("numeric", SimpleImputer(strategy="median"), NUMERICAL),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ],
        remainder="drop",
        sparse_threshold=1.0,
    )
    return Pipeline(steps=[("preprocess", preprocess), ("model", estimator)])
