"""
feature_selector.py -- Feature selection for AeroTwin-AI ML pipeline.

Performs:
1. Correlation analysis (remove |r| > threshold pairwise)
2. Model-based importance (Random Forest)
3. Mutual information scores
4. Produces ranked feature list

Narrows ~108 engineered features to ~30-40 high-value features.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import StandardScaler


class FeatureSelector:
    """
    Multi-method feature selection for engine telemetry.

    Combines correlation filtering, model importance, and mutual
    information to select the most informative features.
    """

    def __init__(
        self,
        correlation_threshold: float = 0.95,
        min_importance: float = 0.005,
        max_features: int = 45,
    ):
        """
        Args:
            correlation_threshold: Remove one feature from pairs with |r| > this.
            min_importance: Minimum RF importance to keep a feature.
            max_features: Maximum number of features to select.
        """
        self.correlation_threshold = correlation_threshold
        self.min_importance = min_importance
        self.max_features = max_features

        self._selected_features: List[str] = []
        self._importance_scores: Dict[str, float] = {}
        self._mi_scores: Dict[str, float] = {}
        self._removed_correlated: List[str] = []

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        feature_columns: List[str],
    ) -> List[str]:
        """
        Run feature selection pipeline.

        Args:
            X: Feature DataFrame (numeric only, already cleaned).
            y: Target variable for importance/MI computation.
            feature_columns: Original feature column list.

        Returns:
            List of selected feature names.
        """
        available = [c for c in feature_columns if c in X.columns]
        X_sel = X[available].copy()

        # Step 1: Remove highly correlated features
        kept_after_corr = self._remove_correlated(X_sel)

        # Step 2: Compute model-based importance
        importance = self._compute_importance(
            X_sel[kept_after_corr], y
        )

        # Step 3: Compute mutual information
        mi = self._compute_mutual_info(
            X_sel[kept_after_corr], y
        )

        # Step 4: Combine scores and select top features
        self._selected_features = self._combine_and_select(
            kept_after_corr, importance, mi
        )

        return self._selected_features

    def _remove_correlated(self, X: pd.DataFrame) -> List[str]:
        """Remove one feature from each highly correlated pair."""
        corr_matrix = X.corr().abs()
        upper = corr_matrix.where(
            np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
        )

        to_drop = set()
        for col in upper.columns:
            high_corr = upper.index[upper[col] > self.correlation_threshold].tolist()
            if high_corr:
                to_drop.add(col)

        self._removed_correlated = list(to_drop)
        kept = [c for c in X.columns if c not in to_drop]
        return kept

    def _compute_importance(
        self, X: pd.DataFrame, y: pd.Series
    ) -> Dict[str, float]:
        """Compute Random Forest feature importance."""
        # Subsample for speed
        n_samples = min(50000, len(X))
        idx = np.random.RandomState(42).choice(len(X), n_samples, replace=False)
        X_sub = X.iloc[idx].values
        y_sub = y.iloc[idx].values

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_sub)

        rf = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            n_jobs=-1,
        )
        rf.fit(X_scaled, y_sub)

        importance = dict(zip(X.columns, rf.feature_importances_))
        self._importance_scores = importance
        return importance

    def _compute_mutual_info(
        self, X: pd.DataFrame, y: pd.Series
    ) -> Dict[str, float]:
        """Compute mutual information scores."""
        n_samples = min(30000, len(X))
        idx = np.random.RandomState(42).choice(len(X), n_samples, replace=False)
        X_sub = X.iloc[idx].values
        y_sub = y.iloc[idx].values

        mi = mutual_info_classif(X_sub, y_sub, random_state=42, n_neighbors=5)
        mi_dict = dict(zip(X.columns, mi))
        self._mi_scores = mi_dict
        return mi_dict

    def _combine_and_select(
        self,
        candidates: List[str],
        importance: Dict[str, float],
        mi: Dict[str, float],
    ) -> List[str]:
        """Combine importance and MI scores, select top features."""
        # Normalize scores to [0, 1]
        imp_values = np.array([importance.get(c, 0) for c in candidates])
        mi_values = np.array([mi.get(c, 0) for c in candidates])

        if imp_values.max() > 0:
            imp_norm = imp_values / imp_values.max()
        else:
            imp_norm = imp_values

        if mi_values.max() > 0:
            mi_norm = mi_values / mi_values.max()
        else:
            mi_norm = mi_values

        # Combined score: 60% importance + 40% MI
        combined = 0.6 * imp_norm + 0.4 * mi_norm

        # Rank and select
        ranked = sorted(
            zip(candidates, combined, imp_values, mi_values),
            key=lambda x: x[1],
            reverse=True,
        )

        # Filter by minimum importance and max count
        selected = []
        for feat, score, imp, mi_val in ranked:
            if len(selected) >= self.max_features:
                break
            if imp >= self.min_importance or mi_val > 0.01 or len(selected) < 20:
                selected.append(feat)

        return selected

    @property
    def selected_features(self) -> List[str]:
        return self._selected_features

    @property
    def importance_scores(self) -> Dict[str, float]:
        return self._importance_scores

    @property
    def mutual_info_scores(self) -> Dict[str, float]:
        return self._mi_scores

    @property
    def removed_correlated(self) -> List[str]:
        return self._removed_correlated

    def get_importance_dataframe(self) -> pd.DataFrame:
        """Get feature importance as a sorted DataFrame."""
        if not self._importance_scores:
            return pd.DataFrame()

        records = []
        for feat in self._selected_features:
            records.append({
                "feature": feat,
                "rf_importance": round(self._importance_scores.get(feat, 0), 6),
                "mutual_info": round(self._mi_scores.get(feat, 0), 6),
                "selected": True,
            })

        df = pd.DataFrame(records)
        df = df.sort_values("rf_importance", ascending=False).reset_index(drop=True)
        return df

    def save_report(self, output_path: str) -> None:
        """Save feature importance report to CSV."""
        df = self.get_importance_dataframe()
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        df.to_csv(output_path, index=False)
