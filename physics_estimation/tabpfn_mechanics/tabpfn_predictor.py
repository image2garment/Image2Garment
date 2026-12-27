"""
TabPFN-2.5 physics parameter predictor (I2G-Mechanics stage 2).

Drop-in replacement for step3_physics_predictor.PhysicsParameterPredictor: same feature
matrix (33 composition pct + structure + family, no weight/thickness input), same
`.predict(structured_data, sample_ids) -> {param: array}` contract, same
`.target_params` / `.feature_names` / `.structure_encoder` / `.family_encoder`
attributes that vocab_bridge.validate_against_model()
read.

Two things differ from the RF, both on purpose:

1. TabPFN is in-context, not parametric. There are no learned weights to persist - the
   training set IS the model. So this class stores the fitted context (X_train_/y_train_)
   and rebuilds the TabPFN estimators lazily on first predict. Pickles are therefore small
   and portable, but the first predict() after a load pays the fit cost again (seconds).

2. No feature or target scaling. TabPFN does its own input normalisation; the numbers this
   module reproduces were measured on raw features
   and raw targets, so scaling them here would be a silent deviation from that result.

Unseen categorical values: LabelEncoder.transform() raises on a structure it never saw.
At inference that turns one bad row into a dead batch, so _transform_structure() maps
unknown values to -1 (matching how family is handled by OrdinalEncoder) and records them
in `.unknown_structures_` instead. Set strict_categories=True to get the raising behaviour.
"""

from __future__ import annotations

import numpy as np
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder

# Relative import on purpose: a saved predictor pickles as
# 'tabpfn_mechanics.tabpfn_predictor.TabPFNPhysicsPredictor', so this module must have exactly
# one identity. Import it as `from tabpfn_mechanics.tabpfn_predictor import ...` with
# physics_estimation/ on sys.path, which predict_physics.py already does.
from .feature_spec import (
    COMPOSITION_NAMES,
    FAMILY_COL,
    FEATURE_NAMES,
    PCT_COLS,
    STRUCTURE_COL,
    TARGET_PARAMS,
)


class TabPFNPhysicsPredictor:
    """Predict physics parameters from fabric metadata with TabPFN-2.5."""

    def __init__(self,
                 target_params=None,
                 device='auto',
                 no_density_thickness=True,
                 n_jobs=1,
                 strict_categories=False,
                 **tabpfn_params):
        """
        Args:
            target_params: parameter names to predict, in output order. Default: all 18.
            device: 'auto' | 'cpu' | 'cuda' — passed to TabPFNRegressor.
            no_density_thickness: True keeps weight/thickness out of the INPUT features
                (they are targets instead). False is not supported yet — see _extract_*.
            n_jobs: MultiOutputRegressor parallelism. Keep at 1 on a single GPU.
            strict_categories: raise on an unseen structure/family instead of encoding -1.
            **tabpfn_params: forwarded to TabPFNRegressor.
        """
        if not no_density_thickness:
            raise NotImplementedError(
                'no_density_thickness=False would feed Weight_gsm/Thickness_mm as inputs '
                'while they are also targets. Drop them from target_params first.'
            )

        self.target_params = list(target_params) if target_params else list(TARGET_PARAMS)
        self.device = device
        self.no_density_thickness = no_density_thickness
        self.n_jobs = n_jobs
        self.strict_categories = strict_categories
        self.tabpfn_params = tabpfn_params

        self.structure_encoder = LabelEncoder()
        self.family_encoder = OrdinalEncoder(
            handle_unknown='use_encoded_value',
            unknown_value=-1,
            dtype=np.int64,
        )
        self.feature_names = list(FEATURE_NAMES)

        self.X_train_ = None
        self.y_train_ = None
        self.unknown_structures_ = set()
        self.is_fitted = False

        self._model = None  # built lazily, never pickled

    # ── model construction ────────────────────────────────────────────────────────────

    def _build_model(self):
        from tabpfn import TabPFNRegressor  # imported late: heavy, and only needed to run

        base = TabPFNRegressor(device=self.device, **self.tabpfn_params)
        return MultiOutputRegressor(base, n_jobs=self.n_jobs)

    def _ensure_model(self):
        """Refit the in-context estimators if this object was just unpickled."""
        if self._model is not None:
            return
        if not self.is_fitted:
            raise ValueError('Model must be fitted before making predictions. Call fit() first.')
        self._model = self._build_model()
        self._model.fit(self.X_train_, self.y_train_)

    def __getstate__(self):
        state = self.__dict__.copy()
        state['_model'] = None  # the context set is what gets persisted, not the estimators
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._model = None

    # ── categorical encoding ──────────────────────────────────────────────────────────

    def _transform_structure(self, structures, fit=False):
        structures = [str(s) for s in structures]
        if fit:
            return self.structure_encoder.fit_transform(structures)

        known = {c: i for i, c in enumerate(self.structure_encoder.classes_)}
        codes = np.empty(len(structures), dtype=np.int64)
        for i, s in enumerate(structures):
            if s in known:
                codes[i] = known[s]
            elif self.strict_categories:
                raise ValueError(f"unseen structure '{s}'; known: {sorted(known)}")
            else:
                self.unknown_structures_.add(s)
                codes[i] = -1
        return codes

    def _transform_family(self, families, fit=False):
        families_2d = np.array([str(f) for f in families]).reshape(-1, 1)
        if fit:
            return self.family_encoder.fit_transform(families_2d)
        encoded = self.family_encoder.transform(families_2d)
        if self.strict_categories and (encoded == -1).any():
            unseen = {f for f, e in zip(families_2d.ravel(), encoded.ravel()) if e == -1}
            raise ValueError(f'unseen families: {sorted(unseen)}')
        return encoded

    # ── feature extraction ────────────────────────────────────────────────────────────

    def _extract_features(self, structured_data, sample_ids, fit_encoders=False):
        """From the step3 structured_data dict — the path garments/predict_physics.py uses."""
        compositions, structures, families = [], [], []
        for sample_id in sample_ids:
            metadata = structured_data[sample_id]['metadata']
            composition = list(metadata['compositions'])
            if len(composition) != len(COMPOSITION_NAMES):
                raise ValueError(
                    f"sample {sample_id}: {len(composition)} composition values, "
                    f'expected {len(COMPOSITION_NAMES)}'
                )
            compositions.append(composition)
            structures.append(metadata['structure'])
            families.append(metadata['family'])

        X_structure = self._transform_structure(structures, fit=fit_encoders).reshape(-1, 1)
        X_family = self._transform_family(families, fit=fit_encoders)
        return np.hstack([np.asarray(compositions, dtype=float), X_structure, X_family])

    def _extract_features_from_frame(self, df, fit_encoders=False):
        """From a dataframe with the feature columns."""
        missing = [c for c in PCT_COLS + [STRUCTURE_COL, FAMILY_COL] if c not in df.columns]
        if missing:
            raise ValueError(f'dataframe is missing columns: {missing}')
        X_structure = self._transform_structure(df[STRUCTURE_COL], fit=fit_encoders).reshape(-1, 1)
        X_family = self._transform_family(df[FAMILY_COL], fit=fit_encoders)
        return np.hstack([df[PCT_COLS].values.astype(float), X_structure, X_family])

    def _extract_targets(self, structured_data, sample_ids):
        return np.array([
            [structured_data[sid]['physics_params'][p] for p in self.target_params]
            for sid in sample_ids
        ])

    # ── fit / predict ─────────────────────────────────────────────────────────────────

    def fit(self, structured_data, train_ids, verbose=True):
        """Fit from step3 structured_data (same signature as PhysicsParameterPredictor.fit)."""
        X = self._extract_features(structured_data, train_ids, fit_encoders=True)
        y = self._extract_targets(structured_data, train_ids)
        return self._fit_matrix(X, y, verbose=verbose)

    def fit_dataframe(self, df, verbose=True):
        """Fit from a dataframe (needs the target columns present)."""
        missing = [p for p in self.target_params if p not in df.columns]
        if missing:
            raise ValueError(f'dataframe is missing target columns: {missing}')
        X = self._extract_features_from_frame(df, fit_encoders=True)
        y = df[self.target_params].values.astype(float)
        return self._fit_matrix(X, y, verbose=verbose)

    def _fit_matrix(self, X, y, verbose=True):
        self.X_train_ = X
        self.y_train_ = y
        self._model = self._build_model()
        if verbose:
            print(f'Fitting TabPFN on {X.shape[0]} samples x {X.shape[1]} features '
                  f'-> {y.shape[1]} targets (device={self.device})')
        self._model.fit(X, y)
        self.is_fitted = True
        return self

    def predict(self, structured_data, sample_ids):
        """{param_name: np.ndarray} for the given samples — the RF's inference contract."""
        X = self._extract_features(structured_data, sample_ids, fit_encoders=False)
        y_pred = self.predict_matrix(X)
        return {param: y_pred[:, i] for i, param in enumerate(self.target_params)}

    def predict_dataframe(self, df):
        return self.predict_matrix(self._extract_features_from_frame(df, fit_encoders=False))

    def predict_matrix(self, X):
        self._ensure_model()
        return self._model.predict(X)

    # ── introspection ─────────────────────────────────────────────────────────────────

    def context_size(self):
        """Rows of training context carried by this predictor."""
        return 0 if self.X_train_ is None else int(self.X_train_.shape[0])

    def get_feature_importance(self, top_n=10):
        raise NotImplementedError(
            'TabPFN has no per-feature importance; use permutation importance on a held-out '
            'split if you need one.'
        )

    def __repr__(self):
        state = f'fitted on {self.context_size()} rows' if self.is_fitted else 'unfitted'
        return (f'TabPFNPhysicsPredictor({len(self.target_params)} targets, '
                f'device={self.device!r}, {state})')
