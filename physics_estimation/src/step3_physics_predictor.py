"""
Step 3: Physics Parameter Predictor Model with Random Forest
General model that predicts any physics parameters from metadata
"""
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler, LabelEncoder, OrdinalEncoder
from sklearn.multioutput import MultiOutputRegressor


# Define parameter groups
PARAMETER_GROUPS = {
    'bending': [
        'Bending_Bias_Left_Stiffness_gmm2s2',
        'Bending_Bias_Right_Stiffness_gmm2s2',
        'Bending_Warp_Stiffness_gmm2s2',
        'Bending_Weft_Stiffness_gmm2s2'
    ],
    'shear': [
        'Shear_Left_Stiffness_gs2',
        'Shear_Right_Stiffness_gs2'
    ],
    'stretch': [
        'Stretch_Warp_Stiffness_gs2',
        'Stretch_Weft_Stiffness_gs2'
    ],
    'buckling_stiffness': [
        'Buckling_Stiffness_Bias_Left',
        'Buckling_Stiffness_Bias_Right',
        'Buckling_Stiffness_Warp',
        'Buckling_Stiffness_Weft'
    ],
    'buckling_ratio': [
        'Buckling_Ratio_Bias_Left',
        'Buckling_Ratio_Bias_Right',
        'Buckling_Ratio_Warp',
        'Buckling_Ratio_Weft'
    ],
    'thickness': [
        'Thickness_mm'
    ],
    'weight': [
        'Weight_gsm'
    ]
}

PARAMETER_GROUPS['all'] = sorted({
    p for group in PARAMETER_GROUPS.values() for p in group
})

# 16-param group: excludes Weight_gsm and Thickness_mm.
# Use this when weight/thickness are passed as INPUT features
# to avoid predicting them from themselves (data leakage).
PARAMETER_GROUPS['physics_only'] = sorted({
    p for p in PARAMETER_GROUPS['all']
    if p not in ('Weight_gsm', 'Thickness_mm')
})

class PhysicsParameterPredictor:
    """
    Random Forest model to predict physics parameters from fabric metadata.

    This is a general predictor that can be instantiated for different parameter groups.
    Uses a single MultiOutputRegressor to predict all target parameters simultaneously.

    Input features (5 metadata fields):
        - weight (1 float)
        - thickness (1 float)
        - compositions (33 floats)
        - structure (1 categorical -> encoded)
        - family (1 categorical -> encoded)
    """

    def __init__(self,
                 target_params=None,
                 random_state=42,
                 no_density_thickness=True,
                 **rf_params):
        """
        Initialize the Physics Parameter Predictor model

        Args:
            target_params: List of target parameter names to predict.
                          Default: bending parameters
            random_state: Random seed for reproducibility
            **rf_params: Additional parameters for RandomForestRegressor
                        (e.g., n_estimators, max_depth, min_samples_split)
        """
        # Set default target params to bending if not specified
        if target_params is None:
            target_params = PARAMETER_GROUPS['bending']

        self.target_params = target_params
        self.random_state = random_state
        self.no_density_thickness = no_density_thickness
        self.rf_params = rf_params

        # Initialize single Random Forest model with MultiOutputRegressor
        base_estimator = RandomForestRegressor(
            random_state=random_state,
            **rf_params
        )
        self.model = MultiOutputRegressor(base_estimator, n_jobs=-1)

        # Initialize scalers and encoders
        self.feature_scaler = StandardScaler()
        self.target_scaler = StandardScaler()
        self.structure_encoder = LabelEncoder()
        self.family_encoder = OrdinalEncoder(
            handle_unknown='use_encoded_value',
            unknown_value=-1,
            dtype=np.int64
        )

        # Feature names for reference
        self.feature_names = None

        # Training flag
        self.is_fitted = False

        print("\n" + "=" * 80)
        print("PHYSICS PARAMETER PREDICTOR INITIALIZED")
        print("=" * 80)
        print(f"Target parameters: {len(self.target_params)}")
        for i, param in enumerate(self.target_params, 1):
            print(f"  {i}. {param}")
        print(f"Random state: {random_state}")
        print(f"RF parameters: {rf_params if rf_params else 'default'}")
        print("=" * 80)


    def _extract_features(self, structured_data, sample_ids, fit_encoders=False):
        """
        Extract and prepare features from structured data

        Args:
            structured_data: Dictionary from load_structured_train_data()
            sample_ids: List of sample IDs to extract
            fit_encoders: Whether to fit the label encoders (True for training data)

        Returns:
            X: Feature matrix (n_samples, n_features)
            feature_names: List of feature names
        """
        no_density_thickness = self.no_density_thickness
        features_list = []

        # Collect structure and family values for encoding
        structures = []
        families = []

        for sample_id in sample_ids:
            metadata = structured_data[sample_id]['metadata']

            # Extract features
            weight = metadata['weight']
            thickness = metadata['thickness']
            compositions = metadata['compositions']  # 33 values
            structure = metadata['structure']
            family = metadata['family']

            structures.append(structure)
            families.append(family)

            # Combine numerical features
            if(no_density_thickness == False):
                numerical_features = [weight, thickness] + compositions
            else:
                numerical_features = compositions

            features_list.append(numerical_features)

        # Convert to numpy arrays for OrdinalEncoder (needs 2D input)
        families_2d = np.array(families).reshape(-1, 1)

        # Fit or transform encoders
        if fit_encoders:
            structure_encoded = self.structure_encoder.fit_transform(structures)
            family_encoded = self.family_encoder.fit_transform(families_2d)
        else:
            structure_encoded = self.structure_encoder.transform(structures)
            family_encoded = self.family_encoder.transform(families_2d)

        # Combine all features
        X_numerical = np.array(features_list)
        X_structure = structure_encoded.reshape(-1, 1)
        X_family = family_encoded  # Already 2D from OrdinalEncoder

        X = np.hstack([X_numerical, X_structure, X_family])

        # Create feature names
        if self.feature_names is None:
            composition_names = [
                'Acrylic', 'Alpaca', 'Angora', 'Cashmere', 'Cotton',
                'Cupro', 'Hemp', 'Jute', 'Linen', 'Lyocell',
                'Metallic', 'Modal', 'Nylon', 'Organic_Cotton',
                'PE', 'PP', 'PU', 'PVC', 'Polyester', 'Raccoon',
                'Recycled_Nylon', 'Recycled_Polyester', 'Silk', 'Spandex',
                'Supima_Cotton', 'TENCEL', 'TPE', 'TPU', 'Triacetate',
                'Viscose_Rayon', 'Viscose_from_Bamboo', 'Wool',
                'vinyl_acetate_copolymer'
            ]
            if(no_density_thickness == False):
                self.feature_names = ['weight', 'thickness'] + composition_names + ['structure', 'family']
            else:
                self.feature_names = composition_names + ['structure', 'family']

        return X, self.feature_names


    def _extract_targets(self, structured_data, sample_ids):
        """
        Extract target values (physics parameters) from structured data

        Args:
            structured_data: Dictionary from load_structured_train_data()
            sample_ids: List of sample IDs to extract

        Returns:
            y: Target matrix (n_samples, n_targets)
        """
        targets_list = []

        for sample_id in sample_ids:
            physics_params = structured_data[sample_id]['physics_params']

            # Extract all target parameters for this sample
            sample_targets = [physics_params[param] for param in self.target_params]
            targets_list.append(sample_targets)

        # Convert to numpy array
        y = np.array(targets_list)

        return y


    def fit(self, structured_data, train_ids, scale_features=True, scale_targets=True):
        """
        Train the model on training data

        Args:
            structured_data: Dictionary from load_structured_train_data()
            train_ids: List of sample IDs for training
            scale_features: Whether to scale features (default: True)
            scale_targets: Whether to scale targets (default: True)

        Returns:
            self
        """
        print("\n" + "=" * 80)
        print("TRAINING PHYSICS PARAMETER PREDICTOR")
        print("=" * 80)
        print(f"Training samples: {len(train_ids)}")

        # Extract features
        print("\nExtracting features...")
        X_train, feature_names = self._extract_features(structured_data, train_ids, fit_encoders=True)
        print(f"  Feature shape: {X_train.shape}")
        print(f"  Number of features: {X_train.shape[1]}")

        # Scale features
        if scale_features:
            print("\nScaling features...")
            X_train = self.feature_scaler.fit_transform(X_train)
            print("  Features scaled")

        # Extract targets
        print("\nExtracting target parameters...")
        y_train = self._extract_targets(structured_data, train_ids)
        print(f"  Target shape: {y_train.shape}")
        print(f"  Number of targets: {y_train.shape[1]}")

        # Print target statistics
        print("\nTarget statistics:")
        for i, param in enumerate(self.target_params):
            print(f"  {param}:")
            print(f"    Range: [{np.min(y_train[:, i]):.4f}, {np.max(y_train[:, i]):.4f}]")
            print(f"    Mean: {np.mean(y_train[:, i]):.4f}, Std: {np.std(y_train[:, i]):.4f}")

        # Scale targets
        if scale_targets:
            print("\nScaling targets...")
            y_train = self.target_scaler.fit_transform(y_train)
            print("  Targets scaled")

        # Train model
        print("\nTraining model...")
        self.model.fit(X_train, y_train)
        print("  Model trained")

        self.is_fitted = True

        print("\n" + "=" * 80)
        print("TRAINING COMPLETED")
        print("=" * 80)

        return self


    def predict(self, structured_data, sample_ids, scale_features=True, scale_targets=True):
        """
        Make predictions on new data

        Args:
            structured_data: Dictionary from load_structured_train_data()
            sample_ids: List of sample IDs to predict
            scale_features: Whether to scale features (default: True)
            scale_targets: Whether predictions were trained on scaled targets (default: True)

        Returns:
            predictions: Dictionary mapping parameter names to prediction arrays
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions. Call fit() first.")

        # Extract features
        X, _ = self._extract_features(structured_data, sample_ids, fit_encoders=False)

        # Scale features
        if scale_features:
            X = self.feature_scaler.transform(X)

        # Make predictions
        y_pred = self.model.predict(X)

        # Inverse transform if targets were scaled
        if scale_targets:
            y_pred = self.target_scaler.inverse_transform(y_pred)

        # Convert to dictionary format
        predictions = {}
        for i, param in enumerate(self.target_params):
            predictions[param] = y_pred[:, i]

        return predictions


    def get_feature_importance(self, top_n=10):
        """
        Get feature importances averaged across all estimators

        Args:
            top_n: Number of top features to return (default: 10)

        Returns:
            List of (feature_name, importance) tuples
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before getting feature importances.")

        # Average feature importances across all output estimators
        all_importances = []
        for estimator in self.model.estimators_:
            all_importances.append(estimator.feature_importances_)

        avg_importances = np.mean(all_importances, axis=0)

        # Sort by importance
        indices = np.argsort(avg_importances)[::-1][:top_n]
        top_features = [(self.feature_names[i], avg_importances[i]) for i in indices]

        return top_features
