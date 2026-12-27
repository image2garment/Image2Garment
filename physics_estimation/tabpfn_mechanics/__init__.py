"""TabPFN-2.5 predictor: fabric attributes -> 18 simulator parameters.

    from tabpfn_mechanics import load_predictor      # physics_estimation/ on sys.path
"""

from .tabpfn_predictor import TabPFNPhysicsPredictor

__all__ = ['TabPFNPhysicsPredictor', 'load_predictor']


def load_predictor(path):
    """joblib.load a saved predictor. The TabPFN context refits on the first predict()."""
    import joblib

    return joblib.load(path)
