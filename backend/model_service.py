"""Load the trusted Colab export once; no training at runtime."""
from pathlib import Path
import joblib
import sklearn
from shared.feature_extraction import CONTRACT_VERSION, WINDOW_SECONDS, FEATURE_NAMES, CLASSES

class ModelService:
    def __init__(self, path):
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f'Missing model: {path}. Run the Colab notebook and extract its artifacts ZIP.')
        # joblib uses pickle: only load artifacts produced by your own trusted notebook.
        self.pipeline = joblib.load(path)
        expected = {'version': CONTRACT_VERSION, 'window_seconds': WINDOW_SECONDS,
                    'features': list(FEATURE_NAMES), 'sklearn_version': sklearn.__version__}
        if getattr(self.pipeline, 'stress_contract_', None) != expected:
            raise ValueError('Model contract or scikit-learn version mismatch. Re-export with the supplied notebook.')
        if set(self.pipeline.classes_) != {0, 1}:
            raise ValueError('Expected binary model classes 0 and 1')

    def predict(self, features):
        if list(features.columns) != list(FEATURE_NAMES):
            raise ValueError('Unexpected feature columns or order')
        label = int(self.pipeline.predict(features)[0])
        probability = None
        if hasattr(self.pipeline, 'predict_proba'):
            idx = list(self.pipeline.classes_).index(label)
            probability = float(self.pipeline.predict_proba(features)[0, idx])
        return {'classification': CLASSES[label], 'label': label, 'probability': probability}
