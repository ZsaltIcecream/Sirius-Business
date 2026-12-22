import numpy as np
import torch
 
from model import load_model
from preprocess import Preprocess_error, preprocess_lightcurve
 
CLASS_NAMES = ["Eclipsing binary", "Quiet star", "Pulsator"] 
 
class StarNotFound(Exception):
    pass
 
 
class NoUsableLightCurve(Exception):
    pass
 
 
def fetch_lightcurve(kic_id: int):
    import lightkurve as lk
    search = lk.search_lightcurve(f"KIC {kic_id}", mission="Kepler", author="Kepler")
    if len(search) == 0:
        raise StarNotFound(f"No Kepler light curve found for KIC {kic_id}")
    lc = search[0].download()
    if lc is None:
        raise NoUsableLightCurve("Light curve download failed")
    return lc
 
 
class Classifier:
    def __init__(self, weights_path, model_version="dev", temperature=1.0, fetch=fetch_lightcurve):
        self.model = load_model(weights_path)
        self.model_version = model_version
        self.temperature = temperature 
        self.fetch = fetch
 
    def predict_array(self, x: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            logits = self.model(torch.tensor(x[None], dtype=torch.float32))
            return torch.softmax(logits / self.temperature, dim=1)[0].numpy()
 
    def classify(self, kic_id: int) -> dict:
        lc = self.fetch(kic_id)
        try:
            x, info = preprocess_lightcurve(lc)
        except Preprocess_error as error:
            raise NoUsableLightCurve(str(error)) from error
 
        probs = self.predict_array(x)
        label = int(probs.argmax())
        return {
            "kic_id": kic_id,
            "label": label,
            "label_name": CLASS_NAMES[label],
            "confidence": float(probs[label]),
            "probabilities": {n: float(p) for n, p in zip(CLASS_NAMES, probs)},
            "model_version": self.model_version,
            "kepmag": lc.meta.get("KEPMAG"),
            "quarter": lc.meta.get("QUARTER"),
            "ls_period_days": info["ls_period"],
            "bls_period_days": info["bls_period"],
            "folded_curves": {
                "ls_period": x[0].tolist(),
                "ls_period_x2": x[1].tolist(),
                "bls_period_x2": x[2].tolist(),
            },
        }
 