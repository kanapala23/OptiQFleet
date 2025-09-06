import numpy as np

class SimpleDemandPredictor:
    """
    Lightweight, no-external-ML-deps predictor:
    - Learns a per-customer scaling factor around observed mean demand.
    - If you want sklearn, you can swap with a real regressor later.
    """

    def __init__(self):
        self.mean_ = None
        self.noise_ = 0.15

    def fit(self, demand_array):
        demand_array = np.asarray(demand_array, dtype=float)
        self.mean_ = float(np.clip(demand_array.mean(), 0.1, None))

    def predict(self, base_demand_array, seed=123):
        rng = np.random.default_rng(seed)
        base = np.asarray(base_demand_array, dtype=float)
        if self.mean_ is None:
            self.fit(base)
        noise = rng.normal(0, self.noise_, size=base.shape)
        pred = np.clip(base * (1.0 + noise) * (self.mean_ / max(1e-6, base.mean())), 1.0, None)
        return pred.astype(int)
