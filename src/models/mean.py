import numpy as np
from .base import Prediction, PredictionModel


class MeanPosition(PredictionModel):
    """Ignores the images and answers the average training position. The floor any real model must beat."""

    def fit(self, observations):
        where = np.array([o.truth(t).position for o in observations for t in o.times()])
        self.where, self.spread = where.mean(0), np.cov(where.T, bias=True)

    def predict(self, obs):
        return Prediction(self.where, self.spread)

