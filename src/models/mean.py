import numpy as np
from .base import PredictionModel


class MeanPosition(PredictionModel):
    """Ignores the images and answers the average training position. The floor any real model must beat."""

    def fit(self, observations):
        self.where = np.mean([o.truth(t).position for o in observations for t in o.times()], axis=0)

    def predict(self, obs):
        return self.where

