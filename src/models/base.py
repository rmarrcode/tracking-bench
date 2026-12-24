from abc import ABC, abstractmethod


class PredictionModel(ABC):
    """Predicts the bird's 3D world position from observations. Strategies inherit from this."""

    def __init__(self):
        self.train = True  # False once fitted; train_and_evaluate sets it

    def fit(self, observations):
        """Learn from Observation objects: loop over o.times(), reading o.obs(t) and o.truth(t)."""

    def reset(self):
        """Forget the previous flight. Called before each new one."""

    @abstractmethod
    def predict(self, obs):
        """obs: {sensor: Frame or None}, given in time order. Returns [x, y, z] metres, or None if unknown."""

