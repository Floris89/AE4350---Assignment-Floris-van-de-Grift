from scipy.spatial import cKDTree
import numpy as np

class FastLocalInterpolator:
    def __init__(self, known_points, known_values, k=9, fill_value=np.nan):
        self.kdtree = cKDTree(known_points)
        self.values = known_values
        self.k = k
        self.fill_value = fill_value

    def __call__(self, query_points):
        dists, idxs = self.kdtree.query(query_points, k=self.k)
        with np.errstate(divide='ignore'):
            weights = 1 / dists
        weights[dists == 0] = 1e12  # Large weight if a point is exactly known
        weights /= weights.sum(axis=1, keepdims=True)
        interpolated = np.sum(self.values[idxs] * weights, axis=1)

        # Compute the uncertainty of the interpolation.
        mean_dist = np.mean(dists, axis=1)
        uncertainty = np.max(dists) / mean_dist - 1
        return interpolated, uncertainty
