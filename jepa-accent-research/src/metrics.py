import numpy as np
from scipy.spatial.distance import cdist


def conversion(mapped, original, reference, probe, target, paired=True):
    distances = cdist(mapped, reference)
    energy = (
        2 * distances.mean()
        - cdist(mapped, mapped).mean()
        - cdist(reference, reference).mean()
    )
    result = dict(
        target_rate=np.mean(probe.predict(mapped) == target),
        energy=energy,
        displacement=np.sqrt(np.mean((mapped - original) ** 2)),
    )
    if paired:
        result.update(
            paired_rmse=np.sqrt(np.mean((mapped - reference) ** 2)),
            retrieval=np.mean(distances.argmin(1) == np.arange(len(reference))),
        )
    return result
