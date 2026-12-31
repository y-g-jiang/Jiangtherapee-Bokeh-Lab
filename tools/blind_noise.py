"""Estimate the sensor-noise curve consumed by JRDN-CNN from one Bayer frame."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def _measure(mosaic):
    """Measure disjoint frequency bands on 4x4 blocks of a single CFA phase."""
    k = np.arange(4)
    basis = np.cos(np.pi / 4 * (k + .5) * k[:, None]) / np.sqrt(2)
    basis[0] = .5
    # Orthonormal 2D DCT. The DC term gives the local level. Reserve (2,3),
    # (3,2), (3,3) for noise and use the other 12 AC terms to rank texture.
    transform = np.kron(basis, basis).T.astype(np.float32)
    high = np.indices((4, 4)).sum(axis=0).ravel() >= 5
    transform = transform[:, np.argsort(high, kind='stable')]
    step = max(2, int(np.ceil(np.sqrt(mosaic.size / 300_000))))
    measurements = []
    for y, x in np.ndindex(2, 2):
        phase = mosaic[y::2, x::2]
        view = sliding_window_view(phase, (4, 4))[::step, ::step]
        for first in range(0, len(view), 48):
            patches = view[first:first + 48].reshape(-1, 16)
            patches = patches[(patches.max(axis=1) < .97) & np.isfinite(patches).all(axis=1)]
            if not patches.size:
                continue
            coeff = patches @ transform
            power = coeff[:, 1:] ** 2
            level = coeff[:, 0] / 4
            texture = power[:, :12].mean(axis=1)
            noise = power[:, 12:].mean(axis=1)
            measurements.append(np.column_stack((level, noise, texture, np.ptp(patches, axis=1))))
    if not measurements:
        raise ValueError('原片没有足够的未截白像素用于盲估计噪声。')
    return np.concatenate(measurements)


def _point(samples):
    """Estimate variance in a brightness bin, retaining signed shadow samples."""
    span = samples[:, 3]
    if np.mean(span == 0) >= .01:
        # Coarse quantization can leave many blocks entirely uniform. Selecting
        # only the smoothest ones would discard the occasional one-code change.
        if not span.any():
            return max(0., samples[:, 0].mean()), 0., 0.
        step = np.min(span[span > 0])
        flat = samples[span <= 2.01 * step]
        variance = np.mean((3 * flat[:, 1] + 12 * flat[:, 2]) / 15)
        return max(0., flat[:, 0].mean()), variance, 0.

    ranked = samples[np.argsort(samples[:, 2])]
    limit = max(32, len(ranked) // 4)
    smooth = ranked[:limit]
    # With independent Gaussian noise, mean power in three orthogonal modes
    # divided by variance follows chi-square(3)/3. Use its median to set the
    # texture gate and its 99th percentile to bound outliers in the mean.
    scale = np.median(smooth[:, 1]) / .78865796
    for _ in range(2):
        count = np.searchsorted(ranked[:, 2], 1.2 * scale)
        smooth = ranked[:max(32, min(count, limit))]
        scale = np.median(smooth[:, 1]) / .78865796
    # E[min(X, q99)] = 0.99286105 for X ~ chi-square(3)/3.
    variance = np.minimum(smooth[:, 1], 3.78162224 * scale).mean() / .99286105
    texture = np.median(smooth[:, 2]) / max(variance, 1e-15)
    return max(0., smooth[:, 0].mean()), variance, texture


def _fit(level, variance):
    """Constrained robust fit of shot and read noise in normalized RAW units."""
    # A 16-sample block mean has standard deviation sigma/4. Do not fit a
    # slope from apparent brightness changes comparable to read noise alone.
    spread_floor = max(.25 * level.mean(), 1.25 * np.sqrt(np.median(variance)))
    if len(level) < 3 or np.ptp(level) <= spread_floor:
        return 0., float(np.median(variance))
    design = np.column_stack((level, np.ones_like(level)))
    error_scale = np.maximum(variance, max(float(np.median(variance)) * .10, 1e-12))
    weight = 1 / error_scale ** 2
    for _ in range(5):
        root = np.sqrt(weight)
        fit, *_ = np.linalg.lstsq(design * root[:, None], variance * root, rcond=None)
        origin_fit = max(float(np.dot(weight * level, variance) / np.dot(weight, level ** 2)), 0.)
        intercept_fit = float(np.average(variance, weights=weight))
        candidates = [(origin_fit, 0.), (0., intercept_fit)]
        if np.all(fit >= 0):
            candidates.append(tuple(fit))
        shot, read = min(candidates, key=lambda pair: np.dot(weight, (design @ pair - variance) ** 2))
        error = np.abs(shot * level + read - variance) / error_scale
        weight = 1 / (error_scale ** 2 * np.maximum(1, error / .25))
    return float(shot), float(read)


def estimate(mosaic):
    """Return JRDN's (shot, read, quadratic) coefficients and the observed support."""
    if mosaic.ndim != 2 or min(mosaic.shape) < 16:
        raise ValueError('Bayer 原片尺寸不足，无法盲估计噪声。')
    observations = _measure(mosaic)
    observations = observations[np.argsort(observations[:, 0])]
    # Merge sparse adjacent brightness bins. A dark exposure may still span
    # several stops, so judge support relative to the observed signal.
    edges = np.geomspace(.000125, 1., 32)
    minimum = min(512, max(64, len(observations) // 40))
    points = []
    start = 0
    for end in np.searchsorted(observations[:, 0], edges):
        if end - start < minimum:
            continue
        points.append(_point(observations[start:end]))
        start = end
    if not points:
        points.append(_point(observations))
    level, variance, texture = np.asarray(points, dtype=np.float64).T
    usable = (texture < 4) & (variance > 0)
    if usable.sum() >= 3:
        level, variance = level[usable], variance[usable]
    shot, read = _fit(level, variance)
    prior = np.asarray([shot, read, 0.], dtype=np.float32)
    record = dict(method='blind same-phase Bayer DCT', shot=shot, read_variance=read,
                  tiles=len(observations), bins=len(level), observed_levels=[float(level.min()), float(level.max())])
    return prior, record
