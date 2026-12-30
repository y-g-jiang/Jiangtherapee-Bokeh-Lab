"""Estimate the sensor-noise curve consumed by JRDN-CNN from one Bayer frame."""
import numpy as np


def _measure(mosaic, tile):
    """Measure variance on each Bayer phase so CFA colour edges cannot leak in."""
    measurements = []
    for y, x in np.ndindex(2, 2):
        phase = mosaic[y::2, x::2]
        rows, cols = np.array(phase.shape) // tile
        for first in range(0, rows, 8):
            count = min(8, rows - first)
            band = phase[first * tile:(first + count) * tile, :cols * tile]
            patches = band.reshape(count, tile, cols, tile).transpose(0, 2, 1, 3)
            patches = patches.reshape(-1, tile, tile)
            valid = ((np.mean(patches >= .97, axis=(1, 2)) <= .01)
                     & np.isfinite(patches).all(axis=(1, 2)))
            patches = patches[valid]
            if not patches.size:
                continue

            # A normalized diagonal Haar detail cancels a local intensity ramp
            # and preserves the variance of independent sensor noise.
            a, b = patches[:, ::2, ::2], patches[:, ::2, 1::2]
            c, d = patches[:, 1::2, ::2], patches[:, 1::2, 1::2]
            detail = ((a - b - c + d) * .5).reshape(len(patches), -1)
            deviation = np.abs(detail - np.median(detail, axis=1, keepdims=True))
            sigma = np.median(deviation, axis=1) / .67448975
            # Near the ADC floor the MAD can quantize to zero. The central
            # absolute-deviation percentile still resolves a single code step.
            quantized = sigma == 0
            if np.any(quantized):
                sigma[quantized] = np.quantile(deviation[quantized], .75, axis=1) / 1.15034938

            pooled = patches.reshape(-1, tile // 4, 4, tile // 4, 4).mean(axis=(2, 4))
            level = np.median(pooled, axis=(1, 2)).clip(0)
            texture = sum(np.median(np.abs(np.diff(pooled, axis=axis)), axis=(1, 2))
                          for axis in (1, 2))
            measurements.append(np.column_stack((level, sigma ** 2, texture)))
    if not measurements:
        raise ValueError('原片没有足够的未截白像素用于盲估计噪声。')
    return np.concatenate(measurements)


def _fit(level, variance):
    """Constrained robust fit of shot and read noise in normalized RAW units."""
    if len(level) < 3 or np.ptp(level) < .008:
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
    tile = min(32, min(mosaic.shape) // 8 * 4)
    observations = _measure(mosaic, tile)
    edges = np.r_[0., np.geomspace(.0005, 1., 28)]
    bucket = np.searchsorted(edges[1:], observations[:, 0], side='right')
    points = []
    for index in np.unique(bucket):
        samples = observations[bucket == index]
        if len(samples) < 8:
            continue
        smooth = samples[np.argsort(samples[:, 2])[:max(8, len(samples) // 3)]]
        points.append((np.median(smooth[:, 0]), np.quantile(smooth[:, 1], .35)))
    if not points:
        smooth = observations[np.argsort(observations[:, 2])[:max(1, len(observations) // 3)]]
        points.append(tuple(np.median(smooth[:, :2], axis=0)))
    level, variance = np.asarray(points).T
    shot, read = _fit(level, variance)
    prior = np.asarray([shot, read, 0.], dtype=np.float32)
    record = dict(method='blind same-phase Bayer Haar MAD', shot=shot, read_variance=read,
                  tiles=len(observations), bins=len(points), observed_levels=[float(level.min()), float(level.max())])
    return prior, record
