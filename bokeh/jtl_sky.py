"""Stabilize Vivid's local colour displacement on smooth blue surfaces."""

import cv2
import numpy as np

from .plates import ramp


PROXY_EDGE = 960
LUMA = np.array([.2126, .7152, .0722], dtype='f')


def _blur(image, sigma):
    return cv2.GaussianBlur(image, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)


def _confidence(base, luma, protected):
    # Reject textured regions and narrow silhouettes as donors and receivers.
    fine = np.max(np.abs(base - _blur(base, 1.4)), axis=2)
    structure = np.max(np.abs(base - _blur(base, 5.)), axis=2)
    smooth = 1 - ramp(np.maximum(structure, _blur(fine, 2.)), .5, 2.5)
    blue = (base[..., 2] - base[..., 0]) / np.maximum(luma, 20.)
    confidence = smooth * ramp(blue, .10, .22)
    if protected is not None:
        confidence[protected] = 0
    return confidence


def correction(base, graded, protected, strength):
    """Fit the predicted grade to measured luma on nearby smooth blue pixels."""
    luma = base @ LUMA
    confidence = _confidence(base, luma, protected)
    if not confidence.any():
        return None

    sigma = 24 * max(base.shape[:2]) / PROXY_EDGE
    weight = _blur(confidence, sigma)
    support = np.maximum(weight, 1.e-6)

    def mean(values):
        if values.ndim == 2:
            return _blur(values * confidence, sigma) / support
        return _blur(values * confidence[..., None], sigma) / support[..., None]

    displacement = graded - base
    light = mean(luma)
    variance = np.maximum(mean(luma * luma) - light * light, 0)
    color = mean(displacement)
    covariance = mean(displacement * luma[..., None]) - color * light[..., None]
    slope = covariance / (variance[..., None] + 6)
    fitted = color + slope * (luma - light)[..., None]
    # At full strength the estimate can change at most two 8-bit code levels.
    limit = 2 * strength / 100
    mask = confidence * ramp(weight, .20, .60)
    return np.clip(fitted - displacement, -limit, limit) * mask[..., None]


def _base_codes(engine, scene, missing):
    base, transfer = scene.display_range()
    protected = None if transfer is None else transfer < 1
    if missing is not None:
        lost = missing != 0
        protected = lost if protected is None else (protected | lost)
    return engine.encode(base) * 255, protected


def _apply(codes, delta):
    # Add the correction in 16-bit units. The original detail is retained.
    np.clip(codes.astype('f') + delta * 257, 0, 65535, out=delta)
    codes[:] = np.rint(delta)


def stabilize(engine, frame, dest, missing, strength, cancelled):
    """Estimate at preview scale and protect contours again at export scale."""
    h, w = dest.shape[:2]
    small = engine.fit_edge(frame.rgb, PROXY_EDGE)
    sh, sw = small.shape[:2]
    same_size = (sh, sw) == (h, w)
    low_missing = missing
    if missing is not None and not same_size:
        low_missing = cv2.resize(missing, (sw, sh), interpolation=cv2.INTER_AREA)
    base, protected = _base_codes(engine, engine.pipeline.Scene(small, frame.bend), low_missing)
    graded = dest if same_size else cv2.resize(dest, (sw, sh), interpolation=cv2.INTER_AREA)
    delta = correction(base, graded.astype('f') / 257, protected, strength)
    if delta is None:
        return
    engine.edge_sampling.check(cancelled)
    if same_size:
        _apply(dest, delta)
        return

    xs = (np.arange(w, dtype='f') + .5) * (sw / w) - .5
    for top in range(0, h, 128):
        engine.edge_sampling.check(cancelled)
        bottom = min(h, top + 128)
        first = max(0, top * sh // h - 1)
        last = min(sh, bottom * sh // h + 2)
        if not delta[first:last].any():
            continue
        start, end = max(0, top - 32), min(h, bottom + 32)
        region = slice(start, end)
        base, protected = _base_codes(
            engine, frame.crop(region), None if missing is None else missing[region])
        valid = _confidence(base, base @ LUMA, protected)[top-start:bottom-start]
        ys = (np.arange(top, bottom, dtype='f') + .5) * (sh / h) - .5
        xx, yy = np.meshgrid(xs, ys)
        line = cv2.remap(delta, xx, yy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        _apply(dest[top:bottom], line * valid[..., None])
