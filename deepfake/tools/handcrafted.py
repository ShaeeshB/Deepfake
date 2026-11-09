"""Cheap forensic statistics from the normalised frames: temporal consistency and frequency."""
import cv2
import numpy as np


def temporal_stats(frames: np.ndarray) -> np.ndarray:
    g = [cv2.resize(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), (128, 128)) for f in frames]
    mag, resid, flick, jerk, prev = [], [], [], [], None
    yy, xx = np.mgrid[0:128, 0:128].astype(np.float32)
    for a, b in zip(g[:-1], g[1:]):
        fl = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        m = np.linalg.norm(fl, axis=2)
        warped = cv2.remap(b, xx + fl[..., 0], yy + fl[..., 1], cv2.INTER_LINEAR)
        mag.append((m.mean(), m.std())); resid.append(np.abs(warped.astype(np.float32) - a).mean())
        flick.append(np.abs(b.astype(np.float32) - a).mean())
        if prev is not None:
            jerk.append(np.linalg.norm(fl - prev, axis=2).mean())
        prev = fl
    mag = np.array(mag)
    return np.array([mag[:, 0].mean(), mag[:, 0].std(), mag[:, 1].mean(), np.mean(resid), np.std(resid),
                     np.mean(flick), np.std(flick), np.mean(jerk), np.max(resid), np.max(flick)], np.float32)


def frequency_stats(frames: np.ndarray, bins: int = 48) -> np.ndarray:
    yy, xx = np.indices((SIZE := frames.shape[1],) * 2)
    r = np.hypot(yy - SIZE // 2, xx - SIZE // 2).astype(int)
    keep = r < bins
    acc = np.zeros(bins)
    cnt = np.bincount(r[keep], minlength=bins)
    for f in frames[::2]:
        g = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).astype(np.float32)
        p = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(g - g.mean()))) ** 2)
        acc += np.bincount(r[keep], weights=p[keep], minlength=bins) / np.maximum(cnt, 1)
    spec = acc / len(frames[::2])
    d = cv2.dct(cv2.cvtColor(frames[0], cv2.COLOR_RGB2GRAY).astype(np.float32))
    hf = np.abs(d[SIZE // 2:, SIZE // 2:]).sum() / (np.abs(d).sum() + 1e-6)
    return np.concatenate([spec - spec[0], [hf]]).astype(np.float32)
