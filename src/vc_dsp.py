"""
Signal-level helpers for the RVC inference pipeline: pitch-curve repair, chunk
splitting and joining, and loudness matching. NumPy/SciPy only.
"""

import numpy as np
from scipy.ndimage import median_filter


def _runs(mask):
    """Start and stop indices of the True runs in a boolean array."""
    edges = np.flatnonzero(np.diff(np.concatenate(([False], mask, [False])).astype(np.int8)))
    return edges[::2], edges[1::2]


def clean_f0(f0, frame_rate=100, spike_ms=70, spike_semitones=6.0, gap_ms=30, gap_semitones=3.0, island_ms=30):
    """
    Repair the pitch-tracker errors that the vocoder renders as glitches. Unvoiced frames are 0.

    - A run of up to spike_ms that sits more than spike_semitones from the pitch around it is a
      tracking error, not a sung note. Octave errors are folded back, which keeps the vibrato
      underneath them; anything else is interpolated from its neighbours.
    - Voicing dropouts of up to gap_ms inside a held note are bridged, so the voice doesn't flip
      to noise and back.
    - Voiced blips of up to island_ms, left in breaths and consonants, are dropped.

    Everything longer is left alone, so real leaps, slides and vibrato pass through unchanged.
    """
    f0 = np.nan_to_num(np.asarray(f0, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    voiced = np.flatnonzero(f0 > 0)
    if len(voiced) == 0:
        return f0

    log_f0 = np.log2(f0[voiced])
    half = max(1, round(spike_ms * frame_rate / 1000))
    limit = spike_semitones / 12

    def deviation():
        # A median over 2 * half + 1 frames follows note changes but ignores runs of up to `half` frames
        return log_f0 - median_filter(log_f0, size=2 * half + 1, mode='nearest')

    # Octave errors first: once folded back they no longer skew the median for the frames next to them
    off = deviation()
    octaves = np.round(off)
    fold = (np.abs(off) > limit) & (octaves != 0) & (np.abs(off - octaves) < 1.5 / 12)
    log_f0[fold] -= octaves[fold]
    bad = np.abs(deviation()) > limit
    if bad.any() and not bad.all():
        log_f0[bad] = np.interp(voiced[bad], voiced[~bad], log_f0[~bad])
    f0[voiced] = 2.0 ** log_f0

    max_gap = round(gap_ms * frame_rate / 1000)
    for start, stop in zip(*_runs(f0 <= 0)):
        if start == 0 or stop == len(f0) or stop - start > max_gap:
            continue
        ends = np.log2([f0[start - 1], f0[stop]])
        if abs(ends[1] - ends[0]) <= gap_semitones / 12:
            f0[start:stop] = 2.0 ** np.interp(np.arange(start, stop), [start - 1, stop], ends)

    max_island = round(island_ms * frame_rate / 1000)
    for start, stop in zip(*_runs(f0 > 0)):
        if stop - start <= max_island:
            f0[start:stop] = 0

    return f0


def find_split_points(audio, step, search, smooth):
    """
    Offsets at which to cut audio into chunks of about `step` samples. Each cut is moved, within
    `search` samples of its nominal position, to where the mean power over `smooth` samples is
    lowest, so that seams fall in the pauses between phrases instead of inside a held note.
    """
    power = np.concatenate(([0.0], np.cumsum(np.square(audio, dtype=np.float64))))
    half = smooth // 2
    points = []
    # Stop early enough that the last chunk is at least `search` long
    for t in range(step, len(audio) - 2 * search, step):
        candidates = np.arange(max(t - search, 0), t + search)
        lo = np.maximum(candidates - half, 0)
        hi = np.minimum(candidates + half, len(audio))
        points.append(int(candidates[np.argmin((power[hi] - power[lo]) / (hi - lo))]))
    return points


def join_chunks(chunks, half_overlap):
    """
    Join consecutive chunks that were each rendered with `half_overlap` extra samples past every
    interior seam, crossfading the 2 * half_overlap samples the neighbours share.

    The fade is equal-power: two renders of the same passage have unrelated phase (the vocoder's
    sine source restarts in every chunk), so a linear fade would dip in level mid-way.
    """
    if len(chunks) == 1:
        return chunks[0]

    n = 2 * half_overlap
    theta = (np.arange(n) + 0.5) / n * (np.pi / 2)
    fade_in, fade_out = np.sin(theta), np.cos(theta)

    out = np.zeros(sum(len(c) for c in chunks) - n * (len(chunks) - 1), dtype=np.float32)
    pos = 0
    for i, chunk in enumerate(chunks):
        chunk = chunk.astype(np.float32)
        if i > 0:
            chunk[:n] *= fade_in
        if i < len(chunks) - 1:
            chunk[-n:] *= fade_out
        out[pos:pos + len(chunk)] += chunk
        pos += len(chunk) - n
    return out


def _frame_rms(x, sr, centers, window_s):
    """RMS of x in a window of window_s seconds around each of the given times (seconds)."""
    power = np.concatenate(([0.0], np.cumsum(np.square(x, dtype=np.float64))))
    half = max(1, int(window_s * sr / 2))
    mid = np.round(centers * sr).astype(np.int64)
    lo = np.clip(mid - half, 0, len(x))
    hi = np.clip(mid + half, 0, len(x))
    return np.sqrt(np.maximum(power[hi] - power[lo], 0) / np.maximum(hi - lo, 1))


def match_loudness(reference, reference_sr, audio, audio_sr, rate, window_s=0.1, hop_s=0.025, max_boost_db=12.0):
    """
    Shape the loudness of `audio` towards the loudness contour of `reference`, which covers the
    same span of time. rate=0 follows the reference completely, rate=1 leaves audio as it is.

    The contour is tracked in 100 ms windows, short enough to carry accents, swells and the
    silence between phrases across from the reference. No frame is boosted more than
    max_boost_db above the typical gain, so a spot where the converted voice drops out is not
    turned into a burst of amplified noise.
    """
    centers = np.arange(int(np.ceil(len(audio) / audio_sr / hop_s)) + 1) * hop_s
    reference_rms = _frame_rms(reference, reference_sr, centers, window_s)
    audio_rms = _frame_rms(audio, audio_sr, centers, window_s)

    gain = (reference_rms / np.maximum(audio_rms, 1e-6)) ** (1 - rate)
    sung = reference_rms > 0.05 * reference_rms.max()
    if sung.any():
        gain = np.minimum(gain, np.median(gain[sung]) * 10 ** (max_boost_db / 20))

    gain = np.interp(np.arange(len(audio)) / audio_sr, centers, gain)
    return (audio * gain).astype(np.float32)
