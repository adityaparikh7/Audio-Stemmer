import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))

from vc_dsp import clean_f0, find_split_points, join_chunks, match_loudness


def semitones(a, b):
    return 12 * np.abs(np.log2(a / b))


def vibrato_note(n_frames, hz=220.0):
    """A held note at 100 frames/s with a 6 Hz, +-0.5 semitone vibrato."""
    return hz * 2 ** (0.5 / 12 * np.sin(2 * np.pi * 6 * np.arange(n_frames) / 100))


def test_clean_f0_leaves_a_clean_melody_untouched():
    # Two notes an octave apart, a consonant between them, then silence
    f0 = np.concatenate([vibrato_note(80, 220), np.zeros(8), vibrato_note(80, 440), np.zeros(50)])
    np.testing.assert_allclose(clean_f0(f0), f0)


def test_clean_f0_folds_octave_errors_and_keeps_the_vibrato():
    truth = vibrato_note(200)
    f0 = truth.copy()
    f0[60:65] *= 2
    f0[120:124] /= 2
    assert semitones(clean_f0(f0), truth).max() < 0.01


def test_clean_f0_interpolates_other_spikes():
    truth = vibrato_note(200)
    f0 = truth.copy()
    f0[100:103] = 700.0
    assert semitones(clean_f0(f0), truth).max() < 1.0


def test_clean_f0_keeps_a_real_leap():
    f0 = np.concatenate([np.full(50, 220.0), np.full(50, 440.0), np.full(50, 220.0)])
    np.testing.assert_allclose(clean_f0(f0), f0)


def test_clean_f0_bridges_short_dropouts_only():
    f0 = np.full(200, 220.0)
    f0[50:53] = 0    # 30 ms dropout inside the note
    f0[120:130] = 0  # 100 ms: an unvoiced consonant
    cleaned = clean_f0(f0)
    np.testing.assert_allclose(cleaned[50:53], 220.0)
    assert not cleaned[120:130].any()


def test_clean_f0_does_not_bridge_between_different_notes():
    f0 = np.concatenate([np.full(50, 220.0), np.zeros(2), np.full(50, 330.0)])
    assert not clean_f0(f0)[50:52].any()


def test_clean_f0_drops_voiced_blips():
    f0 = np.zeros(200)
    f0[40:42] = 300.0
    f0[100:160] = 220.0
    cleaned = clean_f0(f0)
    assert not cleaned[:100].any()
    np.testing.assert_allclose(cleaned[100:160], 220.0)


def test_clean_f0_treats_nan_as_unvoiced():
    f0 = np.full(100, 220.0)
    f0[40:60] = np.nan
    cleaned = clean_f0(f0)
    assert not cleaned[40:60].any()
    assert np.isfinite(cleaned).all()


def test_find_split_points_lands_in_the_pause():
    sr = 16000
    audio = np.sin(2 * np.pi * 220 * np.arange(100 * sr) / sr)
    audio[41 * sr:int(41.4 * sr)] = 0  # the only pause within reach of the 38 s mark
    points = find_split_points(audio, 38 * sr, 6 * sr, sr // 10)
    assert len(points) == 2
    assert 41 * sr < points[0] < 41.4 * sr


def test_find_split_points_leaves_a_usable_last_chunk():
    sr = 16000
    audio = np.random.default_rng(0).standard_normal(45 * sr)
    assert find_split_points(audio, 38 * sr, 6 * sr, sr // 10) == []


def test_join_chunks_keeps_length_and_level():
    rng = np.random.default_rng(0)
    half = 400
    chunks = [rng.standard_normal(n).astype(np.float32) for n in (5000 + half, 6000 + 2 * half, 4000 + half)]
    joined = join_chunks(chunks, half)
    assert len(joined) == 15000
    # Untouched outside the seams
    np.testing.assert_array_equal(joined[:5000 - half], chunks[0][:5000 - half])
    np.testing.assert_array_equal(joined[-(4000 - half):], chunks[2][-(4000 - half):])
    # Unrelated signals keep their power through an equal-power fade
    seam = joined[5000 - half:5000 + half]
    assert 0.8 < seam.std() < 1.2


def test_join_chunks_single_chunk():
    chunk = np.arange(10, dtype=np.float32)
    np.testing.assert_array_equal(join_chunks([chunk], 400), chunk)


def test_match_loudness_follows_the_reference_contour():
    ref_sr, out_sr = 16000, 40000
    t_ref = np.arange(4 * ref_sr) / ref_sr
    t_out = np.arange(4 * out_sr) / out_sr
    # Reference swells at 2 Hz and stops half-way; the converted voice is flat and never stops
    reference = np.sin(2 * np.pi * 200 * t_ref) * (0.5 + 0.4 * np.sin(2 * np.pi * 2 * t_ref)) * (t_ref < 2)
    converted = (0.3 * np.sin(2 * np.pi * 300 * t_out)).astype(np.float32)

    def envelope(x, sr):
        frame = sr // 20
        return np.sqrt(np.mean(x[:len(x) // frame * frame].reshape(-1, frame) ** 2, axis=1))

    matched = match_loudness(reference, ref_sr, converted, out_sr, rate=0)
    assert len(matched) == len(converted)
    assert np.corrcoef(envelope(matched, out_sr)[:38], envelope(reference, ref_sr)[:38])[0, 1] > 0.98
    assert np.abs(matched[int(2.2 * out_sr):]).max() < 1e-3

    np.testing.assert_allclose(match_loudness(reference, ref_sr, converted, out_sr, rate=1), converted, rtol=1e-6)


def test_match_loudness_caps_the_boost_where_the_voice_drops_out():
    sr = 16000
    t = np.arange(4 * sr) / sr
    reference = 0.5 * np.sin(2 * np.pi * 200 * t)
    converted = 0.5 * np.sin(2 * np.pi * 300 * t)
    converted[2 * sr:int(2.3 * sr)] *= 1e-4  # the model fell silent for 300 ms
    matched = match_loudness(reference, sr, converted.astype(np.float32), sr, rate=0)
    assert np.isfinite(matched).all()
    assert np.abs(matched[int(2.1 * sr):int(2.2 * sr)]).max() < 0.5 * 1e-4 * 10 ** (12 / 20) * 1.5
