"""Audio-specific training augmentation (no SpecAugment)."""
import numpy as np


def random_time_shift(spectrogram, max_shift, training, rng=np.random):
    """Circularly shift a (frequency, time) spectrogram during training only.

    This breaks exact memorisation of fixed training spectrograms while preserving
    all spectral content. Evaluation and max_shift=0 are exact identity paths.
    """
    if not training or int(max_shift) <= 0:
        return spectrogram
    m = int(max_shift)
    shift = int(rng.randint(-m, m + 1))
    return np.roll(spectrogram, shift, axis=1)
