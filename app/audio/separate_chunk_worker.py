"""
Standalone worker: runs Demucs separation on ONE audio chunk in its own
throwaway process.

Why this exists: Demucs/PyTorch's CPU memory does not fully release
between repeated in-process calls (confirmed via Render's own memory
graph - a jagged step-wise climb across chunks that never returns to
baseline, eventually crossing the server's 2GB limit on a long clip,
even with the audio itself correctly bounded to small per-chunk pieces).
Running each chunk in its own process means the OS fully reclaims
everything (model weights, PyTorch/MKL allocator pools, all of it) the
moment that process exits, so nothing accumulates across chunks.

Invoked as: python -m app.audio.separate_chunk_worker <input_wav> <output_wav>
Reads a mono WAV at the model's native sample rate, writes a mono WAV of
the separated melody (vocals+other) at that same rate.
"""

import sys


def main() -> int:
    input_path, output_path = sys.argv[1], sys.argv[2]

    import numpy as np
    import soundfile as sf
    import torch
    from demucs.api import Separator

    torch.set_num_threads(1)

    y, _sr = sf.read(input_path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)

    # No segment= override - htdemucs's own native segment must be used
    # as-is, or its forward pass's .view() reshape breaks (confirmed in
    # production logs). split=True (the default) handles chunk-internal
    # framing/padding correctly on its own.
    separator = Separator(model="htdemucs", jobs=0, shifts=1)
    stereo = np.stack([y, y])
    wav_tensor = torch.from_numpy(stereo).float()
    with torch.inference_mode():
        _origin, separated = separator.separate_tensor(wav_tensor)

    melody = (separated["vocals"] + separated["other"]).mean(dim=0).numpy()
    sf.write(output_path, melody, separator.samplerate)
    return 0


if __name__ == "__main__":
    sys.exit(main())
