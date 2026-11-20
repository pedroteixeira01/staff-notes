"""Regenerate the audio fixtures.

Run from the project root: ``uv run python tests/fixtures/make_fixtures.py``.
All files are 16 kHz PCM_16 WAVs, so they match what the recorder writes.
"""

from pathlib import Path

import numpy as np
import numpy.typing as npt
import soundfile as sf  # pyright: ignore[reportMissingTypeStubs]

FS = 16000
HERE = Path(__file__).parent


def tone(freq: float, seconds: float, amplitude: float = 0.5) -> npt.NDArray[np.int16]:
    t = np.arange(round(FS * seconds)) / FS
    return (amplitude * 32767 * np.sin(2 * np.pi * freq * t)).astype(np.int16)


def main() -> None:
    sf.write(HERE / "tone_mono_2s.wav", tone(440, 2.0), FS, subtype="PCM_16")
    sf.write(HERE / "tone_mono_0_3s.wav", tone(440, 0.3), FS, subtype="PCM_16")
    # Different frequency per channel, so a downmix really mixes two distinct signals.
    stereo = np.column_stack([tone(440, 1.0), tone(880, 1.0)])
    sf.write(HERE / "tone_stereo_1s.wav", stereo, FS, subtype="PCM_16")


if __name__ == "__main__":
    main()
