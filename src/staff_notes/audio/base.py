from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path

import sounddevice as sd  # pyright: ignore[reportMissingTypeStubs]
import soundfile as sf  # pyright: ignore[reportMissingTypeStubs]


class RecorderInterface(ABC):
    def __init__(self, fs: int = 16000, output_dir: Path | str = ".") -> None:
        self._fs: int = fs
        self._output_dir: Path = Path(output_dir).expanduser()

    def rec_mic(self) -> Path:
        audio = sd.rec(int(5 * self._fs), samplerate=self._fs, channels=1, dtype="float32") # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]
        sd.wait() # pyright: ignore[reportUnusedCallResult]

        self._output_dir.mkdir(parents=True, exist_ok=True)
        path: Path = self._output_dir / f"host_record_{datetime.now():%Y-%m-%d_%H-%M-%S}.wav"
        sf.write(file=path, data=audio, samplerate=self._fs)

        return path

    @abstractmethod
    def rec_os_sound(self) -> None:
        pass
