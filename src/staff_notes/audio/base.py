from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path

import sounddevice as sd
import soundfile as sf

class RecorderInterface:

    def __init__(self, fs: int = 16000, output_dir: Path | str = "."):
        self._fs = fs
        self._output_dir = Path(output_dir).expanduser()

    def rec_mic(self) -> Path:
        audio = sd.rec(int(5 * self._fs), samplerate=self._fs, channels=1, dtype="float32")
        sd.wait()
        
        self._output_dir.mkdir(parents=True, exist_ok=True)
        path = self._output_dir / f"host_record_{datetime.now():%Y-%m-%d_%H-%M-%S}.wav"
        sf.write(path, audio, self._fs)
        
        return path

    @abstractmethod
    def rec_os_sound(self):
        pass