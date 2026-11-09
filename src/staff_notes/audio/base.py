import threading
from abc import ABC, abstractmethod
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import sounddevice as sd  # pyright: ignore[reportMissingTypeStubs]
import soundfile as sf  # pyright: ignore[reportMissingTypeStubs]


class RecorderInterface(ABC):
    def __init__(
        self,
        fs: int = 16000,
        output_dir: Path | str = ".",
        block_size: int = 1024,
    ) -> None:
        self._fs: int = fs
        self._output_dir: Path = Path(output_dir).expanduser()
        self._block_size: int = block_size

    def _output_path(self, prefix: str, stamp: datetime) -> Path:
        self._output_dir.mkdir(parents=True, exist_ok=True)
        return self._output_dir / f"{prefix}_{stamp:%Y-%m-%d_%H-%M-%S}.wav"

    def rec_mic(self, stop: threading.Event, stamp: datetime | None = None) -> Path:
        """Grava o microfone (mono) até `stop` ser acionado."""
        path = self._output_path("host_record", stamp or datetime.now())

        with (
            sd.InputStream(
                samplerate=self._fs,
                channels=1,
                dtype="float32",
                blocksize=self._block_size,
            ) as stream,
            sf.SoundFile(path, mode="w", samplerate=self._fs, channels=1, subtype="PCM_16") as file,
        ):
            while not stop.is_set():
                data, _ = stream.read(self._block_size)  # pyright: ignore[reportUnknownMemberType]
                file.write(data)

        return path

    @abstractmethod
    def rec_sys(self, stop: threading.Event, stamp: datetime | None = None) -> Path:
        """Grava o som do sistema (mono) até `stop` ser acionado."""

    def rec_all(self, duration: float | None = None) -> tuple[Path, Path]:
        """Grava microfone e som do sistema ao mesmo tempo.

        Bloqueia por `duration` segundos, ou até Ctrl+C se for None.
        Retorna (arquivo do microfone, arquivo do sistema); os dois compartilham o timestamp.
        """
        stop = threading.Event()
        stamp = datetime.now()
        paths: dict[str, Path] = {}
        errors: list[Exception] = []

        def run(name: str, record: Callable[[threading.Event, datetime], Path]) -> None:
            try:
                paths[name] = record(stop, stamp)
            except Exception as exc:  # noqa: BLE001 | repassada para a thread principal
                errors.append(exc)
                stop.set()  # se um lado falhar, encerra o outro

        threads = [
            threading.Thread(target=run, args=("mic", self.rec_mic), name="rec-mic"),
            threading.Thread(target=run, args=("sys", self.rec_sys), name="rec-sys"),
        ]
        for thread in threads:
            thread.start()

        try:
            _ = stop.wait(duration)
        except KeyboardInterrupt:
            pass
        finally:
            stop.set()
            for thread in threads:
                thread.join()

        if errors:
            raise ExceptionGroup("falha na gravação", errors)

        return paths["mic"], paths["sys"]
