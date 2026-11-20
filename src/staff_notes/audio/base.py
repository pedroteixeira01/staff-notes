import logging
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable, Generator
from contextlib import AbstractContextManager, contextmanager
from datetime import datetime
from pathlib import Path

import numpy as np
import numpy.typing as npt
import sounddevice as sd  # pyright: ignore[reportMissingTypeStubs]
import soundfile as sf  # pyright: ignore[reportMissingTypeStubs]

logger = logging.getLogger(__name__)

_SFC_SET_UPDATE_HEADER_AUTO = 0x1061

AudioBlock = npt.NDArray[np.float32 | np.float64 | np.int32 | np.int16]
BlockReader = Callable[[], AudioBlock]


class RecorderInterface(ABC):
    FLUSH_SECONDS: float = 5.0
    MIN_KEEP_SECONDS: float = 1.0

    def __init__(
        self,
        fs: int = 16000,
        output_dir: Path | str = ".",
        block_size: int = 1024,
        mic_device: int | str | None = None,
    ) -> None:
        """Configure the recorder.

        Args:
            fs (int, optional): Sample rate in Hz used by both recordings. Defaults to 16000.
            output_dir (Path | str, optional): Directory where the WAV files are saved. It is
                created if missing. Defaults to ".".
            block_size (int, optional): Number of frames read per iteration. Defaults to 1024.
            mic_device (int | str | None, optional): Microphone device index or name. ``None``
                uses the system default. Defaults to None.

        Raises:
            ValueError: If ``fs`` is not greater than zero.
            ValueError: If ``block_size`` is not greater than zero.
        """
        if fs <= 0:
            raise ValueError(f"fs must be bigger than zero. Received {fs}.")
        if block_size <= 0:
            raise ValueError(f"block_size must be bigget than zero. Received {block_size}.")

        self._fs: int = fs
        self._output_dir: Path = Path(output_dir).expanduser()
        self._block_size: int = block_size
        self._mic_device: int | str | None = mic_device

    @contextmanager
    def _open_mic_source(self) -> Generator[BlockReader]:
        """Open the microphone and yield a function that reads one block.

        Yields:
            BlockReader: Function that returns one mono ``int16`` block of ``block_size`` frames.
        """
        with sd.InputStream(
            samplerate=self._fs,
            channels=1,
            dtype="int16",
            blocksize=self._block_size,
            device=self._mic_device,
        ) as stream:

            def read() -> AudioBlock:
                data, overflowed = stream.read(self._block_size)  # pyright: ignore[reportUnknownMemberType]
                if overflowed:
                    logger.warning("Mic overflow. Part of the sound will be lost.")
                return data

            yield read

    @abstractmethod
    def _open_sys_source(self) -> AbstractContextManager[BlockReader]:
        """Open the system sound capture (loopback) and yield a read function.

        Each platform implements its own, usually as a ``@contextmanager`` generator. The
        yielded function must return one mono block of ``block_size`` frames.

        Returns:
            AbstractContextManager[BlockReader]: Context manager that yields the block reader.
        """

    def _output_path(self, prefix: str, stamp: datetime) -> Path:
        """Build the output file path and make sure its directory exists.

        Args:
            prefix (str): File name prefix (e.g. ``host_record``).
            stamp (datetime): Timestamp appended to the file name.

        Returns:
            Path: ``<output_dir>/<prefix>_<YYYY-mm-dd_HH-MM-SS>.wav``.
        """
        self._output_dir.mkdir(parents=True, exist_ok=True)
        return self._output_dir / f"{prefix}_{stamp:%Y-%m-%d_%H-%M-%S}.wav"

    @staticmethod
    def _keep_header_updated(file: sf.SoundFile) -> None:
        """Make libsndfile rewrite the WAV header after every write.

        Without this, the header is only fixed on ``close()``, so a recording killed abruptly
        (kill -9, power loss) ends up with size 0 for strict readers (e.g. ``wave``).
        ``soundfile`` does not expose this command, so its internal attributes are used; if
        they change, recording goes on with the periodic ``flush()`` only.

        Args:
            file (sf.SoundFile): File opened in write mode.
        """
        try:
            sf._snd.sf_command(file._file, _SFC_SET_UPDATE_HEADER_AUTO, sf._ffi.NULL, 1)  # pyright: ignore[reportPrivateUsage, reportAny]
        except (AttributeError, TypeError):
            logger.debug("Could not enable automatic WAV header updates.")

    def _discard_if_short(self, path: Path) -> None:
        """Delete ``path`` if it is too short to be worth keeping, or unreadable.

        Args:
            path (Path): WAV file to check.
        """
        try:
            too_short = sf.info(path).duration < self.MIN_KEEP_SECONDS
        except RuntimeError:
            too_short = True
        if too_short:
            path.unlink(missing_ok=True)
            logger.warning("Recording too short, discarded: %s", path.name)

    def _record(
        self,
        prefix: str,
        source: AbstractContextManager[BlockReader],
        stop: threading.Event,
        stamp: datetime | None,
    ) -> Path:
        """Record blocks from ``source`` into a WAV file until ``stop`` is set.

        The source is opened before the file, so a failing device never leaves a file behind.
        If an error happens, recordings shorter than ``MIN_KEEP_SECONDS`` are deleted.

        Args:
            prefix (str): File name prefix.
            source (AbstractContextManager[BlockReader]): Context manager that yields the
                block reader.
            stop (threading.Event): Event that ends the recording when set.
            stamp (datetime | None): Timestamp used in the file name. ``None`` uses the
                current time.

        Raises:
            Exception: Any error raised by the source or while writing, re-raised after the
                cleanup.

        Returns:
            Path: Path of the recorded WAV file.
        """
        path = self._output_path(prefix, stamp or datetime.now())
        flush_every = int(self._fs * self.FLUSH_SECONDS)
        since_flush = 0

        try:
            with (
                source as read,
                sf.SoundFile(
                    path, mode="w", samplerate=self._fs, channels=1, subtype="PCM_16"
                ) as file,
            ):
                self._keep_header_updated(file)
                while not stop.is_set():
                    block = read()
                    file.write(block)
                    since_flush += len(block)
                    if since_flush >= flush_every:
                        file.flush()
                        since_flush = 0
        except Exception:
            if path.exists():
                self._discard_if_short(path)
            raise

        return path

    def rec_mic(self, stop: threading.Event, stamp: datetime | None = None) -> Path:
        """Record the microphone (mono) until ``stop`` is set.

        Args:
            stop (threading.Event): Event that ends the recording when set.
            stamp (datetime | None, optional): Timestamp used in the file name. ``None`` uses
                the current time. Defaults to None.

        Returns:
            Path: Path of the recorded WAV file.
        """
        return self._record("host_record", self._open_mic_source(), stop, stamp)

    def rec_sys(self, stop: threading.Event, stamp: datetime | None = None) -> Path:
        """Record the system sound (mono) until ``stop`` is set.

        Args:
            stop (threading.Event): Event that ends the recording when set.
            stamp (datetime | None, optional): Timestamp used in the file name. ``None`` uses
                the current time. Defaults to None.

        Returns:
            Path: Path of the recorded WAV file.
        """
        return self._record("sys_record", self._open_sys_source(), stop, stamp)

    def rec_all(self, duration: float | None = None) -> tuple[Path, Path]:
        """Record the microphone and the system sound at the same time.

        Blocks for ``duration`` seconds, or until Ctrl+C if it is ``None``. If one side fails,
        the other is stopped and the errors are raised together; recordings shorter than
        ``MIN_KEEP_SECONDS`` are deleted.

        Args:
            duration (float | None, optional): Recording time in seconds. ``None`` records
                until Ctrl+C. Defaults to None.

        Raises:
            ExceptionGroup: Errors raised by the microphone and/or system recording threads.

        Returns:
            tuple[Path, Path]: Microphone file and system sound file, which share the timestamp.
        """
        stop = threading.Event()
        stamp = datetime.now()
        paths: dict[str, Path] = {}
        errors: list[Exception] = []

        def run(name: str, record: Callable[[threading.Event, datetime], Path]) -> None:
            try:
                paths[name] = record(stop, stamp)
            except Exception as exc:
                errors.append(exc)
                stop.set()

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
            for path in paths.values():
                self._discard_if_short(path)
            raise ExceptionGroup("Recording failed", errors)

        return paths["mic"], paths["sys"]
