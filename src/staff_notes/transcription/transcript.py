import ctypes
import importlib.util
import logging
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, cast

from faster_whisper import BatchedInferencePipeline, WhisperModel  # pyright: ignore[reportMissingTypeStubs]

from staff_notes.config import Settings

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Utterance:
    speaker: str
    start: float
    end: float
    text: str


class _Segment(Protocol):
    @property
    def start(self) -> float: ...
    @property
    def end(self) -> float: ...
    @property
    def text(self) -> str: ...


class _Model(Protocol):
    def transcribe(self, audio: str, **kwargs: object) -> tuple[Iterable[_Segment], object]: ...


def _preload_cuda_libs() -> None:
    """Load the cuBLAS/cuDNN wheels (the ``gpu`` extra) so CTranslate2 finds them.

    CTranslate2 opens ``libcublas.so.12`` with plain ``dlopen``, which only searches the
    system paths. The pip wheels live inside the venv, so without this the user would have to
    export ``LD_LIBRARY_PATH``. If a wheel is missing, nothing happens and the system libraries
    (if any) are used.
    """
    for package, lib in (("cublas", "libcublas.so.12"), ("cudnn", "libcudnn.so.9")):
        spec = importlib.util.find_spec(f"nvidia.{package}")
        if spec is None or not spec.submodule_search_locations:
            continue
        path = Path(next(iter(spec.submodule_search_locations))) / "lib" / lib
        if path.is_file():
            _ = ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)


class Transcriber:
    BATCH_SIZE: int = 16

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        language: str | None = "pt",
        model: _Model | None = None,
    ) -> None:
        """Transcribe WAV files with faster-whisper.

        The model is loaded once, on first use, and reused by every call. Loading it is the
        slowest step (seconds, plus a download the first time), so keep one ``Transcriber``
        alive instead of creating one per file.

        Args:
            settings (Settings | None, optional): Model size, device and compute type.
                ``None`` uses the cached settings. Defaults to None.
            language (str | None, optional): Spoken language code. ``None`` auto-detects it,
                which is slower and less reliable. Defaults to "pt".
            model (_Model | None, optional): Ready-made model, mainly to inject a fake in
                tests. Defaults to None.
        """
        self._settings: Settings = settings or Settings.get_settings()
        self._language: str | None = language
        self._model: _Model | None = model

    @property
    def model(self) -> _Model:
        model = self._model
        if model is None:
            s = self._settings
            logger.info(
                "Loading Whisper %s on %s (%s)",
                s.local_model_size,
                s.local_ai_device,
                s.local_model_compute_type,
            )
            if s.local_ai_device == "cuda":
                _preload_cuda_libs()
            whisper = WhisperModel(
                s.local_model_size,
                device=s.local_ai_device,
                compute_type=s.local_model_compute_type,
            )
            # Batching decodes several speech chunks at once: much faster on long audio.
            # The real signature is stricter than `_Model`, hence the double cast.
            model = cast("_Model", cast("object", BatchedInferencePipeline(model=whisper)))
            self._model = model
        return model

    def transcribe_file(self, path: Path | str, speaker: str) -> list[Utterance]:
        """Transcribe one WAV file.

        Args:
            path (Path | str): WAV file to transcribe.
            speaker (str): Label attached to every utterance (e.g. ``"Mic"``).

        Raises:
            FileNotFoundError: If ``path`` does not exist.

        Returns:
            list[Utterance]: Non-empty utterances, in time order.
        """
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(path)

        segments, _ = self.model.transcribe(
            str(path),
            language=self._language,
            batch_size=self.BATCH_SIZE,
            vad_filter=True,  # skips silence, which is most of the system track
            condition_on_previous_text=False,  # avoids repetition loops on long audio
        )
        return [
            Utterance(speaker, s.start, s.end, s.text.strip()) for s in segments if s.text.strip()
        ]

    def transcribe_call(self, mic: Path | str, sys_: Path | str) -> list[Utterance]:
        """Transcribe the microphone and system tracks of one recording into one timeline.

        Both files share the same start time (see ``RecorderInterface.rec_all``), so merging
        by ``start`` gives the conversation order.

        Args:
            mic (Path | str): Microphone WAV (you).
            sys_ (Path | str): System sound WAV (the others).

        Returns:
            list[Utterance]: Utterances of both tracks, sorted by start time.
        """
        # Sequential on purpose: one model already saturates the GPU/CPU.
        utterances = self.transcribe_file(mic, "You") + self.transcribe_file(sys_, "System")
        return sorted(utterances, key=lambda u: u.start)


def format_transcript(utterances: list[Utterance]) -> str:
    """Render utterances as ``[mm:ss] Speaker: text`` lines."""
    return "\n".join(
        f"[{int(u.start) // 60:02d}:{int(u.start) % 60:02d}] {u.speaker}: {u.text}"
        for u in utterances
    )
