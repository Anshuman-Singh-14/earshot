"""Turns recorded speech into text, on this computer."""

from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from earshot.microphone import RATE
from earshot.models import Utterance

SHORTEST = RATE // 3  # a third of a second; anything less is an accidental press


class Transcriber:
    def __init__(self, folder: Path) -> None:
        """Load the model from a folder that download() has filled. Takes a few seconds."""
        import onnx_asr
        import onnxruntime

        # Measured on a laptop with fast and slow cores: 2 threads took 0.6 seconds for a
        # sentence, and the default (one for each core) took 3.
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 2
        self._model = onnx_asr.load_model(
            "nemo-parakeet-tdt-0.6b-v2",
            folder,
            quantization="int8",
            providers=["CPUExecutionProvider"],
            sess_options=options,
        )
        # The first run is always slow, so get it over with on a second of silence.
        self._model.recognize(np.zeros(RATE, dtype="float32"), sample_rate=RATE)

    def transcribe(self, sound: np.ndarray) -> Utterance:
        """The text is empty when nothing was said."""
        text = ""
        if len(sound) >= SHORTEST:
            text = self._model.recognize(sound, sample_rate=RATE).strip()
        return Utterance(text=text, source="voice", timestamp=datetime.now(UTC))
