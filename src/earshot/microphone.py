"""Records from a microphone, only between start() and stop()."""

from collections.abc import Callable

import numpy as np

RATE = 16_000  # samples a second, which is what the speech model expects
LONGEST_SECONDS = 60


def open_microphone(on_sound: Callable[[np.ndarray], None], device: str | None = None, block=0):
    """Turn a microphone on. on_sound gets each piece until you close() the returned stream.

    A block is the number of samples in a piece. With 0, the audio library decides.
    """
    # Imported here because it needs an audio library that servers don't have.
    import sounddevice

    extra = None
    if device and device.endswith("Windows WASAPI"):
        # This system refuses our sample rate unless Windows may convert it.
        extra = sounddevice.WasapiSettings(auto_convert=True)
    stream = sounddevice.InputStream(
        samplerate=RATE,
        channels=1,
        dtype="float32",
        blocksize=block,
        callback=lambda sound, *_: on_sound(sound[:, 0].copy()),
        device=device,
        extra_settings=extra,
    )
    stream.start()
    return stream


class Microphone:
    def __init__(self) -> None:
        self._stream = None
        self._pieces: list[np.ndarray] = []

    def start(self, device: str | None = None) -> None:
        """device is a name that sounddevice knows. None means the default microphone."""
        import sounddevice

        self.stop()  # in case the last recording was never finished
        left = RATE * LONGEST_SECONDS

        def on_sound(sound: np.ndarray) -> None:
            nonlocal left
            self._pieces.append(sound)
            left -= len(sound)
            if left <= 0:
                raise sounddevice.CallbackStop  # turns the microphone off

        self._stream = open_microphone(on_sound, device)

    def stop(self) -> np.ndarray:
        """Turn the microphone off. Returns the sound since start(), which isn't saved anywhere."""
        if self._stream is not None:
            self._stream.close()
            self._stream = None
        pieces, self._pieces = self._pieces, []
        return np.concatenate(pieces) if pieces else np.zeros(0, dtype="float32")
