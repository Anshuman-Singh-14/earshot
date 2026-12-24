# earshot

Records speech and turns it into text on your own computer. Nothing is sent anywhere.

```python
from pathlib import Path
from earshot import Microphone, Transcriber, download

folder = Path("model")
download(folder)  # 646 MB, the first time only
ears = Transcriber(folder)

mic = Microphone()
mic.start()
input("Speak, then press Enter. ")
print(ears.transcribe(mic.stop()).text)
```

- `mic.start("Headset, Windows WASAPI")` records from another microphone. Use a name from
  `sounddevice.query_devices()`.
- It understands English only, and runs on the processor, so no graphics card is needed.
- A recording is kept in memory until `stop()`, and ends by itself after a minute.
- An interrupted download continues where it stopped, and every file is checked.
- `FakeListener` emits typed text, for trying things without a microphone.

The speech model is [Parakeet TDT 0.6B v2](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2) by
NVIDIA, [converted to ONNX](https://huggingface.co/istupakov/parakeet-tdt-0.6b-v2-onnx) by
istupakov, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It isn't part of this repo.

## Utterance format

`Utterance` is a typed [pydantic](https://docs.pydantic.dev) model.

| Field | Type | Meaning |
|---|---|---|
| `text` | string | What was said or typed |
| `source` | string | Where it came from, `voice` or `typed` |
| `timestamp` | datetime with timezone | When it was captured |

## Develop

Needs Python 3.12 or newer, in a virtual environment.

```
python -m pip install -e ".[dev]"
python -m pytest
```

The tests need no microphone and no speech model.

## Licence

MIT
