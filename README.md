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

**Hands-free:** `HandsFree` waits for a wake word and records what is said after it.

```python
from earshot import HandsFree, WakeWord, open_microphone

ears = HandsFree(
    WakeWord(["▁HE Y ▁S I RI"]),
    on_wake=lambda: print("Listening..."),
    on_command=lambda sound: print("Nothing" if sound is None else f"{len(sound)} samples"),
)
stream = open_microphone(ears.hear, block=1600)
input("Press Enter to stop. ")
stream.close()
```

- The microphone stays on until `stream.close()`. Sound from before the wake word is forgotten after
  5 seconds.
- A phrase needs no training. Write it in pieces from `src/earshot/wake_model/tokens.txt`, and add
  several spellings for unusual names.
- `learn(recordings)` finds the spellings from a few recordings of the phrase, and so adapts to a
  voice. It doesn't train the model.
- `Sentence` collects one sentence without a wake word, and tells you when the user has finished.
- It takes about 6% of one processor core. In a real app, call `hear` from your own thread.
- `mic.start("Headset, Windows WASAPI")` records from another microphone. Use a name from
  `sounddevice.query_devices()`.
- It understands English only, and runs on the processor, so no graphics card is needed.
- A recording is kept in memory until `stop()`, and ends by itself after a minute.
- An interrupted download continues where it stopped, and every file is checked.
- `FakeListener` emits typed text, for trying things without a microphone.

The speech model is [Parakeet TDT 0.6B v2](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2) by
NVIDIA, [converted to ONNX](https://huggingface.co/istupakov/parakeet-tdt-0.6b-v2-onnx) by
istupakov, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It isn't part of this repo.
The [wake word model](src/earshot/wake_model/README.md) is, under the Apache License 2.0.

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
