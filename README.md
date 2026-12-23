# earshot

Voice input module. For now it holds only the `Listener` interface and a
`FakeListener` that emits typed text. It uses no audio.

```python
from earshot import FakeListener

for utterance in FakeListener(["buy milk tomorrow"]).listen():
    print(utterance.text)
```

## Utterance format

`Utterance` is a typed [pydantic](https://docs.pydantic.dev) model.

| Field | Type | Meaning |
|---|---|---|
| `text` | string | What was said or typed |
| `source` | string | Where it came from, e.g. `typed` |
| `timestamp` | datetime with timezone | When it was captured |

## Develop

Needs Python 3.12 or newer, in a virtual environment.

```
python -m pip install -e ".[dev]"
python -m pytest
```

## Licence

MIT
