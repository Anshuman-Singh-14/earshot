"""Downloads the speech model: Parakeet TDT 0.6B v2 by NVIDIA (CC BY 4.0), English only."""

import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from urllib.request import Request, urlopen

# A fixed revision, so the files can never change under us.
SOURCE = (
    "https://huggingface.co/istupakov/parakeet-tdt-0.6b-v2-onnx/resolve/"
    "13288b36e8b7a7e90d46f10cae60d9c5ec7b1d45"
)


@dataclass(frozen=True)
class ModelFile:
    name: str
    size: int
    sha256: str


FILES = [
    ModelFile(
        "config.json",
        221,
        "eaab520009b972fb278a2ecdadb80661031aac7d14cda8b23b6a89eefe1ddd1c",
    ),
    ModelFile(
        "vocab.txt",
        9_384,
        "ec182b70dd42113aff6c5372c75cac58c952443eb22322f57bbd7f53977d497d",
    ),
    ModelFile(
        "decoder_joint-model.int8.onnx",
        9_716_793,
        "097d6c656ab40d266b8030c369a4d836934cb7f3aaea7b8827a37784a1b6ee19",
    ),
    ModelFile(
        "encoder-model.int8.onnx",
        636_386_400,
        "4aa078000b297e76b2620d1d07becfb1fd612971845fd3e27fcca35e9114d89d",
    ),
]


class DownloadDamaged(Exception):
    """A downloaded file isn't the one we expected."""


def is_ready(folder: Path, files: list[ModelFile] = FILES) -> bool:
    return all(_done(folder, file) for file in files)


def download(
    folder: Path,
    on_progress: Callable[[float], None] = lambda part: None,
    files: list[ModelFile] = FILES,
    source: str = SOURCE,
) -> None:
    """Fetch the missing files. Calls on_progress with a number from 0 to 1.

    An interrupted download continues where it stopped.
    """
    folder.mkdir(parents=True, exist_ok=True)
    total = sum(file.size for file in files)
    before = 0  # the size of the files already finished
    for file in files:
        if not _done(folder, file):
            unfinished = folder / f"{file.name}.part"
            for size in _fetch(f"{source}/{file.name}", unfinished, file.size):
                on_progress((before + size) / total)
            with unfinished.open("rb") as data:
                found = hashlib.file_digest(data, "sha256").hexdigest()
            if found != file.sha256:
                unfinished.unlink()
                raise DownloadDamaged(file.name)
            unfinished.replace(folder / file.name)
        before += file.size


def _done(folder: Path, file: ModelFile) -> bool:
    path = folder / file.name  # only gets this name once it has been checked
    return path.exists() and path.stat().st_size == file.size


def _fetch(url: str, path: Path, size: int):
    """Append what is missing to a file. Yields its size as it grows."""
    have = path.stat().st_size if path.exists() else 0
    if have >= size:
        return
    with urlopen(Request(url, headers={"Range": f"bytes={have}-"}), timeout=30) as response:
        continues = response.status == 206  # 200 means it starts from the beginning again
        with path.open("ab" if continues else "wb") as out:
            have = have if continues else 0
            while piece := response.read(1 << 20):
                out.write(piece)
                have += len(piece)
                yield have
