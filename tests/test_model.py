import hashlib
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest

from earshot import DownloadDamaged, download, is_ready
from earshot.model import ModelFile

CONTENT = {"small.txt": b"words", "big.onnx": bytes(range(256)) * 10_000}
FILES = [ModelFile(n, len(c), hashlib.sha256(c).hexdigest()) for n, c in CONTENT.items()]


class Site(BaseHTTPRequestHandler):
    """A pretend model website that can continue a download."""

    def __init__(self, asked, *args):
        self.asked = asked
        super().__init__(*args)

    def do_GET(self):
        self.asked.append((self.path, self.headers["Range"]))
        start = int(self.headers["Range"].removeprefix("bytes=").rstrip("-"))
        rest = CONTENT[self.path.strip("/")][start:]
        self.send_response(206)
        self.send_header("Content-Length", str(len(rest)))
        self.end_headers()
        self.wfile.write(rest)

    def log_message(self, *args):
        pass


@pytest.fixture
def site():
    asked = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Site, asked))
    Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", asked
    server.shutdown()
    server.server_close()


def test_downloads_once_and_reports_progress(tmp_path, site):
    url, asked = site
    progress = []
    assert not is_ready(tmp_path, FILES)

    download(tmp_path, progress.append, FILES, url)
    download(tmp_path, progress.append, FILES, url)

    assert is_ready(tmp_path, FILES)
    assert {f.name: (tmp_path / f.name).read_bytes() for f in FILES} == CONTENT
    assert len(asked) == 2
    assert progress == sorted(progress) and progress[-1] == 1


def test_continues_an_interrupted_download(tmp_path, site):
    url, asked = site
    (tmp_path / "big.onnx.part").write_bytes(CONTENT["big.onnx"][:1000])

    download(tmp_path, files=FILES, source=url)

    assert asked[-1] == ("/big.onnx", "bytes=1000-")
    assert is_ready(tmp_path, FILES)


def test_damaged_files_are_refused_and_can_be_fetched_again(tmp_path, site):
    url, _ = site
    (tmp_path / "big.onnx.part").write_bytes(b"x" * 1000)

    with pytest.raises(DownloadDamaged):
        download(tmp_path, files=FILES, source=url)
    assert not is_ready(tmp_path, FILES)

    download(tmp_path, files=FILES, source=url)
    assert is_ready(tmp_path, FILES)
