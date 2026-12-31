"""Fetch only the pinned public benchmark artifacts. Never unpack entire archives."""

import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

CACHE = Path(__file__).parent / ".cache"


def asset(url: str, expected: str) -> Path:
    CACHE.mkdir(exist_ok=True)
    file = CACHE / url.rsplit("/", 1)[-1]
    if file.exists():
        if hashlib.sha256(file.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for {file.name}")
        return file
    with NamedTemporaryFile(dir=CACHE, delete=False) as out:
        temp = Path(out.name)
    try:
        with urlopen(url, timeout=90) as response, temp.open("wb") as stream:
            for chunk in iter(lambda: response.read(1024 * 128), b""):
                stream.write(chunk)
                if stream.tell() > 40_000_000:
                    raise ValueError("Unexpected download size")
        if hashlib.sha256(temp.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected download for {file.name}")
        temp.replace(file)
    finally:
        temp.unlink(missing_ok=True)
    return file
