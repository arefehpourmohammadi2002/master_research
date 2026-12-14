"""Provide a temporary local checkpoint from a GitHub release."""

from contextlib import contextmanager
from itertools import groupby
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import URLError
from urllib.parse import quote
from urllib.request import Request, urlopen


RELEASE_API = "https://api.github.com/repos/arefehpourmohammadi2002/Edge_Node/releases"


class ReleaseDownloadError(RuntimeError):
    pass


class ReleaseWeights:
    def __init__(self, tag, token=None):
        self.tag = tag
        self.token = token
        self.assets = None

    def _open(self, url, accept, *, authenticated=False, byte_range=None):
        request = Request(url, headers={"Accept": accept, "User-Agent": "edge-worker"})
        if byte_range is not None:
            request.add_header("Range", byte_range)
            request.add_header("Accept-Encoding", "identity")
        if authenticated and self.token:
            request.add_unredirected_header("Authorization", f"Bearer {self.token}")
        return urlopen(request, timeout=60)

    @contextmanager
    def checkpoint(self, filename, expert_ids):
        try:
            if self.assets is None:
                url = f"{RELEASE_API}/tags/{quote(self.tag, safe='')}"
                with self._open(url, "application/vnd.github+json", authenticated=True) as response:
                    release = json.load(response)
                self.assets = {
                    asset["name"]: asset for asset in release["assets"]
                    if asset["state"] == "uploaded"
                }
            asset = self.assets.get(filename)
            if asset is None:
                raise ReleaseDownloadError(f"{filename} is missing from release {self.tag}")
        except (OSError, URLError, ValueError, KeyError) as exc:
            raise ReleaseDownloadError(f"Cannot read release {self.tag}: {exc}") from exc

        url = (
            f"{RELEASE_API}/assets/{asset['id']}" if self.token
            else asset["browser_download_url"]
        )
        size = asset["size"]

        def read_range(start, stop):
            expected = f"bytes {start}-{stop - 1}/{size}"
            with self._open(
                url, "application/octet-stream", authenticated=bool(self.token),
                byte_range=f"bytes={start}-{stop - 1}",
            ) as response:
                if response.status != 206 or response.headers.get("Content-Range") != expected:
                    raise ReleaseDownloadError(f"GitHub did not return the requested byte range for {filename}")
                data = response.read(stop - start + 1)
                if len(data) != stop - start:
                    raise ReleaseDownloadError(f"Incomplete byte range for {filename}")
                return data

        with TemporaryDirectory(prefix="edge-checkpoint-") as directory:
            path = Path(directory) / filename
            try:
                length = read_range(0, 8)
                data_start = 8 + int.from_bytes(length, "little")
                if not 8 < data_start <= min(size, 8 + 100_000_000):
                    raise ValueError("Invalid safetensors header length")
                header = read_range(8, data_start)
                tensors = json.loads(header)
                count = tensors["switch_mlp.gate_proj.weight"]["shape"][0]
                selected = sorted(set(expert_ids))
                if any(not 0 <= expert_id < count for expert_id in selected):
                    raise ValueError(f"Invalid expert ID for {filename}")

                runs = []
                for _, group in groupby(enumerate(selected), lambda pair: pair[1] - pair[0]):
                    ids = [expert_id for _, expert_id in group]
                    runs.append((ids[0], ids[-1] + 1))

                # Keep the original offsets so safe_open can read the requested slices.
                with path.open("wb") as output:
                    output.write(length)
                    output.write(header)
                    output.truncate(size)
                    for name, tensor in tensors.items():
                        if not name.startswith("switch_mlp."):
                            continue
                        start, stop = tensor["data_offsets"]
                        if (
                            tensor["shape"][0] != count or not 0 <= start < stop <= size - data_start
                            or (stop - start) % count
                        ):
                            raise ValueError(f"Invalid tensor offsets for {name}")
                        stride = (stop - start) // count
                        base = data_start + start
                        for first, end in runs:
                            offset = base + first * stride
                            output.seek(offset)
                            output.write(read_range(offset, base + end * stride))
            except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
                raise ReleaseDownloadError(f"Cannot download expert slices from {filename}: {exc}") from exc
            yield path
