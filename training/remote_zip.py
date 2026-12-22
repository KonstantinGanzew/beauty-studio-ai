"""Bounded read-only HTTP range access to public ZIP archives; never bypasses authentication."""
import io
import re
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class RemoteZipReader(io.RawIOBase):
    def __init__(self, url, block_size=262144):
        super().__init__()
        if not url.startswith("https://") or not 4096 <= block_size <= 4 * 1024 * 1024:
            raise ValueError("HTTPS and a bounded block size are required.")
        self.url, self.block_size = url, block_size
        self.position = self.transferred_bytes = self.requests = self.retries = 0
        self.size = self.etag = None
        self.cache_offset, self.cache = -1, b""
        self._fetch(0, 0)

    def _fetch(self, start, end):
        for attempt in range(4):
            try:
                return self._fetch_once(start, end)
            except HTTPError as error:
                # Authentication/permission failures and invalid ranges are terminal.
                if error.code not in (408, 429, 500, 502, 503, 504) or attempt == 3:
                    raise
                delay = error.headers.get("Retry-After", "") if error.headers else ""
                if delay and (not delay.isdigit() or int(delay) > 30):
                    raise  # Leave a long/date-based publisher retry window to the caller.
                delay = int(delay) if delay else 2 ** attempt
            except (URLError, TimeoutError, ConnectionError):
                if attempt == 3:
                    raise
                delay = 2 ** attempt
            self.retries += 1
            time.sleep(delay)

    def _fetch_once(self, start, end):
        headers = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
        if self.etag:
            headers["If-Match"] = self.etag
        with urlopen(Request(self.url, headers=headers), timeout=45) as response:
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
            if response.status != 206 or not match:
                raise ValueError("Server did not honor byte ranges; refusing full archive transfer.")
            a, b, total = map(int, match.groups())
            etag = response.headers.get("ETag")
            if (a != start or b != end or total <= end or response.headers.get("Content-Encoding")
                    or (self.size is not None and total != self.size)
                    or (self.etag is not None and etag != self.etag)):
                raise ValueError("Remote archive changed or returned an invalid range.")
            data = response.read(end - start + 2)
            if len(data) != end - start + 1:
                raise ValueError("Incomplete or oversized HTTP range.")
            self.size, self.etag = total, etag
            self.transferred_bytes += len(data)
            self.requests += 1
            return data

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        self._checkClosed()
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        self._checkClosed()
        if whence not in (io.SEEK_SET, io.SEEK_CUR, io.SEEK_END):
            raise ValueError("Invalid seek origin.")
        position = offset + {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence]
        if not 0 <= position <= self.size:
            raise ValueError("Seek outside remote archive.")
        self.position = position
        return position

    def read(self, size=-1):
        self._checkClosed()
        if size < 0:
            size = self.size - self.position
        size = min(size, self.size - self.position)
        if size > 32 * 1024 * 1024:
            raise ValueError("Read exceeds 32 MiB; use bounded member reads.")
        parts = []
        while size:
            if not self.cache_offset <= self.position < self.cache_offset + len(self.cache):
                self.cache_offset = self.position // self.block_size * self.block_size
                self.cache = self._fetch(self.cache_offset, min(self.size, self.cache_offset + self.block_size) - 1)
            count = min(size, self.cache_offset + len(self.cache) - self.position)
            start = self.position - self.cache_offset
            parts.append(self.cache[start:start + count])
            self.position += count
            size -= count
        return b"".join(parts)
