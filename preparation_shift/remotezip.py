"""Read members of a remote zip by HTTP range requests (no full download)."""
import io
import ssl
import time
import urllib.request
import zipfile

import certifi

CTX = ssl.create_default_context(cafile=certifi.where())


class HttpFile(io.RawIOBase):
    def __init__(self, url, block=1 << 22):
        self.url, self.pos, self.block, self.buf, self.b0 = url, 0, block, b"", 0
        r = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
        with urllib.request.urlopen(r, timeout=60, context=CTX) as q:
            self.size = int(q.headers["Content-Range"].split("/")[1])

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, o, w=0):
        self.pos = o if w == 0 else self.pos + o if w == 1 else self.size + o
        return self.pos

    def fetch(self, a, n):
        for k in range(6):
            try:
                r = urllib.request.Request(self.url, headers={"Range": f"bytes={a}-{min(a + n, self.size) - 1}"})
                with urllib.request.urlopen(r, timeout=120, context=CTX) as q:
                    return q.read()
            except Exception:
                time.sleep(3 * (k + 1))
        raise OSError("range request failed")

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        if not (self.b0 <= self.pos and self.pos + n <= self.b0 + len(self.buf)):
            self.buf, self.b0 = self.fetch(self.pos, max(n, self.block)), self.pos
        o = self.pos - self.b0
        b[:n] = self.buf[o:o + n]
        self.pos += n
        return n


def open_zip(url):
    return zipfile.ZipFile(io.BufferedReader(HttpFile(url), 1 << 20))
