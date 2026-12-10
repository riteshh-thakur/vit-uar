"""Read members of a remote zip over HTTP range requests (no full download).

Kaggle serves a dataset as one zip on Google Cloud Storage, which supports byte ranges. Python's zipfile only needs a
seekable file object, so this lets us list FLSea-VI (92 GB) and extract just the folders we train on.
"""
import io
import urllib.request


class HttpRangeFile(io.RawIOBase):
    def __init__(self, url, block=1 << 20):
        self.url, self.pos, self.block = url, 0, block
        req = urllib.request.Request(url, headers={'Range': 'bytes=0-0'})
        with urllib.request.urlopen(req, timeout=60) as r:
            self.size = int(r.headers['Content-Range'].split('/')[-1])
        self._cache_start, self._cache = -1, b''

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=io.SEEK_SET):
        self.pos = {io.SEEK_SET: off, io.SEEK_CUR: self.pos + off, io.SEEK_END: self.size + off}[whence]
        return self.pos

    def _fetch(self, start, end):  # inclusive end
        req = urllib.request.Request(self.url, headers={'Range': f'bytes={start}-{end}'})
        for attempt in range(5):
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    return r.read()
            except Exception:
                if attempt == 4:
                    raise

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b''
        cs = self._cache_start
        if cs <= self.pos and self.pos + n <= cs + len(self._cache):
            out = self._cache[self.pos - cs:self.pos - cs + n]
        elif n >= self.block:
            out = self._fetch(self.pos, self.pos + n - 1)
        else:
            end = min(self.size, self.pos + self.block) - 1
            self._cache_start, self._cache = self.pos, self._fetch(self.pos, end)
            out = self._cache[:n]
        self.pos += len(out)
        return out

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def kaggle_zip_url(dataset):
    """Resolve the signed download URL of a public Kaggle dataset (owner/name)."""
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *a, **k):
            return None
    opener = urllib.request.build_opener(NoRedirect)
    try:
        opener.open(f'https://www.kaggle.com/api/v1/datasets/download/{dataset}', timeout=60)
    except urllib.error.HTTPError as e:
        if e.code in (301, 302, 303, 307):
            return e.headers['Location']
        raise
    raise RuntimeError('no redirect from Kaggle')
