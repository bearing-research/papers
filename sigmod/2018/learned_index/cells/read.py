# @name Read the keys: longitudes and edit times of 17 million places
# @timeout 1800
import io
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq
import requests
from requests.exceptions import ChunkedEncodingError

PLACES = (
    "https://huggingface.co/datasets/wikimedia/linked-openstreetmap-wikidata-wikipedia-wikivoyage/"
    "resolve/52211cd980c87e42273913627f92d080f54d492f/openstreetmap.parquet"
)
READERS = 16


def patiently(url, some, web=requests, tries=8):
    """Bytes of a file, with a wait when the server is busy."""
    for attempt in range(tries):
        try:
            got = web.get(url, headers={"Range": f"bytes={some}"}, timeout=120)
            if got.status_code == 206:
                return got
            if got.status_code not in (429, 500, 502, 503, 504):
                break
        except (requests.ConnectionError, requests.Timeout, ChunkedEncodingError):
            if attempt == tries - 1:
                raise
        time.sleep(min(60, 5 * 2**attempt))
    raise OSError(f"the server answered {got.status_code} for {url.split('?')[0]}")


class Remote(io.RawIOBase):
    """A file on the web of which only the parts asked for are read."""

    def __init__(self, url, length):
        self.web, self.url, self.length, self.at = requests.Session(), url, length, 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.at

    def seek(self, offset, whence=0):
        self.at = (0, self.at, self.length)[whence] + offset
        return self.at

    def read(self, count=-1):
        end = self.length if count < 0 else min(self.length, self.at + count)
        if end <= self.at:
            return b""
        got = patiently(self.url, f"{self.at}-{end - 1}", self.web)
        self.at = end
        return got.content


def two_columns():
    """Two columns of the file, which are a small part of it."""
    first = patiently(PLACES, "0-0")
    where, length = first.url, int(first.headers["Content-Range"].split("/")[1])
    layout = pq.ParquetFile(Remote(where, length)).metadata

    def part(k):
        file = pq.ParquetFile(Remote(where, length), metadata=layout)
        groups = list(range(k, layout.num_row_groups, READERS))
        rows = file.read_row_groups(groups, columns=["timestamp", "bbox.xmin"]).flatten()
        edited = pc.strptime(rows.column("timestamp"), "%Y-%m-%dT%H:%M:%SZ", "s")
        return rows.column("bbox.xmin").to_numpy(), edited.cast("int64").to_numpy()

    with ThreadPoolExecutor(READERS) as readers:
        parts = list(readers.map(part, range(READERS)))
    return tuple(np.concatenate(column) for column in zip(*parts, strict=True))


longitudes, edits = two_columns()
pd.DataFrame({"longitude": longitudes[:5], "edited": edits[:5].astype("datetime64[s]")})
