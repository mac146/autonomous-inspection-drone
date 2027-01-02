"""Fetch frames of healthy blades on a full-size, turning turbine.

    python perception/healthy_frames.py OUT_DIR

"2024-DTU Risø Wind Turbine Blade Inspection Video Dataset" (CC BY 4.0, doi
10.17632/6nzbdvjn87): 29 drone videos, 10 GB. Only the frames used are read from the archive.

Four frames of every video were looked at. Left out are videos in which a slit, a repair or
writing on the blade was seen (2-4, 6, 8, 11, 15-18, 20, 22, 23, 25-29). Nobody has labelled the
others as healthy, and all show the same turbine.
"""
from __future__ import annotations

import re
import struct
import sys
import urllib.request
import zipfile
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from io import BufferedReader, RawIOBase
from pathlib import Path

URL = ("https://data.mendeley.com/public-files/datasets/6nzbdvjn87/files/"
       "2ff75e06-b39e-4c1d-81a8-29fb810b3b17/file_downloaded")
TRAIN = (1, 5, 7, 9, 10, 14, 19, 21)
TEST = (12, 13, 24)
AGENT = {"User-Agent": "blade-detector-test"}


def part(url, first, last):
    for attempt in range(4):
        try:
            request = urllib.request.Request(url, headers={**AGENT, "Range": f"bytes={first}-{last}"})
            with urllib.request.urlopen(request, timeout=60) as r:
                return r.geturl(), r.headers["Content-Range"], r.read()
        except OSError:
            if attempt == 3:
                raise


class Remote(RawIOBase):
    """A file on a web server, read in parts."""

    def __init__(self, url):
        self.url, size, _ = part(url, 0, 0)
        self.size, self.at = int(size.split("/")[1]), 0

    def readable(self):
        return True

    seekable = readable

    def tell(self):
        return self.at

    def seek(self, offset, whence=0):
        self.at = (0, self.at, self.size)[whence] + offset
        return self.at

    def readinto(self, buffer):
        if self.at >= self.size:
            return 0
        data = part(self.url, self.at, min(self.size, self.at + len(buffer)) - 1)[2]
        buffer[:len(data)] = data
        self.at += len(data)
        return len(data)


def fetch(out, per_video=40):
    """Saves OUT/<video>/<n>.png and its blade outline <n>_mask.png."""
    remote = Remote(URL)
    files = {i.filename: i for i in zipfile.ZipFile(BufferedReader(remote, 1 << 20)).infolist()}
    frames = defaultdict(list)
    for name in files:
        found = re.fullmatch(r"Dataset/(\d+)/image/(.+)\.png", name)
        if found and int(found[1]) in TRAIN + TEST and name.replace("/image/", "/mask/") in files:
            frames[int(found[1])].append(name)

    def save(job):
        name, path = job
        i = files[name]
        data = part(remote.url, i.header_offset, i.header_offset + i.compress_size + 600)[2]
        start = 30 + sum(struct.unpack("<HH", data[26:30]))     # after the file's own header
        data = data[start:start + i.compress_size]
        data = zlib.decompress(data, -15) if i.compress_type else data
        if zlib.crc32(data) != i.CRC:
            raise OSError(f"damaged download: {name}")
        path.write_bytes(data)
    jobs = []
    for video, names in frames.items():
        names.sort(key=lambda n: [int(v) for v in re.findall(r"\d+", n.rsplit("/", 1)[1])])
        (out / str(video)).mkdir(parents=True, exist_ok=True)
        count = min(per_video, len(names))
        for k in range(count):
            name = names[int((k + 0.5) / count * len(names))]
            jobs += [(name, out / str(video) / f"{k}.png"),
                     (name.replace("/image/", "/mask/"), out / str(video) / f"{k}_mask.png")]
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(save, jobs))
    return len(jobs) // 2


if __name__ == "__main__":
    print(fetch(Path(sys.argv[1]), *map(int, sys.argv[2:3])), "frames")
