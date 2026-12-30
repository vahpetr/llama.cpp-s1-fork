#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Create a one-machine T2 identity record after an offline full SHA-256 scan."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import stat

SIZE = 152_103_153_664
SHA = "27e8959caf1262d120b6b8c1c4100c50d591c89d5eae5e8dba685e63bef9ff85"


def identity(st):
    if not stat.S_ISREG(st.st_mode) or st.st_size != SIZE or st.st_nlink != 1:
        raise ValueError("unexpected T2 model file")
    return [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    digest = hashlib.sha256()
    before = identity(args.model.lstat())
    with args.model.open("rb") as source:
        if before != identity(os.fstat(source.fileno())):
            raise ValueError("changed model")
        while chunk := source.read(8 * 1024 * 1024):
            digest.update(chunk)
    if digest.hexdigest() != SHA or before != identity(args.model.lstat()):
        raise ValueError("wrong or changed model")
    fd = os.open(args.receipt, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "w") as out:
        json.dump({"sha256": SHA, "file": before}, out)
    print("verified", SHA)


if __name__ == "__main__":
    main()
