import csv
import hashlib
import json
from pathlib import Path

import numpy as np

C = json.loads(Path("config.json").read_text())
GROUPS = list(C["groups"])
P = Path("private")
T = Path("tables")


def directions():
    for i, source in enumerate(GROUPS):
        yield source, GROUPS[1 - i], C["groups"][source]["held"]


def write(name, records):
    with (T / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(records)


def read(name):
    with (T / name).open() as f:
        return list(csv.DictReader(f))


def key(row):
    return row['speaker'] + '_' + row['prompt']


def refs():
    return {(r['speaker'], r['role'], int(r['index'])): key(r) for r in read('panel.csv')}


def hash_array(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
