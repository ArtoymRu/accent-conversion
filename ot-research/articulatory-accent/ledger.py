"""Shared paths and CSV helpers for full runs and standalone result checks."""
import csv, hashlib, json
from pathlib import Path
import numpy as np
import soundfile as sf

P,T,OLD=Path('private'),Path('tables'),Path('../selective-accentflow')
CFG=json.loads(Path('settings.json').read_text())
GROUPS=['English',*CFG['primary']]
def read(name,base=Path('.')):
    with (base/'tables'/f'{name}.csv').open() as file:
        return list(csv.DictReader(file))

def write(name,rows,mode='w'):
    path=T/f'{name}.csv'
    header=mode=='w' or not path.exists()
    with path.open(mode,newline='') as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]),lineterminator='\n')
        if header: writer.writeheader()
        writer.writerows(rows)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def digest(x):
    return hashlib.sha256(x.tobytes()).hexdigest()
