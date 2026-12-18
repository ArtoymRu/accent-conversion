"""Load the existing verifier and recognizer with their own module configuration."""
from contextlib import chdir

with chdir("../xtts-validation"):
    from evaluate import Encoder, Recognizer, unit
