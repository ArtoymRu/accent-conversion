"""End-to-end clean-checkout checks without private data, includes journal regression."""

import subprocess, sys, hashlib
from pathlib import Path


def main():
    assert not Path("cache").exists()
    journal = Path("results/research_journal.md")
    paths = [journal, Path("results/TEMPORAL_REPORT.md")]
    for root in ("tlp01", "tlp02", "clp02"):
        paths.extend(Path("results", root).glob("*.csv*"))
        paths.extend(Path("results", root).glob("*.json"))

    def digests():
        return {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}

    before = digests()
    for cmd in [
        "unittest test_entries",
        "src.check_choices",
        "src.clp2_reduce",
        "src.gap_verify",
        "src.screen_verify",
        "src.gap_plots",
        "src.clp_report",
        "src.continuation",
    ]:
        print("Running", cmd, flush=True)
        subprocess.run([sys.executable, "-m", *cmd.split()], check=True)
    after = digests()
    changes = [str(k) for k in before if before[k] != after[k]]
    assert not changes, changes
    print("PASS. Tables, gates, journal and report unchanged:", len(before), "files")


if __name__ == "__main__":
    main()
