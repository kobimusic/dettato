"""dettato FILE_OR_FOLDER ... -o OUT_DIR

Writes OUT_DIR/<name>.mid (one track per instrument + a drum track) and OUT_DIR/<name>.json (a summary) for every audio file.
Folders are searched recursively and their structure is kept under OUT_DIR."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

from .audio import EXTENSIONS, AudioError


def gather(inputs):
    out = []
    for p in inputs:
        if os.path.isdir(p):
            for root, _, files in sorted(os.walk(p)):
                for f in sorted(files):
                    if f.lower().endswith(EXTENSIONS):
                        full = os.path.join(root, f)
                        out.append((os.path.splitext(os.path.relpath(full, p))[0], full))
        else:
            out.append((os.path.splitext(os.path.basename(p))[0], p))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="dettato", description="Audio to multi-track MIDI.")
    ap.add_argument("inputs", nargs="+", help="audio files or folders")
    ap.add_argument("-o", "--out", default="dettato_out", help="output folder (default: dettato_out)")
    ap.add_argument("--device", default=None, help="cuda, mps, cpu, cuda:1, ... (default: cuda if available, else mps, else cpu)")
    ap.add_argument("--instruments", default=None, metavar="NAMES",
                    help='the instruments in the recordings, separated by commas, e.g. "piano,electric_bass,drums": tracks are only '
                         "named with these, and drums are left out unless listed (default: any)")
    a = ap.parse_args(argv)
    missing = [p for p in a.inputs if not os.path.exists(p)]
    if missing:                                         # before the models load, so a mistyped path costs nothing
        sys.exit("dettato: no such file or folder: " + ", ".join(missing))
    songs = gather(a.inputs)
    if not songs:
        sys.exit("no audio files found")
    from .grouper import parse_instruments
    from .pipeline import Dettato

    if a.instruments is not None:
        try:
            parse_instruments(a.instruments)
        except ValueError as e:
            sys.exit(f"dettato: --instruments: {e}")
    model = Dettato.from_pretrained(a.device)
    print(f"dettato: {len(songs)} file(s) on {model.device}", flush=True)
    failed = 0
    for name, path in songs:
        t0 = time.time()
        try:
            res = model.transcribe(path, instruments=a.instruments)
        except AudioError as e:                         # its message starts with the path and says why
            failed += 1
            print(f"FAILED {e}", flush=True)
            continue
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAILED {path}: {e!r}", flush=True)
            continue
        base = os.path.join(a.out, name)
        res.save_midi(base + ".mid")
        with open(base + ".json", "w") as fh:
            json.dump(res.summary(), fh, indent=1)
        tracks = ", ".join(f"{t.name} ({len(t.notes)})" for t in res.tracks)
        print(f"{name}: {res.seconds:.0f} s in {time.time() - t0:.0f} s -> {base}.mid: {tracks}", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
