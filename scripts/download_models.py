"""Download only the pinned public MediaPipe task, never licensed MANO assets."""
import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

URL = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task'
SHA256 = 'fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1'


def download(destination):
    destination = Path(destination)
    if destination.exists():
        if hashlib.sha256(destination.read_bytes()).hexdigest() != SHA256:
            raise ValueError('Existing model checksum differs; preserve it and select a new destination')
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    pending = destination.with_suffix('.download')
    digest = hashlib.sha256()
    try:
        with urlopen(URL, timeout=60) as source, pending.open('xb') as output:
            for block in iter(lambda: source.read(1024*1024), b''):
                digest.update(block); output.write(block)
        if digest.hexdigest() != SHA256:
            raise ValueError('Downloaded model checksum differs from the pinned official asset')
        pending.replace(destination)
    finally:
        pending.unlink(missing_ok=True)
    return destination


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parents[1]/'models/mediapipe/hand_landmarker.task')
    print(download(parser.parse_args().output))
