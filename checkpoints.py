"""One atomic archive per completed view. Restore into the local working folder."""

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from inputs import ROOT


def checkpoint_directory(run):
    settings = {key: value for key, value in run.items() if key != "commit"}
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode())
    for path in sorted(
        [*ROOT.glob("*.py"), *ROOT.glob("weights/*.npz"), ROOT / "checksums.json"]
    ):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    run["fingerprint"] = digest.hexdigest()
    directory = (
        Path(os.environ.get("WSE2_STORE", ROOT / "checkpoints"))
        / run["fingerprint"][:20]
    )
    directory.mkdir(parents=True, exist_ok=True)
    print("Checkpoint directory", directory, flush=True)
    return directory


def restore(directory, folder):
    path = directory / (folder.name + ".zip")
    if not path.exists():
        return False
    try:
        with ZipFile(path) as archive:
            if "mask.npz" not in archive.namelist():
                return False
            for name in archive.namelist():
                if Path(name).name != name:
                    return False
                (folder / name).write_bytes(archive.read(name))
    except (BadZipFile, EOFError):
        print("Recomputing damaged checkpoint", folder.name)
        return False
    print("Restored", folder.name, flush=True)
    return True


def publish(source, destination):
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as temp:
        with source.open("rb") as stream:
            shutil.copyfileobj(stream, temp)
    os.replace(temp.name, destination)


def save(directory, folder):
    with tempfile.TemporaryDirectory() as work:
        path = Path(work) / (folder.name + ".zip")
        with ZipFile(path, "w") as archive:
            for file in sorted(folder.iterdir()):
                archive.write(file, file.name)
        publish(path, directory / path.name)
