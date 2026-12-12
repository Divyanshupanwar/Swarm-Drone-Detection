"""Install the pinned external YOLOv11s drone checkpoint."""

import shutil
import sys
import tempfile
from hashlib import sha256
from pathlib import Path
from urllib.request import Request, urlopen

from app.config import config

MODEL_REPOSITORY = "sapoepsilon/yolov11s-drone-detector"
MODEL_REVISION = "58897d6d6fadda9dfec979fd5dd7ad9040e73365"
MODEL_FILENAME = "yolov11s-drone-detector.pt"
MODEL_URL = (
    "https://huggingface.co/sapoepsilon/yolov11s-drone-detector/resolve/"
    f"{MODEL_REVISION}/best.pt?download=true"
)
MODEL_SIZE = 19_160_211
MODEL_SHA256 = "337390e1018eaf815474c02e172a224425095466d4a5cd2dbd11301b0aa01b78"
DOWNLOAD_TIMEOUT_SECONDS = 60
CHUNK_SIZE = 1024 * 1024


def _matches_pinned_checkpoint(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size != MODEL_SIZE:
        return False
    digest = sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest() == MODEL_SHA256


def install_model(model_dir: Path | None = None) -> Path:
    """Download and verify the pinned model without replacing an existing file."""
    destination_dir = Path(model_dir or config.model_dir)
    destination_dir.mkdir(parents=True, exist_ok=True)
    destination = destination_dir / MODEL_FILENAME

    if destination.exists():
        if _matches_pinned_checkpoint(destination):
            return destination
        raise FileExistsError(
            f"{destination.name} already exists but does not match the pinned "
            "checkpoint. It was left untouched; move or remove it after review."
        )

    temporary_path = None
    created_destination = False
    try:
        with tempfile.NamedTemporaryFile(
            prefix=".yolov11s-drone-",
            suffix=".part",
            dir=destination_dir,
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            request = Request(
                MODEL_URL,
                headers={"User-Agent": "Real-Time-Drone-Tracking-Analytics/1.0"},
            )
            with urlopen(request, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response:
                size = 0
                digest = sha256()
                while chunk := response.read(CHUNK_SIZE):
                    size += len(chunk)
                    if size > MODEL_SIZE:
                        raise RuntimeError(
                            "The downloaded checkpoint is larger than expected; "
                            "the pinned model was not installed."
                        )
                    digest.update(chunk)
                    temporary.write(chunk)

        if size != MODEL_SIZE or digest.hexdigest() != MODEL_SHA256:
            raise RuntimeError(
                "The downloaded checkpoint failed its size or SHA-256 check; "
                "the pinned model was not installed."
            )

        # Exclusive creation ensures this setup command never overwrites an
        # operator-provided file, including if another process races the download.
        with temporary_path.open("rb") as source, destination.open("xb") as target:
            created_destination = True
            shutil.copyfileobj(source, target, CHUNK_SIZE)
        return destination
    except FileExistsError:
        if _matches_pinned_checkpoint(destination):
            return destination
        raise FileExistsError(
            f"{destination.name} appeared during download and was left untouched."
        )
    except (OSError, TimeoutError) as exc:
        raise RuntimeError(
            f"Could not download the pinned model from {MODEL_URL}: {exc}"
        ) from exc
    finally:
        if created_destination and not _matches_pinned_checkpoint(destination):
            destination.unlink(missing_ok=True)
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def main() -> int:
    try:
        path = install_model()
    except (OSError, RuntimeError) as exc:
        print(f"Model installation failed: {exc}", file=sys.stderr)
        return 1
    print(f"Installed verified {MODEL_REPOSITORY} checkpoint at {path}")
    print(f"SHA-256: {MODEL_SHA256}")
    print("The checkpoint is ignored by Git and can be selected in Settings.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
