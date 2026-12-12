# External pretrained drone model

This guide installs one public, pretrained detector through the application's
existing `ModelManager`, detector output type, tracker and Settings page. It does
not train or fine-tune weights. Model files stay local and are ignored by Git.

## Model record

- **Model:** `sapoepsilon/yolov11s-drone-detector`
- **Source:** [Hugging Face model card](https://huggingface.co/sapoepsilon/yolov11s-drone-detector)
- **Pinned repository revision:** `58897d6d6fadda9dfec979fd5dd7ad9040e73365`
- **Weight in the source repository:** `best.pt`, PyTorch `.pt` checkpoint
- **Local filename:** `backend/models/yolov11s-drone-detector.pt`
- **Expected size:** 19,160,211 bytes (about 18.3 MiB)
- **SHA-256:** `337390e1018eaf815474c02e172a224425095466d4a5cd2dbd11301b0aa01b78`
- **Architecture and task:** YOLOv11s, Ultralytics object detection
- **Class metadata:** one class, `drone`, class ID 0. The model card documents
  the single class; the smoke command below prints the names and IDs read from
  the installed checkpoint.
- **Model license:** the Hugging Face card declares Apache-2.0. Attribute the
  model to `sapoepsilon` and retain the model-card/license reference when
  redistributing it. The pinned model repository lists no separate `LICENSE`
  file. Its card does not specify a license for the training dataset, so this
  integration does not redistribute that dataset.

The card says the model was trained on `pathikg/drone-detection-dataset` (54k
images) and evaluated on the held-out Anti-UAV-RGBT test split (91 video
sequences). It reports precision 0.929, recall 0.759 and AP@0.5 0.741 at IoU
0.5. These are the model author's reported results; they were not reproduced
for this integration. The card also notes lower recall for small/distant drones
and that the model has no subtype classes.

The checkpoint is downloaded from the fixed Hugging Face revision and checked
against both its published byte size and SHA-256. The installer uses Python's
standard library, skips an already verified file, downloads to a temporary file,
and refuses to replace an existing file that does not match the pinned hash.

## Download and check the checkpoint

Install the application dependencies as described in the [README](../README.md).
Then, from the repository root in Windows PowerShell:

```powershell
Set-Location backend
python -m app.vision.download_model
python -m app.vision.smoke_model --device cpu
```

The install command stores the checkpoint in `backend/models/`. It prints the
verified path and hash. If a file with the target name already exists and does
not match, the command stops without modifying it; review or move that file
before retrying.

The smoke command loads the checkpoint through `ModelManager`, runs inference
after warm-up on a blank synthetic frame, and prints JSON with the loaded class
metadata, device, detector latency and whether any supported class was present.
No detection is expected on the blank frame. This checks loading and the output
contract, not detection accuracy.

## Load it in the application

Start the backend and frontend using the [README setup](../README.md). Open
**Settings → Model management**, stop any active source, select
`yolov11s-drone-detector.pt`, and choose **Load model**. The existing model
manager validates the `drone` class and uses the existing confidence, IoU,
processing width, FPS/frame-skip, device and tracking settings. The detector's
input `imgsz` remains the existing fixed value of 640; `max_det` follows the
existing maximum-object setting. No duplicate controls were added. The weight
file can also be loaded at startup by setting
`MODEL_PATH=yolov11s-drone-detector.pt` in the root `.env`; only a model basename
in the configured model directory is accepted.

The existing trusted `.pt` workflow applies: checkpoint files can contain
executable pickle data, so use the pinned download or another trusted source.
The API does not accept arbitrary local paths. Existing ONNX upload and custom
model loading remain available.

## Tests and real-video validation

From `backend/`, run the backend regression suite and focused download/model
integration tests:

```powershell
python -m pytest -q
```

The ordinary suite uses mocks and a generated ONNX fixture and does not download
the external weights. To run the real checkpoint smoke test against a local
video that you have rights to use, run from `backend/`:

```powershell
python -m app.vision.smoke_model --video ..\data\videos\your-drone-video.mp4 --frames 30 --device cpu
```

The video is read locally; it is not uploaded. The report includes resolution,
source FPS when available, class IDs/names, mean detector inference latency
after a warm-up frame, and whether any supported class was detected. Detection
presence on a particular clip is an observation, not an accuracy metric. To
measure end-to-end application FPS, load the model in Settings and run the video
through the application; use the dashboard's measured FPS. Detector latency
and application FPS are different measurements.

The committed `synthetic-drone-trajectories.mp4` is simulated and must not be
used to claim real-drone performance. No real-world accuracy, false-positive
rate, or GPU speed is established by the integration. CPU smoke validation is
available on the supported machine; GPU, Docker runtime, and real-footage
results depend on the operator's environment and input.

## Integration smoke result

On 11 December 2026, the pinned checkpoint loaded and ran on a Windows CPU
environment with Python 3.13.7, Ultralytics 8.4.164 and PyTorch 2.12.0+cpu. The
post-warm-up smoke used one blank 640×640 frame and measured 172.734 ms detector
latency for that sample. It reported class ID 0 / `drone` and no detection, as
expected for a blank frame. This one-frame software smoke is not a benchmark or
a real-video/application-FPS measurement; CUDA was unavailable.
