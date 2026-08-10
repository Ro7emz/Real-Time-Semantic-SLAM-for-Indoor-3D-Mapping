# Semantic segmentation models (Stage 9)

ONNX weight files are **not** committed. Place a local model here, for example:

```
models/semantic/segformer_b0_ade20k.onnx
```

## Recommended backend

Stage 9 uses **OpenCV DNN** (`cv::dnn::readNetFromONNX`) on CPU by default.
Rebuild OpenCV / vcpkg with the `dnn` feature enabled.

## Validated model (ADE20K 150-class)

**SegFormer-B0** fine-tuned on ADE20K / SceneParse150
(`nvidia/segformer-b0-finetuned-ade-512-512`, ONNX from Hugging Face
`optimum/segformer-b0-finetuned-ade-512-512`).

- Lightweight (~15 MB), 512×512 input, **150** logits.
- OpenCV 4.12 DNN requires a **static-shape** ONNX (dynamic `Shape` nodes fail).
  Export / simplify with fixed `pixel_values` = `[1, 3, 512, 512]` (e.g. `onnxsim`).
- Output logits are typically `[1, 150, 128, 128]` (stride 4); Stage 9 upsamples
  to the letterbox grid before unletterboxing.

Indoor-relevant ADE20K labels include wall, floor, chair, table, sofa, door,
windowpane, cabinet, bed, and similar furniture / structure classes.
Label names ship in `ade20k_labels.txt` (this folder).

## Expected I/O

- **Input:** RGB (BGR→RGB via `swap_rb`), letterboxed to `input_width` × `input_height`
  (default 512×512), then ImageNet `(x * blob_scale - mean) / std`.
- **Output:** class logits `[1, C, H, W]` with `C = 150` for ADE20K (H/W may be
  lower than the input), or a dense class-id map. The stage argmax-decodes,
  upsamples to the letterbox size if needed, and unletterboxes to the frame size.

## Example CLI

```powershell
.\build\bin\video_pipeline.exe data\raw\your_video.mp4 `
  --semantic --semantic-model models\semantic\segformer_b0_ade20k.onnx `
  --semantic-labels models\semantic\ade20k_labels.txt `
  --draw-semantic --display --semantic-interval 2
```

Do not commit `.onnx` files to this repository.
