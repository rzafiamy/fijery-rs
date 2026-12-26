# fijery-rs

Background removal and object detection **on the phone, offline**: four small vision models in one 25.7 MB GGUF,
run by a small Rust engine (CPU, no ONNX Runtime, no ggml). *Fijery* is Malagasy for "gaze".

| task | model | input | network time |
|---|---|---|---|
| `fond`: background removal, any subject | U²-NetP | 320 | 1.1 to 1.8 s |
| `portrait`: one person close up, fine edges | MODNet | 512 | 1.1 to 1.7 s |
| `apercu`: one person, fast | SINet | 256 | 0.04 to 0.05 s |
| `objets`: 80 COCO classes | EfficientDet-Lite0 | 320 | 0.16 to 0.26 s |

Measured on a Snapdragon SM7150 phone, 2 threads on the fast cores; the range covers separate runs. Peak memory 170 to 220 MB.

- **One generic engine**: each model's graph is stored in the GGUF. A new model made of the same operations needs only the converter.
- **Checked against the originals**: largest error on the test photo 0.009 on a mask (0 to 1) against ONNX Runtime, 0.002 for EfficientDet against LiteRT.
- Mask edges follow the full-size photo (fast guided filter).
- The code comments and command names are in French.

## Model

Download `fijery.gguf` from [rleo/Fijery-GGUF](https://huggingface.co/rleo/Fijery-GGUF), or rebuild it from the original weights
(pinned and checksummed): `scripts/convert.sh`. It is not a llama.cpp model.

## Command line

Images are PPM (P6) in, PGM (P5) masks out.

```bash
cargo build --release
target/release/fijery models/fijery.gguf info
target/release/fijery models/fijery.gguf fond fond photo.ppm mask.pgm     # or portrait, apercu
target/release/fijery models/fijery.gguf objets photo.ppm 0.4
target/release/fijery models/fijery.gguf verifie models/ref               # against the references from convert.sh
target/release/fijery models/fijery.gguf mesure 5
```

The PC build has no hand-written SIMD and is only meant for tests.

## Android

```bash
ANDROID_NDK_HOME=… android/build.sh      # libfijery.so and the command line, arm64
```

Add `java/` and `libfijery.so` to the app. Put the model in `<external files>/fijery/fijery.gguf`, then an empty file `complet` next to it. Off the UI thread:

```java
Bitmap subject = Fijery.detoure(context, photo, Fijery.FOND);
List<Fijery.Objet> found = Fijery.objets(context, photo, .4f);   // o.nom(false): "dog"
```

The model is loaded on first use and its memory returned after two idle minutes. `android/test` runs the JNI bridge through `app_process`, without an app.

## Limits

- MODNet and SINet expect one person close to the camera; street scenes fail.
- Photos are stretched to a square before the network.
- F32 compute only: no fp16 arithmetic, no Winograd, no GPU.

## Licence

Code: Apache-2.0. The weights keep their own licences (Apache-2.0, and MIT for SINet): see [CREDITS.md](CREDITS.md).
