# TinyML – Quantization & On-Device Execution

This notebook covers the second and third stages of a TinyML pipeline: converting a trained neural network to a format suitable for microcontrollers, quantizing it for efficiency, and deploying it on an Arduino Nano 33 BLE Sense.

## Overview

| Lab | Topic |
|-----|-------|
| Lab 2 | Model quantization (float → int8) using TensorFlow Lite |
| Lab 3 | Model export to C++ and on-device inference on Arduino |

The notebook builds on a gesture classification model trained in Lab 1 with [Edge Impulse](https://edgeimpulse.com/). The target classes are: **idle**, **circle**, **left-right**, and **up-down**.

---

## Pipeline

```
Edge Impulse Dataset
        ↓
Data Preprocessing (windowing + Z-score normalization)
        ↓
Conv1D Keras Model (training with early stopping)
        ↓
Model Evaluation (accuracy + confusion matrix)
        ↓
TFLite Conversion  ──→  Float model (.tflite)
                   ──→  Int8 quantized model (.tflite)
        ↓
C++ Library generation (xxd → .cc / .h)
        ↓
Arduino Inference (LSM9DS1 IMU + TFLite Micro)
```

---

## Contents

- **Setup** – dependency installation and imports (`tensorflow`, `keras`, `numpy`, `pandas`, `seaborn`, `cbor2`)
- **Data Loading** – imports CBOR-format sensor data exported from Edge Impulse, applies sliding window segmentation
- **Preprocessing** – optional Z-score normalization (mean/std computed on training split only)
- **Model Architecture** – 1D Convolutional Neural Network (Conv1D) matching the Edge Impulse raw-data preprocessing block
- **Training** – uses `EarlyStopping` callback (monitors `val_loss`, patience=10, restores best weights)
- **Evaluation** – test accuracy, confusion matrix heatmap, and accuracy comparison against Edge Impulse baseline
- **Quantization** – float32 TFLite conversion and full integer (int8) post-training quantization with a representative dataset
- **Model Comparison** – accuracy and file-size comparison across Keras, float TFLite, and int8 TFLite models
- **C++ Export** – `xxd`-based conversion to `.cc`/`.h` files consumable by Arduino / TFLite Micro
- **Arduino Deployment** – example Arduino sketch using `TFLite Micro`, `Arduino_LSM9DS1`, and the exported `gesture_model` library
- **Inference Benchmarking** – tasks for measuring and plotting on-device inference time statistics

---

## Requirements

### Python

```bash
pip install tensorflow>=2.3 matplotlib seaborn cbor2 scikit-learn pandas numpy
```

### Hardware (Lab 3)

- Arduino Nano 33 BLE Sense
- USB cable for flashing and serial monitoring

### Arduino Libraries

- `Arduino_LSM9DS1`
- `TensorFlow Lite Micro` (via Arduino Library Manager)

---

## Usage

1. **Prepare your dataset** – export your Edge Impulse project data and update `data_path` in the notebook.
2. **Configure labels** – set `labels` to match your gesture classes.
3. **Set window parameters** – match `window_size_ms` and `window_stride_ms` to your Edge Impulse project settings.
4. **Run Lab 2** – train and quantize the model; `.tflite` files will be saved locally.
5. **Run Lab 3** – generate the C++ library and flash the Arduino sketch.

---

## Outputs

| File | Description |
|------|-------------|
| `saved_model.keras` | Full Keras model |
| `model_float.tflite` | Float32 TFLite model |
| `model_int8.tflite` | Int8 quantized TFLite model |
| `model.cc` | Raw xxd C array |
| `gesture_model.h` / `gesture_model.cpp` | Arduino-ready C++ library |

---

## References

- [LiteRT (TFLite) Conversion Guide](https://ai.google.dev/edge/litert/models/convert_tf)
- [TFLite Post-Training Quantization](https://ai.google.dev/edge/litert/models/post_training_quantization)
- [TFLite Micro – Hello World Example](https://github.com/tensorflow/tflite-micro/tree/main/tensorflow/lite/micro/examples/hello_world)
- [Arduino – Get Started with Machine Learning](https://docs.arduino.cc/tutorials/nano-33-ble-sense/get-started-with-machine-learning)
- [Netron – Model Visualizer](https://netron.app/)
- [Edge Impulse](https://edgeimpulse.com/)

---

## Course Context

This notebook was developed as part of a university TinyML course (WS 24/25) at [ds-kiel](https://github.com/ds-kiel/TinyML-Labs). It is intended for educational purposes.
