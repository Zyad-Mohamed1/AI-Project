# Waste and Recycling Classification

Classifies a photo of a waste item into one of 12 classes, so it can be sorted into the right recycling stream.
We compare five pretrained CNNs with two baselines trained from scratch, explain the predictions with Grad-CAM,
and serve the models through a FastAPI backend, a web page and a live webcam client.

**Classes:** battery, biological, brown-glass, cardboard, clothes, green-glass, metal, paper, plastic, shoes, trash, white-glass

## Dataset

[Garbage Classification (12 classes)](https://www.kaggle.com/datasets/mostafaabla/garbage-classification) from Kaggle, 15,515 photos.
Our variant removes duplicate photos and photos that carry two different labels. The split is 70% training, 15% validation and
15% test, stratified by class with seed 42, and is stored in `data/splits.csv`. Every model uses this file.

![Images per class](docs/figures/class_distribution.png)

## Method

| Step | Choice |
|---|---|
| Preprocessing | resize to 256x256, OpenCV CLAHE on the lightness channel, centre crop to 224x224, ImageNet normalisation |
| Augmentation | rotation, random crop, horizontal flip, brightness / contrast / saturation (training images only) |
| Class imbalance | loss weighted by inverse class frequency |
| Baselines | MLP and a four-block custom CNN, trained from scratch |
| Pretrained models | MobileNetV2, EfficientNetB0, ResNet50, DenseNet121, ConvNeXt-Tiny |
| Training | 5 epochs of feature extraction, a 4-trial tuning grid, then up to 12 epochs of fine-tuning with early stopping |
| Fair comparison | same split, seed (42), batch size (32), image size and epoch budget for all five models |
| Model selection | validation macro F1; the test set is used once per model, for the final numbers |

## Results

<!-- RESULTS:START -->
Trained on Tesla T4. Test set: 2319 images.

| Model | Accuracy | Precision | Recall | F1 (macro) | Params (M) | Size (MB) | Training (min) | Inference GPU (ms) | Inference CPU (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ConvNeXt-Tiny | 98.10% | 0.9745 | 0.9787 | 0.9765 | 27.83 | 111.3 | 21.9 | 5.7 | 145.8 |
| EfficientNetB0 | 97.80% | 0.9707 | 0.9721 | 0.9713 | 4.02 | 16.3 | 22.1 | 7.8 | 39.8 |
| DenseNet121 | 97.28% | 0.9629 | 0.9645 | 0.9633 | 6.97 | 28.2 | 21.2 | 13.8 | 99.1 |
| ResNet50 | 97.07% | 0.9625 | 0.9636 | 0.9628 | 23.53 | 94.3 | 20.6 | 5.9 | 114.5 |
| MobileNetV2 | 96.33% | 0.9489 | 0.9541 | 0.9507 | 2.24 | 9.1 | 19.8 | 6.5 | 37.2 |
| Custom CNN (baseline) | 73.26% | 0.6879 | 0.7084 | 0.6883 | 0.39 | 1.6 | 21.4 | 0.8 | 33.0 |
| MLP (baseline) | 60.28% | 0.5238 | 0.5688 | 0.5316 | 6.43 | 25.7 | 20.9 | 0.5 | 2.5 |

- **Best quality: ConvNeXt-Tiny** - validation macro F1 0.9793, test macro F1 0.9765, test accuracy 98.10% (95% margin ±0.56%).
- **Transfer learning pays off:** the best baseline reaches macro F1 0.6883, so ConvNeXt-Tiny is +0.2881 ahead.
- **Fastest: MobileNetV2** - 37 ms per image on the CPU, against 146 ms for ConvNeXt-Tiny; its macro F1 is 0.9507.
- **Smallest: MobileNetV2** - 9 MB, against 111 MB for ConvNeXt-Tiny.
- **Inside the margin of error of the best model:** EfficientNetB0. For these models size and speed should decide, not the last decimal of the accuracy.
- **Our choice:** ConvNeXt-Tiny where accuracy matters most (the API), MobileNetV2 where speed matters most (the live webcam).

### Quantization

| Version | Size (MB) | CPU time, 1 image (ms) | Test accuracy | Test macro F1 |
| --- | --- | --- | --- | --- |
| ONNX 32-bit | 111.8 | 98.7 | 98.10% | 0.9765 |
| ONNX int8 dynamic | 33.9 (-70%) | 101.5 (0.97x speed) | 98.06% (-0.04 points) | 0.9756 |
| ONNX int8 static | 28.3 (-75%) | 119.9 (0.82x speed) | 97.89% (-0.22 points) | 0.9730 |
| ONNX int8 weights, 16-bit activations | 28.4 (-75%) | 312.4 (0.32x speed) | 98.10% (+0.00 points) | 0.9765 |

Quantized version of **ConvNeXt-Tiny**: *ONNX int8 static*. Size 111.8 → 28.3 MB, CPU time 98.7 → 119.9 ms per image, test accuracy 98.10% → 97.89%.
<!-- RESULTS:END -->

![Macro F1 of all models](docs/figures/comparison_f1.png)
![Quality, size and speed](docs/figures/comparison_tradeoffs.png)
![F1 per class](docs/figures/comparison_per_class.png)

### Explainability

Grad-CAM for MobileNetV2, on correct predictions and on its most confident mistakes. The same figures for the other models are in `docs/figures/`.

![Correct predictions](docs/figures/mobilenet_v2_gradcam_correct.png)
![Wrong predictions](docs/figures/mobilenet_v2_gradcam_wrong.png)

## Setup

Python 3.11 or newer. Run every command from the project root.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
source .venv/bin/activate         # Linux / macOS
pip install -r requirements.txt
```

### Run the notebooks

Training needs a GPU. On a free Colab T4, open `run_on_colab.ipynb` and follow its three steps.

On any other machine with a GPU, download the data and run the notebooks in order, 00 to 06:

```bash
python data/download_data.py
jupyter lab
```

### Run the API and the web page

```bash
python -m uvicorn api.app:app
```

Then open <http://127.0.0.1:8000> for the web page, or <http://127.0.0.1:8000/docs> to test the API on its own.
The web page (`frontend/web/index.html`) is one HTML file with no libraries, so it also works offline.
`/docs` works offline too: Swagger UI 5.36.0 is kept in `api/static/swagger-ui/` instead of being loaded from a CDN.
It has three views:

- **Smart Scanner**: upload a photo and get the class, the recycling bin, the top 3, the inference time and a Grad-CAM heat map.
- **Live Vision HUD**: the laptop webcam in the browser, with FPS, latency and a log of sorted items.
- **Model Arena**: two models on the same photo, side by side, to show the trade-off between accuracy, speed and size.

| Endpoint | Purpose |
|---|---|
| `GET /health` | service status, the loaded models with their size and test accuracy |
| `POST /predict` | form fields `file` (the image), `model` and `gradcam` (`true`/`false`); returns the top 3 classes, the bin, the inference time, the model size and the Grad-CAM heat map |

To try it quickly, use the photos in `data/samples/`: one test photo per class that all five pretrained models classify correctly,
and `not_an_image.txt`, which shows the error for a file that is not a photo.

`model` can be `mobilenet_v2`, `efficientnet_b0`, `resnet50`, `densenet121`, `convnext_tiny` or `quantized` (shown in the web page as "ConvNeXt-Tiny int8 (ONNX)").
Grad-CAM works with the five PyTorch models, not with the quantized ONNX model.

### Run the live webcam in an OpenCV window

```bash
python -m frontend.webcam
```

Hold an item inside the square. Press `M` to change the model and `Q` to quit. The webcam does not need the API.

## Repository

```
data/        download script, splits.csv, and samples/ (one test photo per class, for a quick try)
notebooks/   00 data and baselines, 01-05 one notebook per model, 06 comparison and quantization
models/      trained weights, quantized ONNX model, class names
api/         FastAPI backend, with a local copy of Swagger UI in api/static
frontend/    web page (web/index.html) and OpenCV webcam client
docs/        figures and result files
```

## Team

| Member | Model | Other work |
|---|---|---|
| Zyad Mohamed Abdelrazek | ConvNeXt-Tiny (`05`) | comparison, error analysis, ONNX export and quantization (`06`); FastAPI backend (`api/`), web page and live webcam (`frontend/`), README |
| Sondos Saeed Elsaid | ResNet50 (`03`) | |
| Shahd Mohamed Abdallah | EfficientNetB0 (`02`) | |
| Saied | MobileNetV2 (`01`) | data cleaning, split, preprocessing, MLP and custom CNN baselines (`00`) |
| Zainab Abdo Mohamed | DenseNet121 (`04`) | |
