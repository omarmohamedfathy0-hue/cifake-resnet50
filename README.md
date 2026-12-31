# CIFAKE · Real or synthetic?

Can a network distinguish real images from synthetic examples on CIFAKE? The experiment fine-tunes all layers of ResNet-50 and uses a two-layer projection head with batch normalization and dropout.

[Open the notebook](experiment.ipynb) · [Get the dataset on Kaggle](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images)

## Current evaluation · December 31, 2026

A local split audit found **378 exact RGB identities shared by the training and test directories**. The deployed ONNX sample scored 196/200 initially and **192/196 (97.96%)** after removing four overlapping cases and exact sample duplicates. The separate historical full-test result was 19,586/20,000 (97.93%); it was not rerun in full in this batch.

The local directory audit does not establish the training provenance of the original checkpoint. Previously evaluated test data and exact-match filtering do not establish performance on independent image sources. Full original training remains incomplete.

[Evaluation details and limitations](reports/current-evaluation/EVALUATION.md) · [Aggregate metrics](reports/current-evaluation/evaluation.json)

## Experiment record

The historical 20-epoch Kaggle run reported 97.93% test accuracy on 20,000 images. Read the current split-overlap warning above alongside this historical result. Best validation accuracy was 97.81% at epoch 18.

The saved log lists 80,000 training and 20,000 validation images. The checkpoint selected by validation accuracy reached a test loss of 0.0596. The chart uses the original notebook output. The revised notebook has separate output files for new runs.

![Training and validation accuracy by epoch](reports/accuracy.svg)

[Inspect the logged loss and accuracy values](reports/history.csv)

## How it works

| Stage | Design |
| --- | --- |
| Partition | Use a seeded permutation of the training folder to hold out 20% for validation. Leave the supplied test folder untouched until the best checkpoint is selected. |
| Images | Resize to 256 × 256, then take a random 224 × 224 crop for training. Random flips, rotation and color jitter vary the inputs. Evaluation uses a center crop. |
| Network | ResNet-50 with ImageNet V1 weights and a 512 → 128 → 2 classifier |
| Optimization | AdamW at 0.0001 and weight decay 0.001. Reduce the learning rate after validation loss plateaus. |
| Run | 20 epochs with a batch size of 32 and seed 42 |

## Run locally

Use Python 3.11 or 3.12 in a fresh virtual environment. From the repository root, install the dependencies and open the notebook.

```bash
python -m pip install -r requirements.txt
python -m jupyter lab experiment.ipynb
```

Download the linked dataset under its source terms and extract it into `data/`. The default `DATA_DIR` is `data`. Change it if the extracted folder is elsewhere. Each class folder must contain image files.

```text
data/
    train/{FAKE,REAL}/
    test/{FAKE,REAL}/
```

Run the cells in order. On Kaggle, import the notebook and attach the linked dataset. The notebook checks both common Kaggle mount paths. For a short first run, set `EPOCHS = 1` and use a small copy of the dataset with every class represented. A GPU is recommended for the full run. The first run downloads ImageNet weights unless PRETRAINED is set to False. Random initialization changes the experiment.

## Results from a new run

The notebook writes to `artifacts/cifake-resnet50/`. Change `OUT` before each run to keep earlier artifacts.

| File | Contents |
| --- | --- |
| `best.pt` | Model state, label order and selected epoch |
| `history.json` | Training and validation losses and accuracy fractions by epoch |
| `metrics.json` | Selected epoch, validation accuracy and held-out test results |
| `confusion.csv` | Counts by actual class in rows and predicted class in columns |

## Limits and next experiment

Upsampling small images can amplify artifacts. A high score on this split gives little evidence about images from new generators, cameras or compression settings. A next experiment would hold out an entire image source.

The repository contains code and documentation. Dataset files and trained weights are not distributed in this repository.

## Offline test

After installing the notebook dependencies, run `python smoke_test.py` from the repository root. The test generates small images in a temporary directory, trains for one CPU epoch, restores the best checkpoint and checks the split boundaries, loss, class order and confusion matrix. It requires no downloads and measures pipeline behavior only. The check uses randomly initialized weights.

## Local image demo

Install the app dependencies and point the demo at the trusted `best.pt` produced by the notebook. Running without `--weights` uses `artifacts/cifake-resnet50/best.pt`. The interface listens on localhost, runs on CPU and displays both uncalibrated scores. Only load model files you trust.

~~~bash
python -m pip install -r requirements-app.txt
python app.py
~~~

### Earlier detector versions

The three original image detector apps used different checkpoints. Choose the matching option and supply the file path. The app stops if the checkpoint is missing or incompatible. The v2 file contains a full ResNet object, so its loader allows specific PyTorch classes only when selected explicitly. The v1 option preserves the original 256-unit head and reversed class order. The v3 option loads its own weights.

~~~bash
python app.py --legacy v1 --weights ai_image_detector_weights.pth
python app.py --legacy v2 --weights ai_image_detector_v2.pth
python app.py --legacy v3 --weights ai_image_detector_v3_HD.pth
~~~

On a small local check of 20 real and 20 synthetic images, v2 classified all 40 correctly. The v1 and v3 variants each scored 20 out of 40. The v3 model assigned every example to the synthetic class. Treat these two variants as historical comparisons. This check does not establish generalization or reproduce the original Kaggle benchmark. None of the models can verify the authenticity of an arbitrary image.
