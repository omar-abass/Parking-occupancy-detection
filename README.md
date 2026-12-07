# Parking Occupancy Detection

Classical image processing pipeline that decides, from a single still image of a parking lot, which spots are **empty** and which are **occupied**, then counts the free ones. No deep learning, no extra sensors, just one camera and OpenCV.

> Image Processing course project.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-image%20processing-green)
![scikit-learn](https://img.shields.io/badge/scikit--learn-SVM-orange)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

<!-- Add a demo image here once the demo is ready:
![Demo](results/figures/demo_example.png)
-->

## Overview

Parking Guidance and Information (PGI) systems help drivers find free spots. Sensor-based solutions need hardware and regular maintenance for every single spot. Computer vision is a cheaper alternative: one camera can monitor a whole lot.

This project takes the classical route. The idea comes from first principles:

- An **empty spot** is mostly flat asphalt: few edges, uniform texture, low color variation.
- A **car** adds many edges (body lines, windows, wheels), repeating texture, and color.

The pipeline turns those differences into numbers (features), and a simple classifier draws the line between the two classes.

## Pipeline

```
Full image + spot polygons
  -> enhance (CLAHE)
  -> crop each spot (perspective warp, 64x64)
  -> segmentation inside the crop (Canny + morphology + connected components)
  -> features (edge density, intensity stats, LBP, HSV, HOG, blob ratio)
  -> classifier (threshold baseline, then SVM)
  -> label per spot -> colored overlay + free-spot count
```

| Step | What it does | Course topic |
|---|---|---|
| Acquisition | Load image and spot polygons, scale normalized coordinates by the real image size, drop `unknown` spots | Image acquisition |
| Enhancement | CLAHE on the L channel (LAB), Gaussian blur | Image enhancement |
| Spot extraction | Perspective warp of each rotated spot into a fixed 64x64 crop | Region of interest |
| Segmentation | Canny edges, morphological closing, connected components, blob area ratio | Segmentation, morphology |
| Features | Edge density, intensity stats, LBP histogram, HSV stats, HOG | Representation and description |
| Classification | Threshold baseline on edge density, RBF SVM tuned with GroupKFold | Object recognition |
| Output | Green polygons on empty spots, red on occupied, "Free: X / Total" | |

## Dataset

**PKLot** (Almeida et al., 2015, *Expert Systems with Applications*), licensed CC BY 4.0.

- 12,416 images from 3 parking lots: PUCPR, UFPR04, UFPR05
- Sunny, cloudy and rainy conditions, daytime only
- About 695,900 labeled spots, each with a polygon and an occupied / not occupied label

This project uses a subset (about 400-500 images per lot, spread across days and weather types), loaded from Hugging Face through FiftyOne (`Voxel51/PKLot`). The data is not stored in this repo.

## Evaluation Protocol

Splits are made **by lot or by day, never randomly by image**. Consecutive frames are almost identical, so a random split leaks data and gives fake accuracy.

| Run | Train | Test |
|---|---|---|
| R1 | PUCPR | UFPR04 |
| R2 | PUCPR | UFPR05 |
| R3 | UFPR04 | PUCPR |
| R4 | UFPR05 | PUCPR |
| R5 (in-lot) | Early days of one lot | Later days of the same lot |

R1-R4 are cross-lot tests and give the most honest numbers.

**Metrics:** accuracy, precision, recall, F1, confusion matrix, per-lot and per-weather breakdowns, and the average absolute error of the free-spot count per image.

## Experiments

| ID | Features | Classifier | CLAHE |
|---|---|---|---|
| E1 | Edge density | Threshold | Yes |
| E2 | LBP | SVM | Yes |
| E3 | HOG | SVM | Yes |
| E4 | All features | SVM | Yes |
| E5 | All features | SVM | No |
| E6 | All features | Random Forest | Yes |

## Results

Cells are F1 scores. To be filled in when the experiments finish.

| ID | R1 | R2 | R3 | R4 | R5 |
|---|---|---|---|---|---|
| E1 | | | | | |
| E2 | | | | | |
| E3 | | | | | |
| E4 | | | | | |
| E5 | | | | | |
| E6 | | | | | |

## Project Structure

```
Parking-occupancy-detection/
├── README.md
├── requirements.txt
├── .gitignore
├── data/                   crops and crops.csv (not tracked by Git)
├── notebooks/
│   ├── 01_load_and_check.ipynb
│   ├── 02_build_crops.ipynb
│   ├── 03_features_baseline.ipynb
│   ├── 04_svm_and_cross_lot.ipynb
│   ├── 05_error_analysis.ipynb
│   └── 06_demo_overlay.ipynb
├── src/
│   ├── config.py           constants: seed, crop size, paths
│   ├── data.py             dataset loading and sampling
│   ├── preprocess.py       CLAHE enhancement
│   ├── crops.py            order_points, crop_spot
│   ├── features.py         edge density, LBP, HSV, HOG, blob ratio
│   ├── models.py           threshold baseline, SVM training
│   ├── evaluate.py         metrics, confusion matrix, count error
│   └── demo.py             draw results on the full image
├── results/
│   ├── figures/
│   ├── tables/
│   └── models/             saved models (not tracked by Git)
└── report/
```

Notebooks are for exploring and showing results. Reusable functions live in `src/`.

## Getting Started

### 1. Clone

```bash
git clone https://github.com/omar-abass/Parking-occupancy-detection.git
cd Parking-occupancy-detection
```

### 2. Create the environment

```bash
conda create -n ip-parking python=3.11 -y
conda activate ip-parking
pip install -r requirements.txt
```

Check that it works:

```bash
python -c "import cv2, skimage, sklearn, fiftyone; print(cv2.__version__, skimage.__version__, sklearn.__version__)"
```

> PKLot is about 4 GB. Keep at least 10 GB of free disk space for the download and the crops.

### 3. Run

Run the notebooks in order from the project root:

```bash
jupyter notebook
```

1. `01_load_and_check`: load the sample and draw polygons on one image
2. `02_build_crops`: sample images, enhance, crop every spot, build `crops.csv`
3. `03_features_baseline`: features and the threshold baseline
4. `04_svm_and_cross_lot`: SVM tuning and cross-lot runs
5. `05_error_analysis`: wrong predictions grouped by cause
6. `06_demo_overlay`: full-image demo with colored spots and free-spot count

## Tech Stack

- **Python 3.11**
- **OpenCV** for CLAHE, perspective warp, Canny, morphology, connected components
- **scikit-image** for LBP and HOG
- **scikit-learn** for SVM, Random Forest, GroupKFold, metrics
- **NumPy, Pandas, Matplotlib** for data and plots
- **FiftyOne** for loading PKLot from Hugging Face

## Limitations

- Daytime images only, 3 lots, fixed cameras
- Needs the spot positions (polygons) to crop each spot, they are not detected automatically
- Sensitive to strong shadows, wet asphalt reflections, and partly visible cars
- Accuracy usually drops on lots the model was not trained on, which is why cross-lot tests are the main numbers

## Future Work

- Automatic detection of spot positions
- Better shadow handling
- Comparison against a deep learning baseline (small CNN or YOLO) on the same splits

## Authors

- **Omar Abass**: [@omar-abass](https://github.com/omar-abass)
- **Mahmoud Sayed**: [@Mahmoud7111](https://github.com/Mahmoud7111)

## Acknowledgments

- Almeida, P. R. L., Oliveira, L. S., Britto Jr., A. S., Silva Jr., E. J., Koerich, A. L. (2015). *PKLot: A robust dataset for parking lot classification.* Expert Systems with Applications.

## License

Released under the MIT License.
