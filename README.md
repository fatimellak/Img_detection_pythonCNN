# 🖼️ Real-Time Fruit Detection System (Apple & Banana CNN Classification)

An end-to-end Deep Learning system built using **PyTorch**, **OpenCV**, and **Selenium**. This project automates the entire machine learning lifecycle: scraping custom datasets from the web, training a custom Convolutional Neural Network (CNN) with PyTorch, and performing live, real-time image classification using a web camera.

---

## 🚀 Key Features

*   🕷️ **Automated Data Scraping:** Includes a Selenium and BeautifulSoup web scraper to crawl Google Images, dynamically scroll, and download training/testing images automatically.
*   🧠 **Custom Deep CNN Architecture:** A custom-designed Convolutional Neural Network implemented from scratch in PyTorch, featuring optimized feature extraction layers and binary class classification.
*   ⚡ **Real-Time Live WebCam Inference:** Employs OpenCV to stream live video, dynamically preprocess camera frames, perform high-speed model predictions, and print the identified class (`🍎 Apple` vs `🍌 Banana`) with real-time confidence scores.
*   💻 **Hardware Acceleration:** Native support for NVIDIA CUDA execution to leverage GPU power, falling back automatically to CPU if unavailable.

---

## 📂 Project Structure

The project is structured logically to separate concerns: data acquisition, training, and inference.

```directory
project_Img_detection_pythonCNN/
│
├── imageownoader2.py            # Automated web scraping script using Selenium and BeautifulSoup
├── imagenet_classes.txt         # Reference class list (optional utility)
│
└── python cnn/                  # Main core directory containing dataset and neural network code
    ├── cnn_fruit.py             # Custom CNN model architecture, training, and live inference
    ├── train/                   # Directory containing labeled training images
    │   ├── class1/              # 🍎 Apple training images
    │   └── class2/              # 🍌 Banana training images
    ├── test/                    # Directory containing labeled testing images
    │   ├── class1/              # 🍎 Apple testing images
    │   └── class2/              # 🍌 Banana testing images
    └── final/                   # Subdirectory reserved for final outputs and weights
```

---

## 📊 Technical Architecture & Workflow

Below is the workflow showing the data generation, training, and real-time prediction pipeline:

```mermaid
graph TD
    A[Google Images Search] -->|Selenium & BS4 scraper| B[Downloaded Raw Dataset]
    B -->|Organized into train & test folders| C[ImageFolder Datasets]
    C -->|Torchvision Transforms: Resize 64x64 & Tensor Convert| D[PyTorch DataLoader]
    D -->|Feed Batches of 32| E[Custom PyTorch CNN Training]
    E -->|Optimized via Adam & BCELoss| F[Trained Weights & Model]
    G[Live USB/Web Camera] -->|Capture Video Frame with OpenCV| H[Convert BGR to RGB PIL Image]
    H -->|Transform to 64x64 Tensor| I[Forward Pass through Model]
    I -->|Sigmoid Output Value| J{Threshold Classifier}
    J -->|< 0.3| K[🍎 Apple + Confidence %]
    J -->|> 0.7| L[🍌 Banana + Confidence %]
    J -->|0.3 - 0.7| M[🤷 Unknown / Nothing]
```

---

## 🧠 Neural Network Layer Breakdown

The model is custom-designed for efficient classification of $64 \times 64$ RGB images. Here is the architectural pipeline tracing output dimensions:

| Layer Type | Input Channels/Nodes | Output Channels/Nodes | Kernel & Stride | Output Activation Map Size |
| :--- | :--- | :--- | :--- | :--- |
| **Input Image** | 3 (RGB) | - | - | $3 \times 64 \times 64$ |
| **Conv2D (1)** | 3 | 32 | $3 \times 3$, Stride 1 | $32 \times 62 \times 62$ |
| **ReLU (1)** | 32 | 32 | - | $32 \times 62 \times 62$ |
| **MaxPool2D (1)** | 32 | 32 | $2 \times 2$, Stride 2 | $32 \times 31 \times 31$ |
| **Conv2D (2)** | 32 | 32 | $3 \times 3$, Stride 1 | $32 \times 29 \times 29$ |
| **ReLU (2)** | 32 | 32 | - | $32 \times 29 \times 29$ |
| **MaxPool2D (2)**| 32 | 32 | $2 \times 2$, Stride 2 | $32 \times 14 \times 14$ |
| **Flatten** | $32 \times 14 \times 14$ | 6272 | - | $6272$ |
| **Linear (1)** | 6272 | 128 | - | $128$ |
| **ReLU (3)** | 128 | 128 | - | $128$ |
| **Linear (2)** | 128 | 1 (Binary) | - | $1$ |
| **Sigmoid** | 1 | 1 | Probability | $1$ (Value between 0 and 1) |

---

## 🛠️ Requirements & Setup

### 1. Prerequisites
Ensure you have **Python 3.8+** installed. You will also need **Google Chrome** or **Microsoft Edge** to run the web scraper.

### 2. Download WebDriver
For the automated downloader script, ensure you have the appropriate browser driver matching your browser version (e.g., `chromedriver.exe` placed at `C:\chromedriver.exe` or updated in the `imageownoader2.py` source code).

### 3. Installation
Install all required libraries using standard `pip`:

```bash
pip install torch torchvision opencv-python pillow selenium beautifulsoup4
```

---

## 💻 How to Run the Project

### Phase 1: Automated Image Scraping
Execute the image downloader script to query Google Images and gather datasets:
```bash
python imageownoader2.py
```
*This will open Chrome/Edge automatically, search for "banana apple images", scroll 5 times down the page, extract image urls, and save them in the directory.*

### Phase 2: Data Organization
Manually distribute your downloaded images into the following folder structure to train the binary classifier:
*   **Apples:** Put inside `python cnn/train/class1` and `python cnn/test/class1`
*   **Bananas:** Put inside `python cnn/train/class2` and `python cnn/test/class2`

### Phase 3: CNN Training & Real-Time Classification
Run the main script to train the model and launch your web camera:
```bash
python "python cnn/cnn_fruit.py"
```

1.  **Training Stage:** The script will first load your dataset, print the detected class labels, and train the CNN for 5 epochs on your GPU or CPU. The loss value will decrease at each epoch.
2.  **Inference Stage:** Once training concludes, your webcam window will open automatically. Face your web camera towards an **Apple** or a **Banana** to see the predictions print live in your console with confidence percentages!
3.  **To Exit:** Select the OpenCV window displaying the webcam feed and press the **`q`** key on your keyboard.

---

## 📝 Code Implementation Details

### `imageownoader2.py`
This script uses **Selenium Webdriver** in combination with **BeautifulSoup** to query Google Images, automatically scroll the window via Javascript injection (`window.scrollTo`), and retrieve source URLs starting with `http` to prevent raw Base64 data issues. It uses `urllib.request.urlretrieve` to download each image in succession.

### `cnn_fruit.py`
*   **Data Augmentation & Scaling:** Image transformations scale incoming frames or static files to $64 \times 64$ pixels, normalize them, and map them to PyTorch tensors.
*   **Training Loop:** Employs **Binary Cross-Entropy Loss (`nn.BCELoss`)** and the **Adam Optimizer** (learning rate: `0.001`), running for 5 training epochs.
*   **Camera Processing:** Captures video stream using OpenCV's `cv2.VideoCapture(0)`. Converts the standard OpenCV BGR array format to RGB, instantiates a PIL Image, applies the neural network transformation, and performs a rapid forward-pass through the trained CNN model.
*   **Sigmoid Thresholding:**
    *   $\text{Value} < 0.3 \Rightarrow$ Classifies as **Apple** with a calculated confidence percentage of $(1 - \text{output\_val}) \times 100\%$.
    *   $\text{Value} > 0.7 \Rightarrow$ Classifies as **Banana** with a confidence of $\text{output\_val} \times 100\%$.
    *   $0.3 \le \text{Value} \le 0.7 \Rightarrow$ Classifies as **Unknown/Nothing** to prevent false positives when nothing is shown in front of the lens.

---

## 🎓 Academic / Project Attribution
*   **Frameworks:** PyTorch (Deep Learning), OpenCV-Python (Computer Vision)
*   **Methods:** Automated Web Scraping, Binary Convolutional Neural Network Classifiers, Real-Time Video Processing.
*   **Created For:** Graduation Project / PFE (Projet de Fin d'Études).
