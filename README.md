# Lung and Colon Cancer Classification Using CNN

## Project Overview

This project uses a **Convolutional Neural Network (CNN)** to classify lung and colon histopathological images into five different tissue classes.

The model identifies the specific tissue or cancer type and additionally groups the prediction into two broader categories:

- **Benign:** Non-cancerous tissue.
- **Malignant:** Cancerous tissue.

The project also uses **Grad-CAM (Gradient-weighted Class Activation Mapping)** to generate visual heatmaps that highlight image regions contributing to the model's prediction.

This project is developed for educational and research purposes to explore deep learning, medical image classification, and model interpretability.

## Classification System

The model performs five-class classification and maps each predicted class to a broader medical category.

### 1. Five-Class Classification

| Class Name | Description | Category |
|---|---|---|
| `colon_aca` | Colon Adenocarcinoma | Malignant |
| `colon_n` | Colon Benign Tissue | Benign |
| `lung_aca` | Lung Adenocarcinoma | Malignant |
| `lung_n` | Lung Benign Tissue | Benign |
| `lung_scc` | Lung Squamous Cell Carcinoma | Malignant |

### 2. Broader Classification Categories

**Benign**
- Colon Benign Tissue (`colon_n`)
- Lung Benign Tissue (`lung_n`)

**Malignant**
- Colon Adenocarcinoma (`colon_aca`)
- Lung Adenocarcinoma (`lung_aca`)
- Lung Squamous Cell Carcinoma (`lung_scc`)


## Project Objectives

- Develop a CNN model for lung and colon histopathological image classification.
- Identify five different tissue classes.
- Map the predicted class into Benign or Malignant categories.
- Apply image preprocessing and data augmentation.
- Evaluate model performance using standard classification metrics.
- Implement Grad-CAM to visualize important image regions.
- Generate prediction results for new image files.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| TensorFlow | Deep learning framework |
| Keras | CNN model development |
| OpenCV | Image processing and visualization |
| NumPy | Numerical operations |
| Matplotlib | Training graphs and visualizations |
| Seaborn | Confusion matrix visualization |
| Scikit-learn | Dataset splitting and evaluation |

## CNN Model Architecture

The project uses a custom Convolutional Neural Network.

The architecture consists of:

1. **Input Layer:** Accepts RGB images of size 128 × 128.
2. **Convolutional Layer 1:** 32 filters with ReLU activation.
3. **MaxPooling Layer 1:** Reduces spatial dimensions.
4. **Convolutional Layer 2:** 64 filters with ReLU activation.
5. **MaxPooling Layer 2:** Reduces spatial dimensions.
6. **Convolutional Layer 3:** 128 filters with ReLU activation.
7. **MaxPooling Layer 3:** Further reduces spatial dimensions.
8. **Flatten Layer:** Converts feature maps into a one-dimensional vector.
9. **Dense Layer:** 128 neurons with ReLU activation.
10. **Dropout Layer:** Dropout rate of 0.5 to reduce overfitting.
11. **Output Layer:** Five neurons with Softmax activation.

### Model Configuration

| Parameter | Value |
|---|---|
| Input Image Size | 128 × 128 × 3 |
| Batch Size | 32 |
| Convolution Filters | 32, 64, 128 |
| Dense Neurons | 128 |
| Dropout | 0.5 |
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Loss Function | Categorical Crossentropy |
| Activation Function | ReLU, Softmax |
| Output Classes | 5 |

## Dataset Download

This project uses the **LC25000 – Lung and Colon Cancer Histopathological Image Dataset**.

The dataset contains 25,000 histopathological images across five classes, with 5,000 images per class.

### Download Link

**Kaggle:** [Lung and Colon Cancer Histopathological Images](https://www.kaggle.com/datasets/andrewmvd/lung-and-colon-cancer-histopathological-images)

### Dataset Classes

- `colon_aca` – Colon Adenocarcinoma
- `colon_n` – Benign Colon Tissue
- `lung_aca` – Lung Adenocarcinoma
- `lung_n` – Benign Lung Tissue
- `lung_scc` – Lung Squamous Cell Carcinoma

### Dataset Directory Structure

After downloading and extracting the dataset, organize the folders as follows:

```text
data/
└── raw/
    └── lung_colon_image_set/
        ├── colon_image_sets/
        │   ├── colon_aca/
        │   └── colon_n/
        │
        └── lung_image_sets/
            ├── lung_aca/
            ├── lung_n/
            └── lung_scc/
```

**Important:** Ensure the folder names match the paths specified in `config.py`. The dataset is not included in this repository due to its large size. Download it separately using the Kaggle link above.

## Dataset Preparation

The `prepare_data.py` script divides the images into three subsets:

| Dataset | Percentage | Images per Class* |
|---|---:|---:|
| Training | 70% | 3,500 |
| Validation | 20% | 1,000 |
| Testing | 10% | 500 |

*These counts apply when each source class contains 5,000 images.*

### Data Augmentation

The training dataset uses the following augmentation techniques:

- Rescaling pixel values between 0 and 1.
- Rotation up to 20 degrees.
- Zoom range of 0.2.
- Horizontal flipping.
- Vertical flipping.

These techniques help the model learn different visual variations during training.

## Grad-CAM Visualization

Grad-CAM is implemented to help interpret CNN predictions.

It generates a heatmap highlighting regions of an input image that contribute to the predicted class.

The prediction process:

1. Load an input image.
2. Resize the image to the model's required input dimensions.
3. Normalize pixel values.
4. Generate class probabilities.
5. Identify the predicted class.
6. Map the predicted class to Benign or Malignant.
7. Generate the Grad-CAM heatmap.
8. Overlay the heatmap on the original image.
9. Save the processed prediction image.

## Project Structure

```text
Lung_and_Colon_Classification_Using_CNN/
│
├── config.py
├── prepare_data.py
├── train.py
├── evaluate.py
├── predict.py
├── requirements.txt
├── README.md
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│
├── outputs/
│   ├── training_history.png
│   └── predictions/
│
└── Results_After_Each_File/
```

**Note:** The dataset and trained model files are not necessarily included in the GitHub repository.

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/SiddheshPardale/Lung_and_Colon_Classification_Using_CNN-.git
```

### 2. Navigate to the Project Directory

```bash
cd Lung_and_Colon_Classification_Using_CNN-
```

### 3. Create a Virtual Environment

```bash
python -m venv LCenv
```

### 4. Activate the Virtual Environment

For Windows PowerShell:

```powershell
.\LCenv\Scripts\Activate.ps1
```

For Windows Command Prompt:

```cmd
LCenv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

## Execution

Run the project scripts in the following order.

### Step 1: Prepare the Dataset

```bash
python prepare_data.py
```

This script divides the raw images into training, validation, and testing folders.

### Step 2: Train the CNN Model

```bash
python train.py
```

This script trains the CNN model, saves the best model checkpoint, and generates training accuracy and loss graphs.

### Step 3: Evaluate the Model

```bash
python evaluate.py
```

This script evaluates the trained model using the test dataset and generates classification metrics and a confusion matrix.

### Step 4: Predict New Images

Place new images inside the configured `NEW_IMAGES_DIR` directory.

Run:

```bash
python predict.py
```

To predict a single image:

```bash
python predict.py path/to/image.jpg
```

The prediction results and Grad-CAM visualizations are saved in:

```text
outputs/predictions/
```

## Sample Prediction Output

```text
Image: sample.jpg

Predicted Class : lung_aca
Medical Type    : Lung Adenocarcinoma
Category        : Malignant
Confidence      : 96.45%
```

The confidence value above is an illustrative example, not a verified model result.

## Model Evaluation

The model is evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- Classification Report
- Test Loss

Training and validation accuracy and loss curves are also generated to observe model learning behavior.

Actual evaluation results should be added here after running `evaluate.py`.

## Key Features

- Five-class lung and colon tissue classification.
- Two broader categories: Benign and Malignant.
- Custom CNN architecture.
- Image preprocessing and augmentation.
- Model evaluation using classification metrics.
- Grad-CAM heatmap visualization.
- Prediction on new images.
- Automatic saving of prediction results.

## Learning Outcomes

Through this project, I explored:

- CNN architecture and image classification.
- TensorFlow and Keras model development.
- Histopathological image preprocessing.
- Data augmentation and dataset splitting.
- Model training and evaluation.
- Grad-CAM and model interpretability.
- OpenCV-based image visualization.

## Future Improvements

- Experiment with different CNN architectures.
- Improve prediction reliability and model calibration.
- Develop a user-friendly web interface for image upload and prediction.
- Expand the dataset with additional tissue classes, including a separately defined normal class.

## Disclaimer

This project is developed for educational and research purposes only.

The model is not clinically validated and must not be used as a substitute for professional medical diagnosis, medical advice, or examination by qualified healthcare professionals.

## Author

**Siddhesh Pardale**

B.Tech Computer Science and Engineering

GitHub: [SiddheshPardale](https://github.com/SiddheshPardale)
