# Con-Jen: Conjoined Twin Detection in Prenatal Ultrasounds

A deep learning medical computer vision pipeline designed to detect conjoined twins from prenatal ultrasound imagery.

## Overview
Early prenatal identification of conjoined twins is clinically critical for perinatal management and delivery planning, yet standardized automated computer vision baselines for this rare condition do not exist. **Con-Jen** explores deep classification workflows tailored to prenatal ultrasound scans under limited-data constraints.

## Methodology & Pipeline
- **Data Preprocessing:** Ultrasound image cleaning, resizing, normalization, and noise handling tailored to medical imaging artifacts.
- **Data Augmentation:** Domain-appropriate geometric and intensity transformations to improve generalization and mitigate class imbalance / limited sample sizes.
- **Model Architecture:** Deep convolutional neural network (CNN) / transfer learning classification pipeline implemented in Python.
- **Evaluation:** Evaluated with a primary focus on **diagnostic sensitivity (recall)** alongside precision, F1-score, and validation loss curves to minimize false negatives in clinical screening.

## Repository Structure
- `*.ipynb` - End-to-end Jupyter Notebook containing data preprocessing, augmentation, model training, and evaluation workflows.
- `README.md` - Project overview, methodology, and setup instructions.
- `requirements.txt` - Required libraries to launch the web interface.
- `app.py` - The web interface code.
- `ConJen_hdf5`

## Tech Stack
- **Language:** Python
- **Deep Learning & Vision:** TensorFlow / Keras, NumPy, OpenCV / PIL
- **Data Analysis & Visualization:** Pandas, Matplotlib, Scikit-learn

## How to Run
1. Clone the repository:
   ```bash
   git clone https://github.com
   cd Con-Jen
   ```
2. Open the Jupyter Notebook in Google Colab or JupyterLab and run the cells sequentially.

3. https://con-jen-mzpmtxmuktrkexvbboj6ms.streamlit.app/ — Streamlit web application for running inference on uploaded ultrasound images.

## Disclaimer
*This project is an exploratory academic research prototype and is not intended for strict clinical diagnosis.*
