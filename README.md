# Handwritten Digit Recognition Using CNN

A Deep Learning project that recognizes handwritten digits (0–9) using a Convolutional Neural Network (CNN) trained on the MNIST dataset.

## Features

- Handwritten digit recognition (0–9).
- CNN-based deep learning model.
- Image upload and prediction.
- Prediction confidence score.
- User-friendly frontend.
- Image preprocessing for better recognition.

## Technologies Used

- Python
- TensorFlow / Keras
- NumPy
- Matplotlib
- Flask / Streamlit (depending on the frontend version)
- HTML, CSS, JavaScript (if using the web frontend)
- Jupyter Notebook

## Project Structure

```text
Handwritten-Digit-Recognition/
│
├── app.py
├── requirements.txt
├── handwritten_digit_cnn.keras
├── model-training.ipynb
├── templates/
├── static/
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/Abdulwahab063/Handwritten-Digit-Recognition.git
cd Handwritten-Digit-Recognition
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Project

Run the frontend using the command appropriate to your application:

For Flask:

```bash
python app.py
```

For Streamlit:

```bash
streamlit run app.py
```

## How It Works

1. User uploads a handwritten digit image.
2. The image is converted into grayscale.
3. The image is resized to 28×28 pixels.
4. The CNN model processes the image.
5. The model predicts the digit from 0 to 9.
6. The application displays the prediction and confidence score.

## Dataset

MNIST handwritten digit dataset containing 70,000 grayscale images of handwritten digits.

## Author

Abdul Wahab

## Repository

https://github.com/Abdulwahab063/Handwritten-Digit-Recognition
