# Handwritten Digit Recognition - Streamlit Frontend

## 1. Required files

Keep these files in one folder:

- app.py
- requirements.txt
- handwritten_digit_cnn.keras  <-- your trained model file

The trained `.keras` model is not included because it belongs to your local training project.
Copy it from your existing `Handwritten_Digit_Recognition` project folder.

## 2. Open PowerShell in this folder

Activate your existing virtual environment if you want to reuse it:

```powershell
cd "C:\Users\Abdul Hannan\Desktop\Handwritten_Digit_Recognition"
.\.venv\Scripts\Activate.ps1
```

Copy `app.py` and `requirements.txt` into that folder, and make sure
`handwritten_digit_cnn.keras` is also there.

## 3. Install Streamlit

```powershell
python -m pip install -r requirements.txt
```

## 4. Start the frontend

```powershell
python -m streamlit run app.py
```

Browser URL:

http://localhost:8501

If the browser does not open automatically, copy the URL into Chrome.

## 5. Use the app

1. Upload a clear JPG or PNG image containing one handwritten digit.
2. Click **Predict Digit**.
3. Review the predicted digit, confidence, and probabilities.

## Important

- This app expects the CNN model trained for 28x28 grayscale MNIST images.
- The preprocessing attempts to support dark writing on a light background and light writing on a dark background.
- Confidence is the model's probability score, not a guarantee of correctness.
- For best results, upload one large, centered digit with a plain background.
