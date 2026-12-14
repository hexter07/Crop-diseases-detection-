# Crop Disease Prediction

A Streamlit web application that uses a trained TensorFlow/Keras CNN model to predict a crop-leaf class from an uploaded image.

## Project structure

```text
leaf-disease-prediction/
├── app.py
├── class_names.txt
├── requirements.txt
├── .python-version
├── .gitignore
├── README.md
└── models/
    └── leaf.h5
```

## Model details

The supplied `leaf.h5` model was inspected. Its saved architecture expects:

- Input image: `128 × 128 × 3` (RGB)
- Output: `38` classes
- Final activation: softmax

The app resizes images to 128 × 128 and currently scales pixel values to `[0, 1]` by dividing by 255.

**Important:** This normalization must match the preprocessing used during model training. If your training pipeline used a different preprocessing method, update the preprocessing section in `app.py`.

## Class-label order

`class_names.txt` contains 38 commonly used PlantVillage class labels as a starting point. The exact order cannot be confirmed from the `.h5` model alone. Replace/reorder these labels to match the `class_indices` mapping used by your training data generator. A wrong order can produce incorrect disease names even when the model prediction itself runs.

## Run locally

Python 3.11 is recommended for the pinned TensorFlow dependency.

1. Extract/clone this project.
2. Open a terminal in the project directory.
3. Create and activate a virtual environment (recommended):

   **Windows**
   ```bash
   py -3.11 -m venv .venv
   .venv\Scripts\activate
   ```

   **macOS/Linux**
   ```bash
   python3.11 -m venv .venv
   source .venv/bin/activate
   ```

4. Install dependencies:

   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

5. Start Streamlit:

   ```bash
   streamlit run app.py
   ```

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub.
2. In Streamlit Community Cloud, create an app from the repository.
3. Set the main file path to `app.py`.
4. Deploy.

The model file is included in this project archive. Keep `models/leaf.h5` in the repository when deploying.

## Limitations

- Predictions depend on the quality and scope of the model's training data.
- The displayed confidence is the model's softmax score, not a guarantee of correctness.
- This application is for educational/demo use and is not a substitute for expert agricultural advice.

## Original uploaded README

The accompanying uploaded `README.txt` described two light-background UI screenshots (`crop_disease_prediction_light1.jpg` and `crop_disease_prediction_light2.jpg`). Those image files were not included with the uploads, so they are not bundled here.
