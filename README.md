# Crop Recommender

This is a machine learning-based web application that predicts the most suitable crop to cultivate based on soil and environmental parameters. It utilizes a Support Vector Machine (SVM) model to provide recommendations.

## Live Demo

[Try the Crop Recommender](https://crop-recommender-r5ag.onrender.com)

## Features

- **Crop Prediction**: Predicts from a list of 22 different crops including Apple, Banana, Coffee, Cotton, Rice, Maize, etc.
- **Web Interface**: Simple and intuitive web interface built with Flask and HTML/CSS.
- **Model Training**: Includes a training script (`train.py`) to easily retrain the model with cross-validation and hyperparameter tuning.

## Environmental Parameters

The model considers the following features to make a prediction:
- **N**: Ratio of Nitrogen content in soil
- **P**: Ratio of Phosphorous content in soil
- **K**: Ratio of Potassium content in soil
- **temperature**: Temperature in Celsius
- **humidity**: Relative humidity in %
- **ph**: pH value of the soil
- **rainfall**: Rainfall in mm

## Technologies Used

- **Python**
- **Flask**: Web framework
- **Scikit-Learn**: Machine learning library used for SVM
- **Pandas & NumPy**: Data processing and manipulation
- **HTML/CSS**: Frontend UI

## Installation and Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/yaswanthpusuluri/Crop-Recommender.git
   cd Crop-Recommender
   ```

2. **Create a virtual environment (optional but recommended):**
   ```bash
   python -m venv venv
   # On Windows
   venv\Scripts\activate
   # On macOS/Linux
   source venv/bin/activate
   ```

3. **Install the dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the Application:**
   ```bash
   python app.py
   ```
   The app will start running at `http://127.0.0.1:5000/`.

## Retraining the Model

If you wish to retrain the model on new data or modify hyperparameters, simply run:
```bash
python train.py
```
This will read the data from `Crop_recommendation.csv`, train the SVM pipeline, and overwrite the `model.pkl` file with the best performing model.
