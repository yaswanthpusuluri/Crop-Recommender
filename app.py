from flask import Flask, request, render_template
import numpy as np
import pickle

app = Flask(__name__)

# Load saved pipeline model
model = pickle.load(open("model.pkl", "rb"))

# Manually define crop classes (alphabetical order)
crop_classes = [
 'apple', 'banana', 'blackgram', 'chickpea', 'coconut',
 'coffee', 'cotton', 'grapes', 'jute', 'kidneybeans',
 'lentil', 'maize', 'mango', 'mothbeans', 'mungbean',
 'muskmelon', 'orange', 'papaya', 'pigeonpeas',
 'pomegranate', 'rice', 'watermelon'
]

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        N = float(request.form["N"])
        P = float(request.form["P"])
        K = float(request.form["K"])
        temperature = float(request.form["temperature"])
        humidity = float(request.form["humidity"])
        ph = float(request.form["ph"])
        rainfall = float(request.form["rainfall"])

        features = np.array([[N, P, K, temperature, humidity, ph, rainfall]])

        prediction = model.predict(features)

        # Convert number to crop name
        crop_name = crop_classes[prediction[0]]

        return render_template("index.html", result=crop_name)

    except Exception as e:
        return render_template("index.html", result=f"Error: {str(e)}")

if __name__ == "__main__":
    app.run(debug=True)