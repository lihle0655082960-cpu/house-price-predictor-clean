from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

model = joblib.load("model.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    try:
        data = np.array([[
            float(request.form["area"]),
            float(request.form["bedrooms"]),
            float(request.form["bathrooms"]),
            float(request.form["stories"]),
            float(request.form["parking"]),
            float(request.form["mainroad"]),
            float(request.form["guestroom"]),
            float(request.form["basement"]),
            float(request.form["hotwater"]),
            float(request.form["aircon"]),
            float(request.form["prefarea"]),
            float(request.form["semi_furnished"]),
            float(request.form["unfurnished"])
        ]])

        prediction = model.predict(data)[0]

        return render_template(
            "index.html",
            prediction=f"R{prediction:,.2f}"
        )

    except Exception as e:
        return f"Error: {e}"

if __name__ == "__main__":
    app.run(debug=True)