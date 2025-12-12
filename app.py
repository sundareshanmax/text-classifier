from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = ""
    user_text = ""

    if request.method == "POST":
        user_text = request.form["user_input"]
        vect_text = vectorizer.transform([user_text])
        pred = model.predict(vect_text)[0]
        prediction = f"Predicted Label: {pred}"

    return render_template("index.html", prediction=prediction, user_text=user_text)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)
