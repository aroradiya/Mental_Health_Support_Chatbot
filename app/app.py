from flask import Flask, render_template, request
import joblib
import os
import sys

# Fix import path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))
from preprocessing import clean_text

app = Flask(__name__)

# Load model
model_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'model.pkl')
model = joblib.load(model_path)

# 🔥 Define globally (BEST)
suicide_keywords = [
    "suicide", "kill myself", "end my life",
    "want to die", "die", "kill me"
]


@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    user_input = ""

    if request.method == "POST":
        user_input = request.form["text"]

        
        if any(word in user_input.lower() for word in suicide_keywords):
            prediction = "Suicidal"
        else:
            cleaned = clean_text(user_input)
            prediction = model.predict([cleaned])[0]

    return render_template(
        "index.html",
        prediction=prediction,
        text=user_input
    )


if __name__ == "__main__":
    app.run(debug=True)