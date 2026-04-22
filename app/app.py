from flask import Flask, render_template, request
import joblib
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

from chatbot.responses import responses
from preprocessing import clean_text

import random

app = Flask(__name__)

# Load model
model_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'model.pkl')
model = joblib.load(model_path)

# 🔥 Define globally (BEST)
suicide_keywords = [
    "suicide", "kill myself", "end my life",
    "want to die", "die", "kill me"
]

depressed_words = ["depressed", "depressing","very sad","hopeless"]


@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    reply = None
    user_input = ""

    if request.method == "POST":
        user_input = request.form["text"]

        text_lower = user_input.lower()


        if any(kw in text_lower for kw in suicide_keywords):
            prediction = "Suicidal"

        elif any(word in text_lower for word in depressed_words):
            prediction = "Depression"
            
        else:
            cleaned = clean_text(user_input)
            prediction = model.predict([cleaned])[0]

        reply = random.choice(responses[prediction])

    return render_template(
        "index.html",
        prediction=prediction,
        reply=reply,
        text=user_input
    )


if __name__ == "__main__":
    app.run(debug=True)