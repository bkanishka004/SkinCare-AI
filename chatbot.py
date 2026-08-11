import json
import random

import torch
from flask import Flask, render_template, request, jsonify

from nltk_utils import tokenize, bag_of_words
from model import NeuralNet

app = Flask(__name__)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

with open("intents.json", "r", encoding="utf-8") as f:
    intents = json.load(f)

FILE = "data.pth"
data = torch.load(FILE, map_location=device)

input_size = data["input_size"]
hidden_size = data["hidden_size"]
output_size = data["output_size"]
all_words = data["all_words"]
tags = data["tags"]
model_state = data["model_state"]

model = NeuralNet(input_size, hidden_size, output_size).to(device)
model.load_state_dict(model_state)
model.eval()

bot_name = "SkinBot"

# Confidence below this routes to the noanswer intent as a safety net, even
# for inputs that don't get explicitly classified as noanswer.
CONFIDENCE_THRESHOLD = 0.75

# responses keyed by tag, built once at startup instead of re-scanning the
# intents list on every request
RESPONSES_BY_TAG = {intent["tag"]: intent["responses"] for intent in intents["intents"]}
FALLBACK_RESPONSES = RESPONSES_BY_TAG.get(
    "noanswer",
    ["I'm not quite sure I understood that - could you rephrase, or tell me what you're looking for?"],
)


def get_response(user_input: str) -> str:
    sentence = tokenize(user_input)
    X = bag_of_words(sentence, all_words)
    X = X.reshape(1, X.shape[0])
    X = torch.from_numpy(X).to(device)

    with torch.no_grad():
        output = model(X)
        probs = torch.softmax(output, dim=1)
        prob, predicted = torch.max(probs, dim=1)

    tag = tags[predicted.item()]
    confidence = prob.item()

    if tag == "noanswer" or confidence < CONFIDENCE_THRESHOLD:
        return random.choice(FALLBACK_RESPONSES)

    return random.choice(RESPONSES_BY_TAG[tag])


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/send_message", methods=["POST"])
def send_message():
    payload = request.get_json(silent=True) or {}
    user_input = payload.get("user_input", "").strip()

    if not user_input:
        return jsonify({"bot_response": "Could you type something for me to respond to?"}), 400

    response = get_response(user_input)
    return jsonify({"bot_response": response})


if __name__ == "__main__":
    app.run(debug=True)