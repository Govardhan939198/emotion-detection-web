from flask import Flask, render_template, request, jsonify
from transformers import pipeline
import pandas as pd
import speech_recognition as sr

app = Flask(**name**)

print("Loading Emotion Model...")

classifier = pipeline(
"text-classification",
model="j-hartmann/emotion-english-distilroberta-base",
return_all_scores=True
)

recognizer = sr.Recognizer()

print("Model Loaded")

@app.route("/")
def home():
return render_template("index.html")

@app.route("/text_emotion", methods=["POST"])
def text_emotion():

```
data = request.get_json()
text = data["text"]

scores = classifier(text)

if isinstance(scores[0], list):
    scores = scores[0]

highest_emotion = ""
highest_score = 0

for r in scores:

    emotion = r["label"]
    score = r["score"]

    if score > highest_score:
        highest_score = score
        highest_emotion = emotion

return jsonify({
    "emotion": highest_emotion,
    "confidence": round(highest_score*100,2)
})
```

@app.route("/voice_emotion")
def voice_emotion():

```
with sr.Microphone() as source:

    recognizer.adjust_for_ambient_noise(source)
    audio = recognizer.listen(source)

try:

    text = recognizer.recognize_google(audio)

    scores = classifier(text)

    if isinstance(scores[0], list):
        scores = scores[0]

    predicted = max(scores, key=lambda x: x["score"])["label"]

    return jsonify({
        "emotion": predicted,
        "text": text
    })

except:

    return jsonify({
        "emotion": "Speech not recognized"
    })
```

@app.route("/accuracy")
def accuracy():

```
data = pd.read_csv("train.txt", sep=";", names=["text","emotion"])
data = data.sample(500)

correct = 0
total = 0

for index,row in data.iterrows():

    text = row["text"]
    true_emotion = row["emotion"]

    scores = classifier(text)

    if isinstance(scores[0], list):
        scores = scores[0]

    predicted = max(scores, key=lambda x: x["score"])["label"]

    if predicted == true_emotion:
        correct += 1

    total += 1

accuracy = correct / total

return jsonify({
    "accuracy": round(accuracy*100,2)
})
```

if **name** == "**main**":
app.run(host="0.0.0.0", port=10000)
