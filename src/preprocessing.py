from preprocessing import clean_text

def predict_sentiment(review):

    cleaned = clean_text(review)
    vector = tfidf.transform([cleaned])

    prediction = model.predict(vector)[0]
    probabilities = model.predict_proba(vector)[0]

    confidence = max(probabilities)

    return {
        "sentiment": le.inverse_transform([prediction])[0],
        "confidence": round(float(confidence), 2)
    }

print(predict_sentiment("This movie is amazing!"))