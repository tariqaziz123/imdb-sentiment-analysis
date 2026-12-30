def cleanText(text):
  # Convert text into lowercase
  text = text.lower()
  # Remove HTML tags
  text = re.sub(r'<.*?>' , " ", text)
  # Remove punctuation and special characters
  text = re.sub(r'[^a-zA-Z\s]', ' ', text)
  # Tokenization
  words = word_tokenize(text)
  # Remove stopword
  words = [word for word in words if word not in stop_words]
  # join words
  text = ' '.join(words)

  return text
