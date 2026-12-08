def preprocess_text(text):
    text = str(text).lower()

    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)

    # Remove HTML tags
    text = re.sub(r'<.*?>', '', text)

    # Remove mentions
    text = re.sub(r'@\w+', '', text)

    # Remove masked personal information
    text = re.sub(r'\bx{2,}\b', ' ', text)

    # Convert emojis to text
    text = emoji.demojize(text, delimiters=(" ", " "))

    # Expand contractions
    text = contractions.fix(text)

    # Remove hashtags symbol but keep the word
    text = text.replace("#", "")

    # Remove non-alphabetic characters
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)

    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()

    # Tokenization
    tokens = word_tokenize(text)

    # Keep negation words
    negations = {"not", "no", "nor", "never"}

    stop_words = set(stopwords.words('english')) - negations

    # Remove stopwords
    tokens = [word for word in tokens if word not in stop_words]

    # Lemmatization
    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(word) for word in tokens]

    return ' '.join(tokens)


def predict_rnn(text):
    # 1. Text Preprocessing
    processed_text = preprocess_text(text)

    # 2. Tokenization
    sequence = tokenizer.texts_to_sequences([processed_text])

    # 3. Padding
    padded = pad_sequences(
        sequence,
        maxlen=max_len,
        padding='post',
        truncating='post'
    )

    # 4. Prediction
    prediction = rnn_model.predict(padded, verbose=0)

    # 5. Get predicted class
    predicted_class = np.argmax(prediction, axis=1)[0]

    # 6. Decode class label
    label = encoder.inverse_transform([predicted_class])[0]

    # 7. Confidence score
    confidence = float(np.max(prediction))

    return {
        'Model': 'Simple RNN',
        'Category': label,
        'Confidence': round(confidence * 100, 2)
    }


def predict_lstm(text):
    # 1. Text Preprocessing
    processed_text = preprocess_text(text)

    # 2. Tokenization
    sequence = tokenizer.texts_to_sequences([processed_text])

    # 3. Padding
    padded = pad_sequences(
        sequence,
        maxlen=max_len,
        padding='post',
        truncating='post'
    )

    # 4. Prediction
    prediction = lstm_model.predict(padded, verbose=0)

    # 5. Get predicted class
    predicted_class = np.argmax(prediction, axis=1)[0]

    # 6. Decode class label
    label = encoder.inverse_transform([predicted_class])[0]

    # 7. Confidence score
    confidence = float(np.max(prediction))

    return {
        'Model': 'BiLSTM',
        'Category': label,
        'Confidence': round(confidence * 100, 2)
    }


def predict_bert(text):
    # 1. Tokenization
    inputs = bert_tokenizer(
        text,
        padding='max_length',
        truncation=True,
        max_length=128,
        return_tensors='pt'
    )

    # 2. Move inputs to model device
    inputs = {
        key: value.to(bert_model.device)
        for key, value in inputs.items()
        if key != 'token_type_ids' or bert_model.config.model_type != 'distilbert'
    }

    # 3. Prediction
    bert_model.eval()

    with torch.no_grad():
        outputs = bert_model(**inputs)

    # 4. Convert logits to probabilities
    probabilities = torch.softmax(outputs.logits, dim=1)

    # 5. Get predicted class
    predicted_class = torch.argmax(probabilities, dim=1).item()

    # 6. Decode class label
    label = encoder.inverse_transform([predicted_class])[0]

    # 7. Confidence score
    confidence = probabilities.max().item()

    return {
        'Model': 'BERT / DistilBERT',
        'Category': label,
        'Confidence': round(confidence * 100, 2)
    }


def route_complaint(category, confidence, threshold=60):

    if confidence < threshold:
        return 'Manual Review'

    return department_mapping.get(category, 'Manual Review')


def predict_complaint(text, model_name='bert', threshold=60):

    # 1. Validate input
    if not text.strip():
        return {'Error': 'Please enter a complaint.'}

    # 2. Select model
    model_name = model_name.lower()

    if model_name == 'rnn':
        result = predict_rnn(text)

    elif model_name == 'lstm':
        result = predict_lstm(text)

    elif model_name == 'bert':
        result = predict_bert(text)

    else:
        return {'Error': 'Invalid model name.'}

    # 3. Department routing
    result['Department'] = route_complaint(
        result['Category'],
        result['Confidence'],
        threshold
    )

    # 4. Routing status
    if result['Department'] == 'Manual Review':
        result['Status'] = 'Requires Manual Review'
    else:
        result['Status'] = 'Automatically Routed'

    return result


