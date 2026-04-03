import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Sample dataset
data = {
    'label': ['spam','ham','spam','ham','spam','ham','spam','ham'],
    'message': [
        'Win money now',
        'Hey how are you',
        'Claim your free prize',
        'Lets meet tomorrow',
        'Congratulations you won a lottery',
        'Are you coming to class',
        'Free gift card click now',
        'See you tonight'
    ]
}

df = pd.DataFrame(data)

# Convert spam/ham to numbers
df['label'] = df['label'].map({'ham':0,'spam':1})

# Convert text to numbers
vectorizer = CountVectorizer()

X = vectorizer.fit_transform(df['message'])
y = df['label']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2)

# Train model
model = MultinomialNB()
model.fit(X_train,y_train)

# Test model
pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test,pred))