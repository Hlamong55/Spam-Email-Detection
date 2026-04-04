import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Load dataset
df = pd.read_csv("spam.csv", sep="\t", names=["label","message"])

# Convert labels
df['label'] = df['label'].map({'ham':0,'spam':1})

# Convert text to numeric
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



# Take user input
msg = input("Enter a message: ")

msg_vec = vectorizer.transform([msg])

prediction = model.predict(msg_vec)

if prediction[0] == 1:
    print("Prediction: Spam")
else:
    print("Prediction: Not Spam")