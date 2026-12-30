import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load the supplied SMS dataset. Run this script from the folder containing spam.csv.
df = pd.read_csv("spam.csv", encoding="latin-1")

# This dataset stores its label and message in the first two columns.
df = df.iloc[:, :2].copy()
df.columns = ["label", "message"]
df = df.dropna(subset=["label", "message"])
df["label"] = df["label"].astype(str).str.strip().str.lower()
df = df[df["label"].isin(["ham", "spam"])]
df["label"] = df["label"].map({"ham": 0, "spam": 1})

# Keep equivalent copies together and discard contradictory labels.
df["message"] = df["message"].astype(str).str.casefold().str.split().str.join(" ")
df = df[df["message"].ne("")]
conflicts = df.groupby("message")["label"].transform("nunique").gt(1)
df = df[~conflicts].drop_duplicates("message")
if df["label"].value_counts().reindex([0,1], fill_value=0).min() < 5:
    raise ValueError("Supply at least five distinct messages per class")
X_sms = df["message"]
y_sms = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X_sms, y_sms, test_size=0.2, random_state=42, stratify=y_sms
)

# Fit the vectorizer only on training messages to avoid vocabulary leakage.
vectorizer = CountVectorizer()
X_train_count = vectorizer.fit_transform(X_train)
X_test_count = vectorizer.transform(X_test)

model = MultinomialNB()
model.fit(X_train_count, y_train)
y_pred = model.predict(X_test_count)

# A zero vector contains no words seen during training. Report how much
# of the test set can actually use the learned vocabulary.
covered = X_test_count.getnnz(axis=1) > 0
print("Vocabulary coverage:", int(covered.sum()), "of", len(covered))
if covered.any():
    print("Accuracy on covered messages:", round(accuracy_score(y_test[covered], y_pred[covered]), 4))
print("Accuracy:",  round(accuracy_score(y_test, y_pred), 4))
print("\nConfusion matrix (rows=true, columns=predicted):")
print(confusion_matrix(y_test, y_pred))
print("\nClassification report:")
print(classification_report(y_test, y_pred, labels=[0, 1], target_names=["ham", "spam"], zero_division=0))

examples = [
    "Congratulations! You won a movie ticket!",
    "Hey, are you coming to class today?",
    "Free entry to win a prize, reply now!",
]
print("\nExample predictions:")
example_counts = vectorizer.transform(examples)
for message, row in zip(examples, example_counts):
    if row.nnz == 0:
        print(f"UNKNOWN (no known words): {message}")
        continue
    prediction = model.predict(row)[0]
    print(f"{'SPAM' if prediction == 1 else 'HAM'}: {message}")
