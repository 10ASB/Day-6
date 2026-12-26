"""Run after prepare_demo.py. Requires pandas and scikit-learn."""
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

df = pd.read_csv('spam.csv', encoding='latin-1').iloc[:,:2].dropna()
df.columns = ['label','text']
df = df.drop_duplicates('text')
a,b,c,d = train_test_split(df.text,df.label,stratify=df.label,random_state=42)
model = make_pipeline(CountVectorizer(), MultinomialNB()).fit(a,c)
print('Synthetic template scores are for debugging only.')
print(confusion_matrix(d,model.predict(b)),classification_report(d,model.predict(b),zero_division=0))
assert set(model.classes_) == {'ham','spam'}
print(model.predict(['claim free prize', 'meet for review']))
