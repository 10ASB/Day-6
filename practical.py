"""Run after prepare_demo.py. Requires pandas and scikit-learn."""
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

df = pd.read_csv('spam.csv', encoding='latin-1').iloc[:,:2].dropna()
df.columns = ['label','text']
# Normalize before splitting so equivalent messages cannot cross the split.
df['text'] = df.text.astype(str).str.casefold().str.split().str.join(' ')
df['label'] = df.label.astype(str).str.strip().str.lower()
df = df[df.text.ne('') & df.label.isin(['ham','spam'])]
conflicting = df.groupby('text').label.transform('nunique').gt(1)
print('Rows excluded for inconsistent labels', int(conflicting.sum()))
df = df[~conflicting].drop_duplicates('text')
if min(df.label.value_counts().reindex(['ham','spam'], fill_value=0)) < 4:
    raise ValueError('Need at least four distinct messages per class for this split.')
a,b,c,d = train_test_split(df.text,df.label,stratify=df.label,random_state=42)
assert set(a).isdisjoint(b)
model = make_pipeline(CountVectorizer(), MultinomialNB()).fit(a,c)
print('Synthetic template scores are for debugging only.')
print(confusion_matrix(d,model.predict(b)),classification_report(d,model.predict(b),zero_division=0))
assert set(model.classes_) == {'ham','spam'}
print(model.predict(['claim free prize', 'meet for review']))
