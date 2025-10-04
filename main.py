import pandas as pd

df = pd.read_csv("/content/behaviour_simulation_train.xlsx - Sheet1.csv")  # replace with your actual path

df.shape
df.head()
df.info()
df.isnull().sum()

df.dropna(subset=['content', 'username', 'inferred company', 'likes'], inplace=True)
df['media'].fillna('no_media', inplace=True)
df['has_media'] = df['media'].apply(lambda x: x != 'no_media')
df['content'] = df['content'].astype(str).str.strip().str.lower()
df['datetime'] = pd.to_datetime(df['date'], errors='coerce')

import seaborn as sns
import matplotlib.pyplot as plt

sns.histplot(df['likes'], kde=True)
sns.boxplot(x=df['likes'])

df['hour'] = df['datetime'].dt.hour
df['day_of_week'] = df['datetime'].dt.day_name()

df['word_count'] = df['content'].apply(lambda x: len(x.split()))
df['char_count'] = df['content'].apply(len)

from textblob import TextBlob

df['sentiment'] = df['content'].apply(lambda x: TextBlob(x).sentiment.polarity)
df['char_count'] = df['content'].apply(len)
from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()
df['company_encoded'] = le.fit_transform(df['inferred company'])
df['day_of_week_encoded'] = le.fit_transform(df['day_of_week'])
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import numpy as np # Import numpy to use sqrt
import joblib

# Apply log transformation to 'likes'
df['likes'] = np.log1p(df['likes'])


X = df[['word_count', 'char_count', 'has_media', 'hour', 'sentiment','day_of_week_encoded','company_encoded']]
y = df['likes']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestRegressor(n_estimators=100, max_depth=20, random_state=42)
model.fit(X_train, y_train)

preds = model.predict(X_test)

# Apply inverse transformation to predictions
preds = np.expm1(preds)
# Apply inverse transformation to y_test to compare in original scale
y_test_original = np.expm1(y_test)

# Calculate RMSE by taking the square root of the Mean Squared Error in original scale
rmse = np.sqrt(mean_squared_error(y_test_original, preds))
print("RMSE:", rmse)
joblib.dump(model, 'like_predictor.pkl')

