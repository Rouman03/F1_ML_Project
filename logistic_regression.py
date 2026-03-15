import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression

df = pd.read_csv("results.csv")

df['Top10'] = (df['positionOrder'] <= 10).astype(int)

X = df[['grid','laps']]
y = df['Top10']

model = LogisticRegression()
model.fit(X,y)

prediction = model.predict([[5,60]])
print("Top 10 Prediction:", prediction)

prob = model.predict_proba([[5,60]])
print("Probability:", prob)

plt.scatter(df['grid'], df['Top10'])
plt.xlabel("Grid Position")
plt.ylabel("Top 10 Finish")
plt.title("Grid Position vs Top 10 Finish")
plt.show()