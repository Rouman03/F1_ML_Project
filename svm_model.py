import pandas as pd
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


df = pd.read_csv("results.csv")


df['Top10'] = (df['positionOrder'] <= 10).astype(int)


df = df[['grid','laps','Top10']].dropna()

X = df[['grid','laps']]
y = df['Top10']


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)


model = SVC(kernel='linear')
model.fit(X_train, y_train)
predictions = model.predict(X_test)


acc = accuracy_score(y_test, predictions)

print("SVM Accuracy:", acc)


example = model.predict([[5,60]])

print("Top 10 Prediction:", example)


plt.scatter(df['grid'], df['Top10'])
plt.xlabel("Grid Position")
plt.ylabel("Top 10 Finish")
plt.title("SVM: Grid Position vs Top 10 Finish")
plt.show()