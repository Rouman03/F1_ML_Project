import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.tree import plot_tree

df = pd.read_csv("results.csv")

df['Podium'] = (df['positionOrder'] <= 3).astype(int)

df = df[['grid','laps','Podium']].dropna()

X = df[['grid','laps']]
y = df['Podium']

model = DecisionTreeClassifier(max_depth=2)
model.fit(X,y)

prediction = model.predict([[2,60]])

print("Podium Prediction:", prediction)

plt.figure(figsize=(10,6))
plot_tree(model,
          feature_names=['grid','laps'],
          class_names=['No Podium','Podium'],
          filled=True)

plt.show()