import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

df = pd.read_csv("results.csv")

df = df.replace("\\N", None)
df['fastestLapSpeed'] = pd.to_numeric(df['fastestLapSpeed'])

df = df[['grid','laps','fastestLapSpeed']]
df = df.dropna()

X = df[['grid','laps']]
y = df['fastestLapSpeed']

model = LinearRegression()
model.fit(X,y)

pred = model.predict([[5,60]])

print("Predicted Fastest Lap Speed:", pred)

plt.scatter(df['grid'],df['fastestLapSpeed'])
plt.xlabel("Grid Position")
plt.ylabel("Fastest Lap Speed")
plt.title("Grid Position vs Lap Speed")
plt.show()