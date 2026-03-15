import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("results.csv")
df = df.replace("\\N", None)
df['fastestLapSpeed'] = pd.to_numeric(df['fastestLapSpeed'])
df = df.dropna()


#Correlation Heatmap
corr_df = df[['grid','laps','positionOrder','points','fastestLapSpeed']]
plt.figure(figsize=(8,6))
sns.heatmap(corr_df.corr(), annot=True, cmap="coolwarm")
plt.title("F1 Feature Correlation Heatmap")
plt.show()



#Grid Position vs Finish
plt.figure(figsize=(8,6))
plt.scatter(df['grid'], df['positionOrder'], alpha=0.5)
plt.xlabel("Starting Grid Position")
plt.ylabel("Finish Position")
plt.title("Grid Position vs Race Finish")
plt.show()



# Fastest Lap Speed Distribution
plt.figure(figsize=(8,6))
sns.histplot(df['fastestLapSpeed'], bins=30, kde=True)
plt.title("Distribution of Fastest Lap Speeds")
plt.xlabel("Fastest Lap Speed")
plt.show()