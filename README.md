# Formula 1 Machine Learning Project

## Project Overview

This project applies machine learning algorithms to a Formula 1 race dataset to analyze race performance and make predictions about race outcomes.

The models use race features such as starting grid position and number of laps to predict:

- Fastest lap speed
- Whether a driver finishes in the Top 10
- Whether a driver finishes on the podium

The objective of this project is to demonstrate how different supervised machine learning algorithms can be applied to real-world sports data.

---

## Dataset

Dataset used: Formula 1 Results Dataset

Main features used in this project:

- grid – Starting grid position of the driver
- laps – Number of laps completed
- positionOrder – Final race position
- fastestLapSpeed – Speed of the fastest lap
- points – Points earned in the race

These features are used to train different machine learning models.

---

## Machine Learning Models Used

### Linear Regression

Purpose: Predict the fastest lap speed.

Input features:

- Grid position
- Number of laps

Output:

- Predicted fastest lap speed.

---

### Logistic Regression

Purpose: Predict whether a driver finishes in the Top 10.

Target variable:

Top10 = 1 → Driver finished in Top 10
Top10 = 0 → Driver finished outside Top 10

---

### Decision Tree

Purpose: Predict whether a driver finishes on the podium.

Target variable:

Podium = 1 → Position ≤ 3
Podium = 0 → Position > 3

The decision tree model provides a visual representation of how the model makes predictions.

---

### Support Vector Machine (SVM)

Purpose: Classify whether a driver will finish in the Top 10.

The SVM model creates a decision boundary that separates the two classes:

- Top 10 finish
- Not a Top 10 finish

---

## Data Visualizations

This project includes several visualizations to understand the dataset and relationships between variables.

Correlation Heatmap
Shows relationships between important features such as grid position, points, fastest lap speed, and finishing position.

Grid Position vs Finish Position
Illustrates how the starting position affects the final race result.

Fastest Lap Speed Distribution
Shows the distribution of fastest lap speeds across the dataset.

Decision Tree Visualization
Displays how the decision tree model splits the data to make predictions.

---

## Technologies Used

Python
Pandas
NumPy
Matplotlib
Seaborn
Scikit-learn

---

## Project Structure

```
f1-ml-project
│
├── results.csv
├── linear_regression.py
├── logistic_regression.py
├── decision_tree.py
├── svm_model.py
├── visualizations.py
├── requirements.txt
└── README.md
```

---

## How to Run the Project

1. Clone the repository

```
git clone https://github.com/yourusername/f1-ml-project.git
```

2. Navigate to the project folder

```
cd f1-ml-project
```

3. Install dependencies

```
pip install -r requirements.txt
```

4. Run the models

Linear Regression

```
python linear_regression.py
```

Logistic Regression

```
python logistic_regression.py
```

Decision Tree

```
python decision_tree.py
```

Support Vector Machine

```
python svm_model.py
```

Visualizations

```
python visualizations.py
```

---

## Learning Outcomes

Through this project I learned:

- Data preprocessing and cleaning
- Feature selection for machine learning models
- Implementing multiple supervised learning algorithms
- Data visualization techniques
- Generating predictions using trained models

---

## Author

Rouman Syed Nazeer
AI and Data Science Student
East Point College of Engineering and Technology
