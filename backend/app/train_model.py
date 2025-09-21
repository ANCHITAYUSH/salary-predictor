import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import joblib

data = pd.read_csv("dataset/salaries.csv")

x = data[["experience"]]
y = data["salary"]

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(x_train, y_train)

score = model.score(x_test, y_test)
print(f"Model R² Score: {score:.2f}")

joblib.dump(model, "app/model.pkl")
print("Model trained and saved as app/model.pkl")
