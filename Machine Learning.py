# Linear Regression Example

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Sample Data: Years of experience vs Salary
data = {
    "Experience": [1, 2, 3, 4, 5, 6, 7, 8],
    "Salary": [30000, 35000, 40000, 45000, 50000, 55000, 60000, 65000]
}

df = pd.DataFrame(data)

# Input (X) and Output (y)
X = df[["Experience"]]   # Independent variable
y = df["Salary"]         # Dependent variable

# Create model
model = LinearRegression()

# Train the model
model.fit(X, y)

# Predict salary for 10 years experience
prediction = model.predict([[10]])
print("Predicted Salary for 10 years experience:", prediction[0])

# Plot the data and regression line
plt.scatter(X, y)
plt.plot(X, model.predict(X))
plt.xlabel("Years of Experience")
plt.ylabel("Salary")
plt.title("Linear Regression Example")
plt.show()
