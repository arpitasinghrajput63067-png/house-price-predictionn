# ==========================================
# Mini Project 2
# House Price Prediction using Linear Regression
# ==========================================

# Step 1: Import Required Libraries

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Step 2: Read Dataset from CSV File

df = pd.read_csv("house_price_data.csv")

# Step 3: Display Dataset

print("House Price Dataset")
print(df)

# Step 4: Separate Features (X) and Target (y)

X = df[["Area_sqft", "Bedrooms"]]
y = df["Price"]

# Step 5: Split Dataset into Training and Testing Sets

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 6: Train the Linear Regression Model

model = LinearRegression()
model.fit(X_train, y_train)

# Step 7: Calculate and Print R² Score

y_pred = model.predict(X_test)

score = r2_score(y_test, y_pred)
print("\nR² Score:", round(score, 2))

# Step 8: Take User Input

area = float(input("\nEnter Area (sqft): "))
bedrooms = int(input("Enter Number of Bedrooms: "))

# Step 9: Predict the House Price

predicted_price = model.predict([[area, bedrooms]])

# Step 10: Display the Predicted Price

print("\nPredicted House Price: ₹{:,.2f}".format(predicted_price[0]))

# Step 11: Scatter Plot and Regression Line

plt.figure(figsize=(8,5))

# Scatter Plot
plt.scatter(df["Area_sqft"], df["Price"], color="blue", label="Actual Data")

# Regression Line
sorted_df = df.sort_values("Area_sqft")
predicted_line = model.predict(sorted_df[["Area_sqft", "Bedrooms"]])

plt.plot(
    sorted_df["Area_sqft"],
    predicted_line,
    color="red",
    linewidth=2,
    label="Regression Line"
)

plt.title("House Price Prediction using Linear Regression")
plt.xlabel("Area (sqft)")
plt.ylabel("House Price")
plt.legend()
plt.grid(True)

plt.show()