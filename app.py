import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

# 1. Generate 1,000 realistic houses using pure math (100% offline!)
np.random.seed(42)
num_houses = 1000

sqft = np.random.randint(800, 3500, size=num_houses)
bedrooms = np.random.randint(1, 6, size=num_houses)
age = np.random.randint(0, 50, size=num_houses)

# True hidden formula + real-world randomness
noise = np.random.normal(0, 15000, size=num_houses)
price = (sqft * 150) + (bedrooms * 10000) - (age * 800) + 50000 + noise

data = pd.DataFrame({
    'SqFt': sqft,
    'Bedrooms': bedrooms,
    'Age': age,
    'Price': price
})

# 2. Split into Inputs (X) and Target (y)
X = data.drop('Price', axis=1)
y = data['Price']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Train the AI Model
model = LinearRegression()
model.fit(X_train, y_train)

# 4. Predict & Check Error
predictions = model.predict(X_test)
error = mean_absolute_error(y_test, predictions)

print(f"Average Prediction Error: ${error:,.2f}")
print("First 3 Actual Prices:", [round(p, 0) for p in y_test[:3]])
print("First 3 Predicted Prices:", [round(p, 0) for p in predictions[:3]])
print("\n--- What the AI Learned (Weights) ---")
print(f"Price per SqFt learned: ${model.coef_[0]:.2f} (True: $150)")
print(f"Price per Bedroom learned: ${model.coef_[1]:.2f} (True: $10,000)")
print(f"Discount per Year of Age learned: ${model.coef_[2]:.2f} (True: -$800)")
# 5. Use your trained AI to predict a brand-new custom house!
new_sqft = 2000
new_bedrooms = 3
new_age = 10
my_house = pd.DataFrame({'SqFt': [new_sqft], 'Bedrooms': [new_bedrooms], 'Age': [new_age]})

predicted_price = model.predict(my_house)[0]
print(f"\nPredicted Price for a 2000 SqFt, 3-Bed, 10-Yr-Old House: ${predicted_price:,.2f}")

