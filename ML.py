# STEP => 1: IMPORTING ALL LIBRARIES

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# CREATING A FICTIONAL DATABASE
np.random.seed(42)
n_cars = 500

# Create a realistic car feature
car_age = np.random.randint(1, 15, n_cars) # Age of a car between (1-14) Years
mileage_km = car_age * np.random.randint(1000, 1800, n_cars)
fuel_type = np.random.choice(['Petrol', 'Diesel', 'Hybrid'], n_cars, p=[0.5, 0.3, 0.2])

# Create a realistic pricing formula (Starting base value of $28,000)
# Value drops with age and mileage, while Hybrid cars hold higher resale value
base_price = 28000 - (car_age * 1100) - (mileage_km * 0.03)
hybrid_bonus = np.where(fuel_type == 'Hybrid', 3500, 0) # Add $3,500 bonus if the car is a Hybrid
noise = np.random.normal(0, 1200, n_cars)               # Add realistic market price fluctuation (+/- $1,200)

selling_price = np.maximum(base_price + hybrid_bonus + noise, 2500) # Ensure no car costs less than $2,500

# Storing everything in pandas Framework (PANDAS)
df = pd.DataFrame({
    'Age_Years': car_age,
    'Mileage_KM': mileage_km,
    'Fuel_Type': fuel_type,
    'Price_USD': np.round(selling_price, 0)
})

# print(df.head())

# EXPLORATORY DATA ANALYSIS (MATPLOTLIB)
plt.figure(figsize=(6, 4))
plt.scatter(df['Mileage_KM'], df['Price_USD'], alpha=0.5, color="red")
plt.title("Used Car Price VS Mileage")
plt.xlabel("Mileage (Kilometer)")
plt.ylabel("Selling Price ($ USD)")
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
# plt.show()


# DATA PREPROCESSING & SPLITTING
df_encoded = pd.get_dummies(df, columns=['Fuel_Type'], drop_first=True)

X = df_encoded.drop('Price_USD', axis=1)
y = df_encoded['Price_USD']

# SPLIT 80% data for training the model, 20% for testing it on unseen cars
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# MODEL TRAINING
model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

# Calculate how far off our predictions are on average (in dollars)
mae = mean_absolute_error(y_test, y_pred)
# Calculate R-squared score (1.0 is a perfect fit, 0.0 means the model learned nothing)
r2 = r2_score(y_test, y_pred)

print(f"\nAverage Prediction Error (MAE): ${mae:,.2f}")
print(f"Model Accuracy Score (R2): {r2:.2f}")

# Plot Actual Price vs. Predicted Price to visually check accuracy
plt.figure(figsize=(6, 4))
plt.scatter(y_test, y_pred, alpha=0.6, color='red')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.title("Actual Price VS Predicted Price")
plt.xlabel("Actual Price ($)")
plt.ylabel("Predicted Price ($)")
plt.tight_layout()
# plt.show()


# PREDICT PRICE OF A SPECIFIC CAR
new_car = pd.DataFrame({
    'Age_Years': 10,
    'Mileage_KM':6000,
    'Fuel_Type_Hybrid':0,                            # 1 = Yes, it is a Hybrid
    'Fuel_Type_Petrol': [0]                             # 0 = No, not Petrol (Diesel is baseline when both are 0)
})

estimated_price = model.predict(new_car)[0]
print(f"Estimated fair value of this car is {estimated_price:,.2f}")
