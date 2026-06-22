import pandas as pd
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

# Historical data
years = [2019, 2020, 2021, 2022, 2023]
sales = [100, 120, 140, 160, 180]

# Create dataframe
df = pd.DataFrame({
    "Year": years,
    "Sales": sales
})

# Create model
model = LinearRegression()

# Train model
model.fit(df[["Year"]], df["Sales"])

# Predict future years
future_years = [[2024], [2025], [2026]]
predictions = model.predict(future_years)

# Print predictions
print("Predicted Sales:")
for year, pred in zip([2024, 2025, 2026], predictions):
    print(year, pred)


# Graph
plt.scatter(years, sales)
plt.plot([2019,2020,2021,2022,2023,2024,2025,2026],
         list(sales)+list(predictions))
plt.xlabel("Year")
plt.ylabel("Sales")
plt.title("Sales Prediction")
plt.show()