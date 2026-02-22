import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import DATA_DIR

import pandas as pd

# Define the path to the original dataset
original_dataset_path = DATA_DIR / "flipkart_com-ecommerce_sample.csv"

# Load the original dataset into a pandas DataFrame
df = pd.read_csv(original_dataset_path)

# Filter the DataFrame to only include rows where the product category contains "Footwear"
df_footwear = df[df['product_category_tree'].str.contains('Footwear', case=False, na=False)]

# Define the path to save the filtered dataset
filtered_dataset_path = DATA_DIR / "flipkart_com-ecommerce_sample_footwear.csv"

# Save the filtered dataset to a new CSV file
df_footwear.to_csv(filtered_dataset_path, index=False)

print(f'Filtered dataset saved to {filtered_dataset_path}')

if __name__ == "__main__":
    pass
