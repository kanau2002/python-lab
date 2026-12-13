import os
import pandas as pd

BASE_DIR = os.path.dirname(__file__)

pop_df = pd.read_excel(
    os.path.join(BASE_DIR, "input_population/population.xlsx"),
    header=None,
    skiprows=5,
    usecols=[0, 1],
    names=["region", "population"],
)
ward_names = ["県計", "中央区", "花見川区", "稲毛区", "若葉区", "緑区", "美浜区"]
pop_df = pop_df[~pop_df["region"].isin(ward_names)].reset_index(drop=True)

car_df = pd.read_csv(os.path.join(BASE_DIR, "input_car/car.csv"))
car_df.columns = ["region", "car"]
car_df["region"] = car_df["region"].replace("千葉市計", "千葉市")

merged = pd.merge(pop_df, car_df, on="region")
merged = merged[["region", "car", "population"]]

output_dir = os.path.join(BASE_DIR, "output")
os.makedirs(output_dir, exist_ok=True)
output_path = os.path.join(output_dir, "other_data.csv")
merged.to_csv(output_path, index=False)
print(f"保存: {output_path}")
