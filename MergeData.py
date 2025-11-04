import pandas as pd

paths = [
    "Dataset/UNSW-NB15_1.csv",
    "Dataset/UNSW-NB15_2.csv",
    "Dataset/UNSW-NB15_3.csv",
    "Dataset/UNSW-NB15_4.csv"
]


# โหลดชื่อคอลัมน์จากไฟล์ features
features = pd.read_csv("Dataset/NUSW-NB15_features.csv", encoding = "latin1")

# ถ้ามี column ชื่อ Name ให้ดึงชื่อออกมาเป็น list
col_names = features['Name'].tolist()

print(f"จำนวนคอลัมน์ทั้งหมด: {len(col_names)}")
print(col_names[:10])  # ตัวอย่าง 10 ตัวแรก

df = pd.read_csv("Dataset/UNSW-NB15_1.csv", header=None, names=col_names, low_memory=False)
print("Shape:", df.shape)
print("Columns:", df.columns.tolist()[:10])
print(df.head())

# ไฟล์ทั้ง 4 ไฟล์
files = [
    "Dataset/UNSW-NB15_1.csv",
    "Dataset/UNSW-NB15_2.csv",
    "Dataset/UNSW-NB15_3.csv",
    "Dataset/UNSW-NB15_4.csv"
]

dfs = [pd.read_csv(f, header=None, names=col_names, low_memory=False) for f in files]
merged_df = pd.concat(dfs, ignore_index=True)

print("Merge Finish")
print("Shape:", merged_df.shape)
print(merged_df.head())

# Merge Dataset
merged_df.to_csv("Dataset/UNSW_NB15_full.csv", index=False)


