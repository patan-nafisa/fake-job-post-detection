import pandas as pd

df = pd.read_csv("data/fake_job_postings.csv")

print("Dataset loaded successfully!")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])
print("\nDuplicate rows:", df.duplicated().sum())
print("Duplicate job IDs:", df["job_id"].duplicated().sum())
text_columns = [
    "title",
    "location",
    "department",
    "salary_range",
    "company_profile",
    "description",
    "requirements",
    "benefits",
    "employment_type",
    "required_experience",
    "required_education",
    "industry",
    "function"
]

df[text_columns] = df[text_columns].fillna("")

print("\nMissing values after cleaning:")
print(df.isnull().sum())
df.to_csv("data/fake_job_postings_cleaned.csv", index=False)

print("\nCleaned dataset saved successfully!")
cleaned_df = pd.read_csv("data/fake_job_postings_cleaned.csv")

print("\nCleaned dataset verification:")
print("Rows:", cleaned_df.shape[0])
print("Columns:", cleaned_df.shape[1])