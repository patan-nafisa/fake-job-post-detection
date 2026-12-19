import pandas as pd 
import matplotlib.pyplot as plt
# keep_default_na=False keeps blank text as "" instead of turning it back into NaN
df = pd.read_csv("data/fake_job_postings_cleaned.csv", keep_default_na=False)

print("EDA dataset loaded successfully!")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])
print("\nReal vs Fake Jobs:")

print(df["fraudulent"].value_counts())

print("\nPercentage:")
print(df["fraudulent"].value_counts(normalize=True) * 100)
# Real vs Fake Jobs chart

counts = df["fraudulent"].value_counts()

plt.bar(["Real", "Fake"], [counts[0], counts[1]])

plt.title("Real vs Fake Job Postings")
plt.xlabel("Job Type")
plt.ylabel("Number of Job Postings")

plt.show()
print("\nCompany Logo vs Fraud:")

print(pd.crosstab(df["has_company_logo"], df["fraudulent"]))
print("\nEmployment Type vs Fraud:")

print(pd.crosstab(df["employment_type"], df["fraudulent"]))
print("\nRequired Experience vs Fraud:")

print(pd.crosstab(df["required_experience"], df["fraudulent"]))
print("\nRequired Education vs Fraud:")

print(pd.crosstab(df["required_education"], df["fraudulent"]))
print("\nIndustry vs Fraud:")

print(pd.crosstab(df["industry"], df["fraudulent"]))
print("\nTelecommuting vs Fraud:")

print(
    pd.crosstab(
        df["telecommuting"],
        df["fraudulent"]
    )
)
print("\nScreening Questions vs Fraud:")

print(
    pd.crosstab(
        df["has_questions"],
        df["fraudulent"]
    )
)
df["has_company_profile"] = (
    df["company_profile"].str.strip() != ""
).astype(int)

print("\nCompany Profile vs Fraud:")

print(
    pd.crosstab(
        df["has_company_profile"],
        df["fraudulent"]
    )
)
df["description_length"] = df["description"].str.len()

print("\nDescription Length:")

print(
    df.groupby("fraudulent")["description_length"].describe()
)
df["title_length"] = df["title"].str.len()

print("\nJob Title Length:")

print(
    df.groupby("fraudulent")["title_length"].describe()
)
print("\nLocation vs Fraud:")

location_fraud = pd.crosstab(
    df["location"],
    df["fraudulent"]
)

print(location_fraud.head(20))
df["has_benefits"] = (
    df["benefits"].str.strip() != ""
).astype(int)

print("\nBenefits vs Fraud:")

print(
    pd.crosstab(
        df["has_benefits"],
        df["fraudulent"]
    )
)
print("\nFake Job Percentage by Employment Type:")

employment_fraud_percentage = (
    df.groupby("employment_type")["fraudulent"]
    .mean()
    * 100
)

print(
    employment_fraud_percentage.sort_values(ascending=False)
)
# --------------------------------------------------
# 18. Fake Job Percentage by Required Experience
# --------------------------------------------------

print("\nFake Job Percentage by Required Experience:")

experience_fraud_percentage = (
    df.groupby("required_experience")["fraudulent"]
    .mean()
    * 100
)

print(
    experience_fraud_percentage.sort_values(ascending=False)
)
print("\nFake Job Percentage by Required Education:")

education_fraud_percentage = (
    df.groupby("required_education")["fraudulent"]
    .mean()
    * 100
)

print(
    education_fraud_percentage.sort_values(ascending=False)
)
# --------------------------------------------------
# 20. Fake Job Percentage by Company Profile
# --------------------------------------------------

print("\nFake Job Percentage by Company Profile:")

profile_fraud_percentage = (
    df.groupby("has_company_profile")["fraudulent"]
    .mean()
    * 100
)

print(profile_fraud_percentage)
# --------------------------------------------------
# 21. Requirements Length vs Fraud
# --------------------------------------------------

df["requirements_length"] = df["requirements"].str.len()

print("\nRequirements Length:")

print(
    df.groupby("fraudulent")["requirements_length"].describe()
)
# --------------------------------------------------
# 22. Benefits Length vs Fraud
# --------------------------------------------------

df["benefits_length"] = df["benefits"].str.len()

print("\nBenefits Length:")

print(
    df.groupby("fraudulent")["benefits_length"].describe()
)
# --------------------------------------------------
# 23. Company Profile Length vs Fraud
# --------------------------------------------------

df["company_profile_length"] = df["company_profile"].str.len()

print("\nCompany Profile Length:")

print(
    df.groupby("fraudulent")["company_profile_length"].describe()
)
# --------------------------------------------------
# 24. Overall Text Length vs Fraud
# --------------------------------------------------

df["total_text_length"] = (
    df["title"].str.len()
    + df["company_profile"].str.len()
    + df["description"].str.len()
    + df["requirements"].str.len()
    + df["benefits"].str.len()
)

print("\nOverall Text Length:")

print(
    df.groupby("fraudulent")["total_text_length"].describe()
)
# --------------------------------------------------
# 25. EDA Summary
# --------------------------------------------------

print("\n" + "=" * 50)
print("EDA SUMMARY")
print("=" * 50)

print("\nTotal Job Postings:", len(df))

print("\nReal Jobs:", (df["fraudulent"] == 0).sum())
print("Fake Jobs:", (df["fraudulent"] == 1).sum())

print("\nFake Job Percentage:",
      round(df["fraudulent"].mean() * 100, 2), "%")

print("\nMissing Values:")
print(df.isnull().sum().sum())

print("\nEDA completed successfully!")