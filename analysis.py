import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

print("Libraries imported successfully!")
# Load dataset
df = pd.read_csv("dataset/loan_approval_dataset.csv")

# Display first 5 rows
print(df.head())
# Check dataset information
print("Dataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nDataset Information:")
df.info()

print("\nMissing Values:")
print(df.isnull().sum())
# Check duplicate records
print("Duplicate Rows:", df.duplicated().sum())

# Remove duplicate records
df = df.drop_duplicates()

# Clean column names
df.columns = df.columns.str.strip()

# Display updated column names
print("\nCleaned Column Names:")
print(df.columns.tolist())

print("\nData cleaning completed!")
# Check missing values
print("Missing Values:")
print(df.isnull().sum())

# Check duplicate records again
print("\nDuplicate Rows:", df.duplicated().sum())

# Check dataset shape
print("\nFinal Dataset Shape:", df.shape)

# Check data types
print("\nData Types:")
print(df.dtypes)
# Step 10: Exploratory Data Analysis

# Clean column names
df.columns = df.columns.str.strip()

# Statistical summary
print("Statistical Summary:")
print(df.describe())

# Loan approval and rejection count
print("\nLoan Status Analysis:")
print(df['loan_status'].value_counts())

# Average loan amount
print("\nAverage Loan Amount:")
print(df['loan_amount'].mean())

# Average applicant income
print("\nAverage Applicant Income:")
print(df['income_annum'].mean())
# Loan Approval Status Chart

import matplotlib.pyplot as plt
import seaborn as sns

df.columns = df.columns.str.strip()

plt.figure(figsize=(8, 5))

sns.countplot(data=df, x='loan_status')

plt.title("Loan Approval Status")
plt.xlabel("Loan Status")
plt.ylabel("Number of Applicants")

plt.tight_layout()
plt.savefig("screenshots/loan_approval_status.png")
plt.show()
# Applicant Income Distribution

plt.figure(figsize=(8, 5))

sns.histplot(df['income_annum'], bins=20, kde=True)

plt.title("Applicant Income Distribution")
plt.xlabel("Annual Income")
plt.ylabel("Number of Applicants")

plt.tight_layout()
plt.savefig("screenshots/income_distribution.png")
plt.show()
# Loan Amount Distribution

plt.figure(figsize=(8, 5))

sns.histplot(df['loan_amount'], bins=20, kde=True)

plt.title("Loan Amount Distribution")
plt.xlabel("Loan Amount")
plt.ylabel("Number of Applicants")

plt.tight_layout()
plt.savefig("screenshots/loan_amount_distribution.png")
plt.show()
# Credit Score Analysis

plt.figure(figsize=(8, 5))

sns.boxplot(data=df, x='loan_status', y='cibil_score')

plt.title("Credit Score vs Loan Status")
plt.xlabel("Loan Status")
plt.ylabel("CIBIL Score")

plt.tight_layout()
plt.savefig("screenshots/credit_score_analysis.png")
plt.show()
# Education vs Loan Status

plt.figure(figsize=(8, 5))

sns.countplot(data=df, x='education', hue='loan_status')

plt.title("Education vs Loan Approval")
plt.xlabel("Education Level")
plt.ylabel("Number of Applicants")

plt.tight_layout()
plt.savefig("screenshots/education_vs_loan_status.png")
plt.show()
# Loan Amount vs Loan Status

plt.figure(figsize=(8, 5))

sns.boxplot(data=df, x='loan_status', y='loan_amount')

plt.title("Loan Amount vs Loan Status")
plt.xlabel("Loan Status")
plt.ylabel("Loan Amount")

plt.tight_layout()
plt.savefig("screenshots/loan amount_vs_loan status.png")
plt.show()
# Self Employment vs Loan Status

plt.figure(figsize=(8, 5))

sns.countplot(data=df, x='self_employed', hue='loan_status')

plt.title("Self Employment vs Loan Approval")
plt.xlabel("Employment Status")
plt.ylabel("Number of Applicants")

plt.tight_layout()
plt.savefig("screenshots/selfemployment_vs_loanstatus.png")
plt.show()
# Loan Term vs Loan Status

plt.figure(figsize=(8, 5))

sns.countplot(data=df, x='loan_term', hue='loan_status')

plt.title("Loan Term vs Loan Approval")
plt.xlabel("Loan Term (Years)")
plt.ylabel("Number of Applicants")

plt.tight_layout()
plt.savefig("screenshots/loan term_vs_loan status.png")
plt.show()
# Step 19: Total Assets Analysis

df['total_assets'] = (
    df['residential_assets_value'] +
    df['commercial_assets_value'] +
    df['luxury_assets_value'] +
    df['bank_asset_value']
)

plt.figure(figsize=(8, 5))

sns.boxplot(data=df, x='loan_status', y='total_assets')

plt.title("Total Assets vs Loan Status")
plt.xlabel("Loan Status")
plt.ylabel("Total Assets")

plt.tight_layout()
plt.savefig("screenshots/total asset analysis.png")
plt.show()
# Step 20: Financial Risk Indicators

# Loan to Income Ratio
df['loan_to_income_ratio'] = (
    df['loan_amount'] / df['income_annum']
)

# Total Assets
df['total_assets'] = (
    df['residential_assets_value'] +
    df['commercial_assets_value'] +
    df['luxury_assets_value'] +
    df['bank_asset_value']
)

# Display financial indicators
print("Financial Risk Analysis")

print("\nAverage Loan to Income Ratio:")
print(df['loan_to_income_ratio'].mean())

print("\nAverage Total Assets:")
print(df['total_assets'].mean())

print("\nFinancial Risk Summary:")
print(df[['loan_amount', 'income_annum',
          'loan_to_income_ratio', 'total_assets']].head())
# Step 21: Loan Approval Rate Analysis

# Remove extra spaces from loan status values
df['loan_status'] = df['loan_status'].str.strip()

total_applicants = len(df)

approved = (df['loan_status'] == 'Approved').sum()
rejected = (df['loan_status'] == 'Rejected').sum()

approval_rate = (approved / total_applicants) * 100
rejection_rate = (rejected / total_applicants) * 100

print("LOAN APPROVAL ANALYSIS")

print("Total Applicants:", total_applicants)
print("Approved Loans:", approved)
print("Rejected Loans:", rejected)

print("Approval Rate:", round(approval_rate, 2), "%")
print("Rejection Rate:", round(rejection_rate, 2), "%")
# Step 22: Loan Approval Pie Chart

labels = ['Approved', 'Rejected']
values = [approved, rejected]

plt.figure(figsize=(7, 7))

plt.pie(
    values,
    labels=labels,
    autopct='%1.2f%%',
    startangle=90
)

plt.title("Loan Approval vs Rejection Rate")
plt.savefig("screenshots/loan approval piechart.png")
plt.show()
# Step 23: Average Income Analysis

income_analysis = df.groupby('loan_status')['income_annum'].mean()

print("Average Income by Loan Status:")
print(income_analysis)

plt.figure(figsize=(8, 5))

income_analysis.plot(kind='bar')

plt.title("Average Applicant Income by Loan Status")
plt.xlabel("Loan Status")
plt.ylabel("Average Annual Income")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("screenshots/average income analysis.png")
plt.show()
# Step 24: Average Loan Amount Analysis

loan_analysis = df.groupby('loan_status')['loan_amount'].mean()

print("Average Loan Amount by Status:")
print(loan_analysis)

plt.figure(figsize=(8, 5))

loan_analysis.plot(kind='bar')

plt.title("Average Loan Amount by Loan Status")
plt.xlabel("Loan Status")
plt.ylabel("Average Loan Amount")

plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("screenshots/average loan amount analysis.png")
plt.show()
# Step 25: Credit Score Category Analysis

df['credit_category'] = pd.cut(
    df['cibil_score'],
    bins=[0, 550, 700, 900],
    labels=['Low', 'Medium', 'High']
)

print("Credit Score Category Analysis:")
print(df.groupby('credit_category', observed=False)['loan_status'].value_counts())

plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x='credit_category',
    hue='loan_status'
)

plt.title("Credit Score Category vs Loan Status")
plt.xlabel("Credit Score Category")
plt.ylabel("Number of Applicants")

plt.tight_layout()
plt.savefig("screenshots/Credit Score Category Analysis.png")
plt.show()
# Step 26: Dependents vs Loan Status

plt.figure(figsize=(9, 5))

sns.countplot(
    data=df,
    x='no_of_dependents',
    hue='loan_status'
)

plt.title("Number of Dependents vs Loan Approval")
plt.xlabel("Number of Dependents")
plt.ylabel("Number of Applicants")

plt.tight_layout()
plt.savefig("screenshots/dependent_vs_loan status.png")
plt.show()
# Step 27: Education and Employment Analysis

plt.figure(figsize=(10, 5))

sns.countplot(
    data=df,
    x='education',
    hue='self_employed'
)

plt.title("Education vs Self Employment")
plt.xlabel("Education")
plt.ylabel("Number of Applicants")

plt.tight_layout()
plt.savefig("screenshots/Education and Employment Analysis.png")
plt.show()
# Step 28: Correlation Analysis

numerical_df = df.select_dtypes(include='number')

correlation = numerical_df.corr()

print("Correlation Matrix:")
print(correlation)

plt.figure(figsize=(12, 8))

sns.heatmap(
    correlation,
    annot=True,
    cmap='coolwarm',
    fmt='.2f'
)

plt.title("Financial Data Correlation Heatmap")
plt.tight_layout()
plt.savefig("screenshots/correletion analysiss.png")
plt.show()