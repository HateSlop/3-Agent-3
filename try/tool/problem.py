# tool/problem.py

import pickle
import os
import pandas as pd
from langchain_core.tools import tool

DATA_DIR = "data"


@tool
def merge_pickles() -> str:
    """
    Merge data1.pkl, data2.pkl, data3.pkl into a single data.pkl file.
    Returns a success message with the number of rows in the merged dataset.
    """
    try:
        # Load the three pickle files
        data1_path = os.path.join(DATA_DIR, "data1.pkl")
        data2_path = os.path.join(DATA_DIR, "data2.pkl")
        data3_path = os.path.join(DATA_DIR, "data3.pkl")

        with open(data1_path, "rb") as f:
            data1 = pickle.load(f)
        with open(data2_path, "rb") as f:
            data2 = pickle.load(f)
        with open(data3_path, "rb") as f:
            data3 = pickle.load(f)

        # Convert to DataFrames if they are lists
        if isinstance(data1, list):
            df1 = pd.DataFrame(data1)
        else:
            df1 = data1

        if isinstance(data2, list):
            df2 = pd.DataFrame(data2)
        else:
            df2 = data2

        if isinstance(data3, list):
            df3 = pd.DataFrame(data3)
        else:
            df3 = data3

        # Merge all dataframes
        merged_df = pd.concat([df1, df2, df3], ignore_index=True)

        # Save merged data
        output_path = os.path.join(DATA_DIR, "data.pkl")
        with open(output_path, "wb") as f:
            pickle.dump(merged_df, f)

        return f"Successfully merged 3 pickle files into data.pkl. Total rows: {len(merged_df)}"

    except Exception as e:
        return f"Error merging pickle files: {str(e)}"


@tool
def filter_negative_reviews() -> str:
    """
    Load the merged data.pkl file and filter rows where sentiment == 'Negative'.
    Returns statistics and insights about the negative reviews including:
    - Total count of negative reviews
    - Most common age_group
    - Most common product_category
    - Sample review texts
    """
    try:
        # Load merged data
        data_path = os.path.join(DATA_DIR, "data.pkl")

        if not os.path.exists(data_path):
            return "Error: data.pkl not found. Please merge the pickle files first using merge_pickles tool."

        with open(data_path, "rb") as f:
            df = pickle.load(f)

        # Filter negative sentiment rows
        negative_df = df[df['sentiment'] == 'Negative'].copy()

        if len(negative_df) == 0:
            return "No negative reviews found in the dataset."

        # Calculate statistics
        total_negative = len(negative_df)
        total_reviews = len(df)
        negative_percentage = (total_negative / total_reviews) * 100

        # Most common age_group
        age_group_counts = negative_df['age_group'].value_counts()
        most_common_age = age_group_counts.index[0] if len(age_group_counts) > 0 else "N/A"
        age_count = age_group_counts.iloc[0] if len(age_group_counts) > 0 else 0

        # Most common product_category
        category_counts = negative_df['product_category'].value_counts()
        most_common_category = category_counts.index[0] if len(category_counts) > 0 else "N/A"
        category_count = category_counts.iloc[0] if len(category_counts) > 0 else 0

        # Sample reviews
        sample_reviews = negative_df['review_text'].head(5).tolist()

        # Build detailed result string
        result = f"""Negative Review Analysis Results:

Total Reviews: {total_reviews}
Negative Reviews: {total_negative} ({negative_percentage:.2f}%)

Most Common Age Group: {most_common_age} ({age_count} reviews)
Age Group Distribution:
{age_group_counts.to_string()}

Most Common Product Category: {most_common_category} ({category_count} reviews)
Product Category Distribution:
{category_counts.to_string()}

Sample Negative Reviews:
"""
        for i, review in enumerate(sample_reviews, 1):
            result += f"\n{i}. {review}"

        return result

    except Exception as e:
        return f"Error filtering negative reviews: {str(e)}"
