# tool/problem.py

import pickle
import os
import pandas as pd
from langchain_core.tools import tool

DATA_DIR = "data"


@tool
def merge_pickles() -> str:
    """
    Merge multiple pickle files (data1.pkl, data2.pkl, data3.pkl) into a single data.pickle file.
    This tool combines all customer review data from separate pickle files into one unified dataset.

    Returns:
        str: A message indicating success or failure of the merge operation.
    """
    try:
        # 병합할 pickle 파일 목록
        pickle_files = ["data1.pkl", "data2.pkl", "data3.pkl"]
        all_data = []

        # 각 pickle 파일 읽기
        for file_name in pickle_files:
            file_path = os.path.join(DATA_DIR, file_name)
            if not os.path.exists(file_path):
                return f"Error: {file_path} does not exist."

            with open(file_path, 'rb') as f:
                data = pickle.load(f)

                # list of dicts인 경우
                if isinstance(data, list):
                    all_data.extend(data)
                    print(f"Loaded {file_name}: {len(data)} rows")
                # DataFrame인 경우
                elif isinstance(data, pd.DataFrame):
                    all_data.extend(data.to_dict('records'))
                    print(f"Loaded {file_name}: {len(data)} rows")
                else:
                    return f"Error: Unsupported data type in {file_name}: {type(data)}"

        # DataFrame으로 변환
        merged_df = pd.DataFrame(all_data)

        # 병합된 데이터를 data.pickle로 저장
        output_path = os.path.join(DATA_DIR, "data.pickle")
        with open(output_path, 'wb') as f:
            pickle.dump(merged_df, f)

        return f"Successfully merged {len(pickle_files)} pickle files into data.pickle. Total rows: {len(merged_df)}"

    except Exception as e:
        return f"Error during merge: {str(e)}"


@tool
def filter_negative_reviews() -> str:
    """
    Load the merged data.pickle file and filter only negative sentiment reviews.
    Returns detailed statistics about negative reviews including age groups and product categories.

    Returns:
        str: Summary statistics and information about negative reviews.
    """
    try:
        # data.pickle 파일 읽기
        data_path = os.path.join(DATA_DIR, "data.pickle")
        if not os.path.exists(data_path):
            return "Error: data.pickle does not exist. Please merge pickle files first."

        with open(data_path, 'rb') as f:
            df = pickle.load(f)

        # sentiment가 'Negative' 또는 'negative'인 행만 필터링
        negative_df = df[df['sentiment'].str.lower() == 'negative']

        if len(negative_df) == 0:
            return "No negative reviews found in the dataset."

        # 통계 정보 수집
        total_reviews = len(df)
        negative_count = len(negative_df)
        negative_percentage = (negative_count / total_reviews) * 100

        # 연령대별 분석
        age_group_counts = negative_df['age_group'].value_counts()
        top_age_group = age_group_counts.index[0] if len(age_group_counts) > 0 else "Unknown"

        # 제품 카테고리별 분석
        category_counts = negative_df['product_category'].value_counts()
        top_category = category_counts.index[0] if len(category_counts) > 0 else "Unknown"

        # 리뷰 텍스트 샘플 (상위 5개)
        sample_reviews = negative_df['review_text'].head(5).tolist() if 'review_text' in negative_df.columns else []

        # 결과 메시지 생성
        result = f"""Negative Review Analysis Complete:

Total Reviews: {total_reviews}
Negative Reviews: {negative_count} ({negative_percentage:.2f}%)

Age Group Distribution:
{age_group_counts.to_string()}

Most Common Age Group: {top_age_group} ({age_group_counts.iloc[0]} reviews)

Product Category Distribution:
{category_counts.to_string()}

Most Common Product Category: {top_category} ({category_counts.iloc[0]} reviews)

Sample Negative Reviews:
"""
        for i, review in enumerate(sample_reviews, 1):
            result += f"\n{i}. {review[:100]}..." if len(str(review)) > 100 else f"\n{i}. {review}"

        return result

    except Exception as e:
        return f"Error during filtering: {str(e)}"

