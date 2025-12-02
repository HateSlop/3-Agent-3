# tool/problem.py

import pickle
import os
import pandas as pd
from langchain_core.tools import tool

DATA_DIR = "data"


@tool
def merge_pickles() -> str:
    """
    여러 개로 분리된 pickle 파일들(data1.pkl, data2.pkl, data3.pkl)을 하나의 data.pickle 파일로 병합합니다.
    
    Returns:
        str: 병합 완료 메시지
    """
    merged_data = []
    pickle_files = ["data1.pkl", "data2.pkl", "data3.pkl"]
    
    # 각 pickle 파일 읽기
    for filename in pickle_files:
        filepath = os.path.join(DATA_DIR, filename)
        if os.path.exists(filepath):
            with open(filepath, 'rb') as f:
                data = pickle.load(f)
                # 리스트인 경우 extend, 아니면 append
                if isinstance(data, list):
                    merged_data.extend(data)
                else:
                    merged_data.append(data)
        else:
            return f"Error: {filepath} 파일을 찾을 수 없습니다."
    
    # 병합된 데이터를 data.pickle로 저장
    output_path = os.path.join(DATA_DIR, "data.pickle")
    with open(output_path, 'wb') as f:
        pickle.dump(merged_data, f)
    
    return f"성공적으로 {len(pickle_files)}개의 pickle 파일을 병합하여 {output_path}에 저장했습니다. 총 {len(merged_data)}개의 데이터가 포함되어 있습니다."


@tool
def filter_negative_reviews() -> str:
    """
    data/data.pickle 파일을 불러와서 sentiment가 'negative'인 리뷰만 필터링합니다.
    필터링된 결과를 요약하여 반환합니다.
    
    Returns:
        str: 필터링 결과 요약 정보 (총 개수, age_group 분포, product_category 분포 등)
    """
    filepath = os.path.join(DATA_DIR, "data.pickle")
    
    if not os.path.exists(filepath):
        return f"Error: {filepath} 파일을 찾을 수 없습니다. 먼저 merge_pickles tool을 실행하여 데이터를 병합해주세요."
    
    # pickle 파일 로드
    with open(filepath, 'rb') as f:
        data = pickle.load(f)
    
    # 데이터를 DataFrame으로 변환
    if isinstance(data, pd.DataFrame):
        df = data
    elif isinstance(data, list):
        df = pd.DataFrame(data)
    else:
        return f"Error: 지원하지 않는 데이터 형식입니다. 리스트 또는 DataFrame이 필요합니다."
    
    # sentiment가 'negative'인 행만 필터링
    if 'sentiment' not in df.columns:
        return f"Error: 'sentiment' 컬럼을 찾을 수 없습니다. 사용 가능한 컬럼: {list(df.columns)}"
    
    negative_reviews = df[df['sentiment'].str.lower() == 'negative'].copy()
    
    if len(negative_reviews) == 0:
        return "부정적인 리뷰(sentiment == 'negative')가 없습니다."
    
    # 요약 정보 생성
    total_count = len(negative_reviews)
    
    # age_group 분포
    age_group_info = ""
    if 'age_group' in negative_reviews.columns:
        age_group_counts = negative_reviews['age_group'].value_counts()
        age_group_info = f"\n가장 많은 age_group: {age_group_counts.index[0]} ({age_group_counts.iloc[0]}개)"
    
    # product_category 분포
    product_category_info = ""
    if 'product_category' in negative_reviews.columns:
        product_category_counts = negative_reviews['product_category'].value_counts()
        product_category_info = f"\n가장 많은 product_category: {product_category_counts.index[0]} ({product_category_counts.iloc[0]}개)"
    
    # 필터링된 데이터를 다시 저장 (선택사항)
    filtered_output_path = os.path.join(DATA_DIR, "negative_reviews.pickle")
    with open(filtered_output_path, 'wb') as f:
        pickle.dump(negative_reviews, f)
    
    result = f"부정적인 리뷰 필터링 완료:\n총 {total_count}개의 부정 리뷰를 찾았습니다.{age_group_info}{product_category_info}\n필터링된 데이터는 {filtered_output_path}에 저장되었습니다."
    
    return result

