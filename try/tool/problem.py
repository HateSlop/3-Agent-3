# tool/problem.py

import pickle
import os
from typing import Any, Dict, List
from langchain_core.tools import tool

DATA_DIR = "data"

@tool
def merge_pickles() -> str:
    """
    data1.pkl, data2.pkl, data3.pkl을 읽어 하나로 합친 뒤
    data/data.pickle에 저장합니다.
    """

    input_files = ["data1.pkl", "data2.pkl", "data3.pkl"]
    merged_data = []

    # 파일 로드
    for file_name in input_files:
        file_path = os.path.join(DATA_DIR, file_name)

        if not os.path.exists(file_path):
            return f"❌ 파일을 찾을 수 없습니다: {file_path}"

        with open(file_path, "rb") as f:
            data = pickle.load(f)
            merged_data.append(data)

    # 결과 저장 경로
    output_path = os.path.join(DATA_DIR, "data.pickle")

    with open(output_path, "wb") as f:
        pickle.dump(merged_data, f)

    return f"✔ data.pickle 저장 완료 → {output_path}"


@tool
def filter_negative_sentiment() -> List[Dict[str, Any]]:
    """
    data/data.pickle에서 sentiment 값이 negative인 행만 추출합니다.
    """

    data_path = os.path.join(DATA_DIR, "data.pickle")

    if not os.path.exists(data_path):
        raise FileNotFoundError(f"❌ 파일을 찾을 수 없습니다: {data_path}")

    with open(data_path, "rb") as f:
        loaded_data = pickle.load(f)

    negative_rows: List[Dict[str, Any]] = []

    # data.pickle은 여러 리스트를 병합한 구조이므로 전부 순회합니다.
    for chunk in loaded_data if isinstance(loaded_data, list) else [loaded_data]:
        records = chunk if isinstance(chunk, list) else [chunk]

        for row in records:
            if isinstance(row, dict) and row.get("sentiment") == "negative":
                negative_rows.append(row)

    return negative_rows

