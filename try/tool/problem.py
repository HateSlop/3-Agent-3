# tool/problem.py

import os
import pickle
import pandas as pd
from langchain_core.tools import tool

DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))


def _ensure_data_dir():
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR, exist_ok=True)


@tool("merge_pickles")
def merge_pickles() -> str:
    """
    data1.pkl, data2.pkl, data3.pkl 파일을 읽어 하나의 데이터프레임으로 병합한 뒤
    data.pickle로 저장합니다.
    """
    _ensure_data_dir()

    file_names = ["data1.pkl", "data2.pkl", "data3.pkl"]
    paths = [os.path.join(DATA_DIR, f) for f in file_names]

    # 존재 여부 체크
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        return f"다음 파일이 존재하지 않습니다: {', '.join(missing)}"

    dfs = []
    for p in paths:
        # 각 파일이 DataFrame이든, list of dicts든 pandas로 읽을 수 있게 처리
        obj = pickle.load(open(p, "rb"))
        if isinstance(obj, pd.DataFrame):
            dfs.append(obj)
        else:
            dfs.append(pd.DataFrame(obj))

    merged = pd.concat(dfs, ignore_index=True)

    out_path = os.path.join(DATA_DIR, "data.pickle")
    with open(out_path, "wb") as f:
        pickle.dump(merged, f)

    return f"병합 완료: {out_path}, 총 행 개수: {len(merged)}"


@tool("filter_negative_reviews")
def filter_negative_reviews() -> str:
    """
    data.pickle을 로드하여 sentiment == 'negative' 인 행만 필터링하고
    negative_reviews.pickle로 저장합니다.
    간단한 집계 정보도 문자열로 반환합니다.
    """
    _ensure_data_dir()

    data_path = os.path.join(DATA_DIR, "data.pickle")
    if not os.path.exists(data_path):
        return "data.pickle 파일이 없습니다. 먼저 merge_pickles 도구를 사용하여 병합하세요."

    df = pickle.load(open(data_path, "rb"))
    if not isinstance(df, pd.DataFrame):
        df = pd.DataFrame(df)

    if "sentiment" not in df.columns:
        return "데이터에 'sentiment' 컬럼이 없습니다."

    neg_df = df[df["sentiment"] == "negative"].copy()

    # 저장
    out_path = os.path.join(DATA_DIR, "negative_reviews.pickle")
    with open(out_path, "wb") as f:
        pickle.dump(neg_df, f)

    # 에이전트가 리포트 쓸 때 참고할 만한 요약 정보도 같이 리턴
    total = len(df)
    neg_cnt = len(neg_df)

    # 옵션: age_group, product_category 집계
    age_info = ""
    prod_info = ""

    if "age_group" in neg_df.columns and not neg_df.empty:
        top_age = neg_df["age_group"].value_counts().idxmax()
        age_info = f"가장 많은 age_group: {top_age}"
    if "product_category" in neg_df.columns and not neg_df.empty:
        top_cat = neg_df["product_category"].value_counts().idxmax()
        prod_info = f"가장 많은 product_category: {top_cat}"

    summary_parts = [
        f"전체 리뷰 수: {total}",
        f"부정 리뷰 수: {neg_cnt}",
    ]
    if age_info:
        summary_parts.append(age_info)
    if prod_info:
        summary_parts.append(prod_info)

    summary_text = " | ".join(summary_parts)

    return (
        f"부정 리뷰 필터링 완료: {out_path}\n"
        f"{summary_text}"
    )
