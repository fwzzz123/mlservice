# app/services/data_service.py

import pandas as pd
import os


def read_uploaded_file(filepath: str) -> pd.DataFrame:
    ext = os.path.splitext(filepath)[1].lower()

    if ext == '.csv':
        return pd.read_csv(filepath)
    elif ext in ['.xls', '.xlsx']:
        return pd.read_excel(filepath)
    else:
        raise ValueError(f"不支持的文件格式: {ext}")
