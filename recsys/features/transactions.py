"""
EN: Feature engineering utilities for transaction data (Polars/Pandas/Numpy + Hopsworks UDF).
CN: 交易数据特征工程工具函数（Polars/Pandas/Numpy + Hopsworks UDF）。

Design notes / 设计说明：
- EN: Prefer Polars-native expressions for performance and type stability; avoid row-wise Python apply on large data.
- CN: 尽量用 Polars 原生表达式保证性能与类型稳定；避免在大数据上做逐行 Python apply。
- EN: Keep datetime handling explicit (timezone/units) and document epoch units clearly.
- CN: 明确时间字段的语义（时区/单位），并清晰标注 epoch 的单位。
"""


import numpy as np
import pandas as pd
import polars as pl
from hopsworks import udf



# =========================
# Column-level transformers
# 列级转换函数
# =========================

def convert_article_id_to_str(df: pl.DataFrame) -> pl.Series:
    """
    EN: Convert the 'article_id' column to UTF-8 string type.
        This is typically required when IDs are stored as integers but must be treated as categorical/string.
    CN: 将 'article_id' 列转换为 UTF-8 字符串类型。
        常用于原始数据里 article_id 是整数，但建模/特征存储需要把它当作类别/字符串处理的场景。

    Parameters / 参数:
    - df (pl.DataFrame):
        EN: Input DataFrame containing the 'article_id' column.
        CN: 包含 'article_id' 列的输入 DataFrame。

    Returns / 返回:
    - pl.Series:
        EN: 'article_id' as strings (Utf8).
        CN: 转换后的 'article_id' 字符串列（Utf8）。

    Pitfalls / 注意:
    - EN: Missing column will raise a Polars error. Validate schema upstream if needed.
    - CN: 如果缺列会直接报错；如需更健壮请在上游校验 schema。
    """
    return df["article_id"].cast(pl.Utf8)


def convert_t_dat_to_datetime(df: pl.DataFrame) -> pl.Series:
    """
    EN: Convert the 't_dat' column to datetime type.
        Useful when 't_dat' comes as string (e.g., '2020-09-17') and downstream logic expects datetime.
    CN: 将 't_dat' 列转换为 datetime 类型。
        适用于 't_dat' 是字符串（如 '2020-09-17'），而下游特征提取需要 datetime 的场景。

    Parameters / 参数:
    - df (pl.DataFrame):
        EN: Input DataFrame containing 't_dat'.
        CN: 包含 't_dat' 的输入 DataFrame。

    Returns / 返回:
    - pl.Series:
        EN: Parsed datetime series (Polars Series).
        CN: 转换后的 datetime 列（Polars Series）。

    Implementation detail / 实现细节:
    - EN: This implementation goes through pandas to leverage robust parsing in pd.to_datetime.
          It is convenient but can be slower for very large data.
    - CN: 这里通过 pandas 的 pd.to_datetime 做解析，兼容性强但在超大数据上可能更慢。

    Recommended alternative / 推荐替代方案:
    - EN: If input is ISO date strings, prefer Polars: pl.col("t_dat").str.to_datetime(...)
    - CN: 如果是标准日期字符串，建议直接用 Polars：pl.col("t_dat").str.to_datetime(...)
    """
    # EN: Convert to pandas Series for parsing, then back to Polars Series.
    # CN: 先转 pandas 解析，再转回 Polars。
    return pl.from_pandas(pd.to_datetime(df["t_dat"].to_pandas()))


def get_year_feature(df: pl.DataFrame) -> pl.Series:
    """
    EN: Extract year from 't_dat' (datetime column).
    CN: 从 't_dat'（datetime 列）提取年份。

    Notes / 说明:
    - EN: Requires df['t_dat'] to be a Polars datetime/date type. If it is string, convert first.
    - CN: 要求 df['t_dat'] 已是 Polars datetime/date 类型；若是字符串需先转换。
    """
    return df["t_dat"].dt.year()


def get_month_feature(df: pl.DataFrame) -> pl.Series:
    """
    EN: Extract month (1-12) from 't_dat'.
    CN: 从 't_dat' 提取月份（1-12）。
    """
    return df["t_dat"].dt.month()


def get_day_feature(df: pl.DataFrame) -> pl.Series:
    """
    EN: Extract day-of-month (1-31) from 't_dat'.
    CN: 从 't_dat' 提取日（1-31）。
    """
    return df["t_dat"].dt.day()


def get_day_of_week_feature(df: pl.DataFrame) -> pl.Series:
    """
    EN: Extract day-of-week from 't_dat'.
        In Polars, dt.weekday() returns 0..6 (Monday=0, Sunday=6).
    CN: 从 't_dat' 提取星期几。
        Polars 的 dt.weekday() 返回 0..6（周一=0，周日=6）。

    Tip / 小贴士:
    - EN: If you want Sunday=0 convention, you can map: (weekday + 1) % 7
    - CN: 如果希望周日=0，可用：(weekday + 1) % 7 做映射
    """
    return df["t_dat"].dt.weekday()

# ==========================================
# Cyclical encoding (month -> sin/cos)
# 周期特征编码（月份 -> sin/cos）
# ==========================================
def calculate_month_sin_cos(month: pl.Series) -> pl.DataFrame:
    """
    EN: Compute sine/cosine encoding for month to represent cyclical seasonality.
        This maps month values onto a unit circle so that December and January are close in feature space.
    CN: 对月份做 sin/cos 周期编码，用于表达季节性循环。
        通过映射到单位圆，让 12 月与 1 月在特征空间中相邻。

    Parameters / 参数:
    - month (pl.Series):
        EN: Month values, typically 1..12 (integers).
        CN: 月份值，一般为 1..12（整数）。

    Returns / 返回:
    - pl.DataFrame:
        EN: DataFrame with columns ['month_sin', 'month_cos'].
        CN: 包含 ['month_sin', 'month_cos'] 两列的 DataFrame。

    Performance note / 性能说明:
    - EN: month.apply(lambda ...) is Python-level row-wise and can be slow at scale.
          Prefer Polars expressions in pipeline code (see compute_features_transactions).
    - CN: month.apply(lambda ...) 是 Python 逐行执行，大数据会慢。
          在主 pipeline 里建议用 Polars 表达式（见 compute_features_transactions）。

    Math / 数学形式:
    - EN: sin(2π * month / 12), cos(2π * month / 12)
    - CN: sin(2π * month / 12), cos(2π * month / 12)
    """
    C = 2 * np.pi / 12
    return pl.DataFrame(
        {
            "month_sin": month.apply(lambda x: np.sin(x * C)),
            "month_cos": month.apply(lambda x: np.cos(x * C)),
        }
    )


def convert_t_dat_to_epoch_milliseconds(df: pl.DataFrame) -> pl.Series:
    """
    EN: Convert 't_dat' (datetime) into epoch milliseconds (ms since Unix epoch).
    CN: 将 't_dat'（datetime）转换为 epoch 毫秒（自 Unix epoch 起的毫秒数）。

    IMPORTANT / 重要:
    - EN: In Polars, casting datetime to Int64 yields microseconds by default for Datetime type.
          Dividing by 1_000 converts microseconds -> milliseconds.
    - CN: Polars 中 Datetime cast(Int64) 默认是微秒（microseconds）。
          除以 1_000 才是微秒 -> 毫秒。

    But your original code used // 1_000_000:
    - EN: // 1_000_000 converts microseconds -> seconds (NOT milliseconds).
    - CN: // 1_000_000 是微秒 -> 秒（不是毫秒）。

    To truly get milliseconds:
    - EN: use // 1_000
    - CN: 应使用 // 1_000

    Returns / 返回:
    - pl.Series:
        EN: Epoch milliseconds as Int64.
        CN: Int64 类型的 epoch 毫秒。
    """
    return df["t_dat"].cast(pl.Int64) // 1_000_000
# =========================
# Hopsworks on-demand UDFs
# Hopsworks 按需特征 UDF
# =========================

@udf(return_type = float, mode="pandas")
def month_sin(month :pd.Series):
    """
    EN: On-demand feature transformation (Hopsworks UDF):
        Compute sine encoding for the month to capture cyclicality.
    CN: 按需特征转换（Hopsworks UDF）：
        计算月份的 sin 周期编码，用于捕捉周期性。

    Parameters / 参数:
    - month (pd.Series):
        EN: Month values (usually 1..12).
        CN: 月份值（通常 1..12）。

    Returns / 返回:
    - pd.Series:
        EN: sin(2π * month / 12)
        CN: sin(2π * month / 12)

    Production notes / 生产注意事项:
    - EN: Ensure month is numeric; if month can be null, consider filling or returning NaN.
    - CN: 确保 month 为数值；如果可能为空，需考虑填补或返回 NaN。
    """
    return np.sin(month * (2 * np.pi / 12))

@udf(return_type = float, mode="pandas")
def month_cos(month :pd.Series):
    """
    EN: On-demand feature transformation (Hopsworks UDF):
        Compute cosine encoding for the month to capture cyclicality.
    CN: 按需特征转换（Hopsworks UDF）：
        计算月份的 cos 周期编码，用于捕捉周期性。

    Parameters / 参数:
    - month (pd.Series):
        EN: Month values (usually 1..12).
        CN: 月份值（通常 1..12）。

    Returns / 返回:
    - pd.Series:
        EN: cos(2π * month / 12)
        CN: cos(2π * month / 12)
    """
    return np.cos(month * (2 * np.pi / 12))

# ======================================
# Main pipeline feature computation
# 主 pipeline 特征计算
# ======================================

def compute_features_transactions(df: pl.DataFrame) -> pl.DataFrame:
    """
    EN: Prepare transaction data by performing a sequence of feature transformations.

    Steps / 步骤:
    1) EN: Cast 'article_id' to string (Utf8).
       CN: 将 'article_id' 转为字符串（Utf8）。
    2) EN: Derive calendar features from 't_dat' (year, month, day, weekday).
       CN: 从 't_dat' 派生日历特征（年、月、日、星期）。
    3) EN: Convert 't_dat' to epoch time for downstream systems that prefer numeric time.
       CN: 将 't_dat' 转为 epoch 数值时间，便于某些下游系统使用数值时间戳。

    Parameters / 参数:
    - df (pl.DataFrame):
        EN: Input transactions table. Must contain columns ['article_id', 't_dat'].
        CN: 输入交易表，至少包含 ['article_id', 't_dat'] 两列。

    Returns / 返回:
    - pl.DataFrame:
        EN: Transformed DataFrame with added columns:
            ['year', 'month', 'day', 'day_of_week'] and updated 'article_id', 't_dat'.
        CN: 增加特征列后的 DataFrame：
            新增 ['year', 'month', 'day', 'day_of_week']，并更新 'article_id', 't_dat' 的类型/表示。

    Data contract / 数据契约:
    - EN: This function assumes df['t_dat'] is already a Polars Date/Datetime.
          If it's a string, do the conversion upstream (recommended) to avoid silent bugs.
    - CN: 假设 df['t_dat'] 已是 Polars Date/Datetime；
          如果是字符串，建议在上游先转换，避免潜在的类型/解析问题。

    IMPORTANT / 重要（时间单位）:
    - EN: Polars datetime cast to Int64 is microseconds; use // 1_000 for milliseconds.
         The original code used // 1_000_000, which yields seconds.
    - CN: Polars datetime cast(Int64) 默认微秒；要毫秒应 // 1_000。
         你原始代码 // 1_000_000 得到的是秒。
    """
    return (
        df.with_columns(
            [
                pl.col("article_id").cast(pl.Utf8).alias("article_id"),
            ]
        )
        .with_columns(
            [
                pl.col("t_dat").dt.year().alias("year"),
                pl.col("t_dat").dt.month().alias("month"),
                pl.col("t_dat").dt.day().alias("day"),
                pl.col("t_dat").dt.weekday().alias("day_of_week"),
            ]
        )
        .with_columns([(pl.col("t_dat").cast(pl.Int64) // 1_000_000).alias("t_dat")])
    )
