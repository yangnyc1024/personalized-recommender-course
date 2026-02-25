# =========================
# Imports / 依赖导入
# =========================

import random

import polars as pl
from loguru import logger

from recsys.config import CustomerDatasetSize


# =========================
# DatasetSampler / 数据集采样器
# =========================
class DatasetSampler:
    """
    EN:
    Utility class for sampling a subset of customers and filtering transactions accordingly.
    This is typically used to:
      - speed up local iteration / notebook experimentation
      - create smaller “dev” datasets for debugging pipelines
      - standardize dataset sizes across runs (reproducibility)

    ZH:
    用于从客户表中抽样一部分客户，并据此过滤交易表（transactions）。
    常见用途：
      - 加速本地迭代/Notebook 实验
      - 构造更小的 dev 数据集便于调试
      - 统一不同环境的样本规模，并保证可复现

    Key behavior / 关键行为：
      - Sampling happens only on customers_df, then transactions_df is reduced via join
      - The random seed is fixed in `sample()` to ensure deterministic results

    Note / 注意：
      - 这里的抽样是“无放回”抽样（Polars sample n=... 默认不放回）
      - 需要确保 customers_df 的行数 >= n_customers，否则会报错
    """

    # EN: Mapping from dataset size enum -> number of customers sampled.
    # ZH: 将数据集大小枚举映射到抽样客户数
    _SIZES = {
        CustomerDatasetSize.LARGE: 50_000,
        CustomerDatasetSize.MEDIUM: 5_000,
        CustomerDatasetSize.SMALL: 1_000,
    }

    def __init__(self, size: CustomerDatasetSize) -> None:
        self._size = size

    @classmethod
    def get_supported_sizes(cls) -> dict:
        """
        EN:
        Return the supported size mapping. Useful for:
          - CLI help output
          - validation in config layer
          - debugging / introspection

        ZH:
        返回支持的 size -> 样本量 映射。常用于：
          - CLI 参数提示
          - 配置层校验
          - 调试时查看支持范围
        """
        return cls._SIZES

    def sample(
        self, customers_df: pl.DataFrame, transations_df: pl.DataFrame
    ) -> dict[str, pl.DataFrame]:
        """
        EN:
        Sample a fixed number of customers (based on `self._size`) and filter transactions
        to keep only those belonging to the sampled customers.

        ZH:
        按 `self._size` 对客户表抽样固定数量客户，并过滤交易表，
        只保留抽样客户对应的交易记录。

        Inputs / 输入:
          customers_df:
            - must include `customer_id`
            - should have at least n_customers rows
          transations_df:
            - must include `customer_id`
            - may contain transactions for all customers

        Returns / 返回:
          dict with:
            - "customers": sampled customer dataframe
            - "transactions": transactions filtered to sampled customers

        Production considerations / 生产级注意点:
          1) Reproducibility / 可复现：
             random.seed(27) is set per call, ensuring deterministic samples.
             However, Polars' `sample` may also take a `seed` argument (often preferred)
             to avoid relying on Python global RNG.
          2) Data integrity / 数据一致性：
             join is an inner join by default, so it drops transactions with customer_id
             not in the sampled set (expected).
          3) Column naming / 命名：
             参数名 `transations_df` 拼写像是 transactions_df 的 typo；
             只要全局一致，不影响运行，但建议统一，降低维护成本。
        """
        # EN: Fix RNG seed for deterministic sampling across runs.
        # ZH: 固定随机种子，保证每次抽样可复现
        random.seed(27)

        # EN: Determine how many customers to sample for the target size.
        # ZH: 根据 size 映射得到要抽样的客户数
        n_customers = self._SIZES[self._size]
        logger.info(f"Sampling {n_customers} customers.")

        # EN: Sample customers. This is a row-level random sample.
        # ZH: 对客户表随机抽样（行级抽样）
        customers_df = customers_df.sample(n=n_customers)

        # EN: Log the original transaction volume for observability.
        # ZH: 打日志：原始交易表总记录数，方便观测数据规模变化
        logger.info(
            f"Number of transactions for all the customers: {transations_df.height}"
        )

        # EN: Filter transactions to only sampled customers via join on customer_id.
        # ZH: 通过 customer_id join 来过滤交易，只保留抽样客户
        # Note: `customers_df.select("customer_id")` minimizes join payload.
        # 注意：只取 customer_id 列，减少 join 的数据量
        transations_df = transations_df.join(
            customers_df.select("customer_id"), on="customer_id"
        )

        # EN: Log filtered transaction volume.
        # ZH: 打日志：抽样客户对应的交易记录数
        logger.info(
            f"Number of transactions for the {n_customers} sampled customers: {transations_df.height}"
        )

        return {"customers": customers_df, "transactions": transations_df}

# =========================
# Customer feature utilities / 客户特征清洗与衍生
# =========================
def fill_missing_club_member_status(df: pl.DataFrame) -> pl.DataFrame:
    """
    EN:
    Fill missing values in `club_member_status` with the sentinel value "ABSENT".
    This makes the feature explicit rather than null, and is typically preferred for:
      - downstream models that cannot handle nulls
      - consistent category handling
      - easier aggregations and group-bys

    ZH:
    将 `club_member_status` 的缺失值填充为哨兵值 "ABSENT"。
    这样比保留 null 更稳健，常用于：
      - 下游模型不支持 null 的情况
      - 类别特征统一处理
      - 便于聚合分析与分组统计

    Parameters / 参数:
      df: Input DataFrame containing `club_member_status`.

    Returns / 返回:
      pl.DataFrame: DataFrame with filled `club_member_status`.
    """
    return df.with_columns(pl.col("club_member_status").fill_null("ABSENT"))


def drop_na_age(df: pl.DataFrame) -> pl.DataFrame:
    """
    EN:
    Drop rows where `age` is null. This enforces that age-based features
    (like age_group) are always well-defined.

    ZH:
    删除 `age` 为 null 的行，确保年龄相关特征（例如 age_group）可用且定义明确。

    Parameters / 参数:
      df: Input DataFrame containing `age`.

    Returns / 返回:
      pl.DataFrame: DataFrame with null `age` rows removed.
    """
    return df.drop_nulls(subset=["age"])


def create_age_group() -> pl.Expr:
    """
    EN:
    Create a Polars expression that buckets numeric age into categorical bands.
    This is a common feature-engineering step for:
      - reducing noise in raw numeric age
      - capturing non-linear effects with discrete bins
      - improving interpretability of segments

    ZH:
    创建一个 Polars 表达式，将数值年龄分箱为离散年龄段。
    常用于：
      - 降低 raw age 的噪音
      - 用分段捕捉非线性效应
      - 提升分群/解释性

    Bucket definition / 分箱定义:
      0-18, 19-25, 26-35, 36-45, 46-55, 56-65, else 66+

    Edge cases / 边界条件:
      - Negative ages will fall into the "66+" bucket due to `.otherwise(...)`,
        which is probably not desired.
        If your data can contain invalid ages, consider adding:
          `when(pl.col("age") < 0).then(pl.lit("UNKNOWN"))`
      - `is_between(a, b)` is inclusive by default in Polars, which matches the intent here.

    Returns / 返回:
      pl.Expr: Expression producing `age_group`.
    """
    return (
        pl.when(pl.col("age").is_between(0, 18))
        .then(pl.lit("0-18"))
        .when(pl.col("age").is_between(19, 25))
        .then(pl.lit("19-25"))
        .when(pl.col("age").is_between(26, 35))
        .then(pl.lit("26-35"))
        .when(pl.col("age").is_between(36, 45))
        .then(pl.lit("36-45"))
        .when(pl.col("age").is_between(46, 55))
        .then(pl.lit("46-55"))
        .when(pl.col("age").is_between(56, 65))
        .then(pl.lit("56-65"))
        .otherwise(pl.lit("66+"))
    ).alias("age_group")


def compute_features_customers(
    df: pl.DataFrame, drop_null_age: bool = False
) -> pl.DataFrame:
    """
    EN:
    Clean and transform the raw customer table into a modeling-ready feature table.

    This function performs:
      1) Schema validation: ensure required columns exist
      2) Fill missing club_member_status with "ABSENT"
      3) Drop rows with missing age (via drop_na_age)
      4) Create `age_group` categorical feature
      5) Cast `age` to Float64 for consistent numeric type
      6) Select and order output columns

    ZH:
    将原始 customer 表清洗并转换为可直接用于建模的特征表。

    具体步骤：
      1) Schema 校验：确保必需列存在
      2) club_member_status 缺失填充为 "ABSENT"
      3) 删除 age 缺失行（drop_na_age）
      4) 生成年龄段特征 `age_group`
      5) 将 age 统一 cast 为 Float64（避免 int/float 混用）
      6) 选择并固定输出列顺序

    Important note / 重要说明:
      - As currently written, the pipeline ALWAYS drops null ages via `.pipe(drop_na_age)`.
        That makes the `drop_null_age` flag effectively redundant in most cases.
        (The conditional block at the end will do nothing because null ages are already removed.)
      - If the intent is “optionally drop null ages”, you'd remove `.pipe(drop_na_age)`
        and rely on the flag. Here we only annotate—不改你现有逻辑。

    Args / 参数:
      df: Input customer DataFrame.
      drop_null_age: (currently redundant) whether to drop null ages at the end.

    Returns / 返回:
      pl.DataFrame: Cleaned feature DataFrame with columns:
        customer_id, club_member_status, age, postal_code, age_group

    Raises / 异常:
      ValueError: If required columns are missing.
    """
    # EN: Schema guard to fail fast with a clear error message.
    # ZH: 必需列校验，尽早失败并给出清晰错误信息
    required_columns = ["customer_id", "club_member_status", "age", "postal_code"]
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(
            f"Columns {', '.join(missing_columns)} not found in the DataFrame"
        )

    # EN: Use `.pipe` to make the transformation chain readable and testable.
    # ZH: 使用 `.pipe` 形成清晰可读的流水线，便于单元测试和复用
    df = (
        df.pipe(fill_missing_club_member_status)
        # EN: Drop null ages early so age-based features are valid.
        # ZH: 提前删除 age 缺失行，保证后续 age_group 等特征可计算
        .pipe(drop_na_age)
        # EN: Add derived columns:
        #   - age_group bucketing
        #   - cast age to Float64
        # ZH: 增加派生列：年龄分箱 + age 类型统一
        .with_columns([create_age_group(), pl.col("age").cast(pl.Float64)])
        # EN: Select and order columns to provide a stable contract to downstream code.
        # ZH: 固定输出列和顺序，给下游一个稳定的数据契约
        .select(
            ["customer_id", "club_member_status", "age", "postal_code", "age_group"]
        )
    )

    # EN: Optional cleanup (currently redundant because null ages were already dropped).
    # ZH: 可选的再次清洗（目前由于上面已 drop，通常不会生效）
    if drop_null_age is True:
        df = df.drop_nulls(subset=["age"])

    return df
