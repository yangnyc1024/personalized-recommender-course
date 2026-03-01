import logging
import math
import random
from datetime import datetime

import hopsworks
import pandas as pd
import streamlit as st


# -----------------------------------------------------------------------------
# Logging setup / 日志配置
# -----------------------------------------------------------------------------
# EN: Configure the root logging level for the app so we can trace runtime behavior.
# CN: 配置应用的全局日志级别，便于追踪运行时行为与排查问题。
logging.basicConfig(level=logging.INFO)

# EN: Module-level logger. Prefer per-module loggers for structured, searchable logs.
# CN: 模块级 logger。推荐按模块创建 logger，日志更易检索与定位。
logger = logging.getLogger(__name__)


class FeatureGroupUpdater:
    # -----------------------------------------------------------------------------
    # EN: FeatureGroupUpdater
    #     A small service object that:
    #       1) Connects to Hopsworks Feature Store once per Streamlit session
    #       2) Prepares/validates dataframes for insertion
    #       3) Inserts transactions and interactions into their respective feature groups
    #
    # CN: FeatureGroupUpdater
    #     一个轻量服务对象，用于：
    #       1) 在 Streamlit session 内复用一次 Hopsworks Feature Store 连接
    #       2) 准备/校验待写入的 DataFrame（类型、字段）
    #       3) 将交易与交互数据写入对应的 Feature Group
    # -----------------------------------------------------------------------------

    def __init__(self):
        """
        EN: Initialize the updater and ensure feature groups are ready in session_state.
        CN: 初始化更新器，并确保在 session_state 中已准备好所需的 Feature Group 连接。
        """
        """Initialize the FeatureGroup updater"""
        self._initialize_feature_groups()

    def _initialize_feature_groups(self) -> None:
        """Initialize connection to Hopsworks Feature Groups"""
        """
        EN: Establish connection to Hopsworks and cache Feature Groups in Streamlit session_state.
            - Uses session_state to avoid repeated logins/re-initialization on reruns.
            - Initializes:
                * interactions feature group (name="interactions", version=1)
                * transactions feature group (name="transactions", version=1)

        CN: 连接 Hopsworks 并把 Feature Group 缓存在 Streamlit 的 session_state 中。
            - 通过 session_state 避免 Streamlit rerun 时重复 login/初始化
            - 初始化：
                * interactions 特征组（name="interactions", version=1）
                * transactions 特征组（name="transactions", version=1）
        """
        try:
            # EN: Only initialize once per Streamlit session.
            # CN: 每个 Streamlit session 只初始化一次。
            if "feature_group" not in st.session_state:
                logger.info("📡 Initializing Hopsworks Feature Groups connection...")

                # EN: Login to Hopsworks; credentials are typically provided via environment/config.
                # CN: 登录 Hopsworks；凭证通常通过环境变量/配置提供。
                project = hopsworks.login()

                # EN: Get the Feature Store handle to fetch feature groups.
                # CN: 获取 Feature Store 句柄，用于读取/写入 feature groups。
                fs = project.get_feature_store()

                # Initialize interactions feature group

                # EN: Feature group used for online interactions (click/ignore/etc.) data.
                # CN: 用于写入用户交互数据（点击/忽略等）的特征组。
                st.session_state.feature_group = fs.get_feature_group(
                    name="interactions",
                    version=1,
                )


                # EN: Feature group used for transactions/purchases events.
                # CN: 用于写入交易/购买事件的特征组。
                # Initialize transactions feature group
                st.session_state.transactions_fg = fs.get_feature_group(
                    name="transactions",
                    version=1,
                )
                logger.info("✅ Feature Groups connection established")

        except Exception as e:
            # EN: Log and surface errors in Streamlit UI; re-raise to fail fast.
            # CN: 记录错误并在 Streamlit UI 中提示；同时抛出异常以便快速失败。
            logger.error(f"Failed to initialize Feature Groups connection: {str(e)}")
            st.error(
                "❌ Failed to connect to Feature Groups. Check terminal for details."
            )
            raise

    def _prepare_transaction_for_insertion(self, purchase_data: dict) -> pd.DataFrame:
        """Prepare transaction data for insertion into transactions feature group"""
        """
        EN: Convert a purchase payload into a single-row DataFrame with schema aligned
            to the 'transactions' feature group.

            Input purchase_data is expected to contain at least:
              - customer_id
              - article_id

            This method also enriches the record with:
              - event time (t_dat as Unix seconds)
              - random price (demo / simulation)
              - time-derived features (year/month/day/day_of_week)
              - cyclic month encodings (month_sin, month_cos)

        CN: 将一次购买事件（dict）转换为与 'transactions' 特征组 schema 对齐的单行 DataFrame。

            purchase_data 至少应包含：
              - customer_id
              - article_id

            同时补充生成：
              - 事件时间（t_dat：Unix 秒）
              - 随机价格（演示/模拟用途）
              - 时间衍生特征（year/month/day/day_of_week）
              - 月份周期编码（month_sin, month_cos）
        """
        try:
            # EN: Current timestamp is used as event time.
            # CN: 当前时间作为事件发生时间。
            timestamp = datetime.now()


            # EN: Build a single transaction record (dictionary).
            # CN: 构造单条交易记录（字典）。
            transaction = {
                # EN: Unix timestamp in seconds (int) for event time.
                # CN: 事件时间的 Unix 秒级时间戳（int）。
                "t_dat": int(timestamp.timestamp()),
                
                # EN: IDs stored as strings to avoid numeric truncation and keep consistency.
                # CN: ID 强制转为字符串，避免数值截断并保持一致性。
                "customer_id": str(purchase_data["customer_id"]),
                "article_id": str(purchase_data["article_id"]),

                # EN: Random price for demo; in real systems this comes from actual transaction data.
                # CN: 随机价格用于演示；真实系统应来自实际交易金额。
                "price": round(random.uniform(10, 140), 2),

                # EN: Channel id; hard-coded here (e.g., 2 could indicate online).
                # CN: 渠道 ID；此处硬编码（例如 2 表示线上渠道）。
                "sales_channel_id": 2,

                # EN: Calendar features.
                # CN: 日历类特征。
                "year": timestamp.year,
                "month": timestamp.month,
                "day": timestamp.day,
                "day_of_week": timestamp.weekday(),

                # EN: Cyclical encoding for month to preserve seasonality.
                # CN: 月份的周期编码，用于刻画季节性（避免 12 月与 1 月距离“远”的问题）。
                "month_sin": math.sin(2 * math.pi * timestamp.month / 12),
                "month_cos": math.cos(2 * math.pi * timestamp.month / 12),
            }

            # EN: Make a single-row DataFrame for insertion API.
            # CN: 生成单行 DataFrame 以适配写入接口。
            df = pd.DataFrame([transaction])

            # Ensure correct data types
            # EN: Enforce dtypes to match the feature group schema; prevents insertion failures.
            # CN: 强制类型对齐特征组 schema；避免写入失败或隐式类型转换导致的问题。
            df["t_dat"] = df["t_dat"].astype("int64")
            df["customer_id"] = df["customer_id"].astype(str)
            df["article_id"] = df["article_id"].astype(str)
            df["price"] = df["price"].astype("float64")
            df["sales_channel_id"] = df["sales_channel_id"].astype("int64")
            df["year"] = df["year"].astype("int32")
            df["month"] = df["month"].astype("int32")
            df["day"] = df["day"].astype("int32")
            df["day_of_week"] = df["day_of_week"].astype("int32")
            df["month_sin"] = df["month_sin"].astype("float64")
            df["month_cos"] = df["month_cos"].astype("float64")

            logger.info(f"Prepared transaction for insertion: {transaction}")
            return df

        except Exception as e:
            # EN: Return None to indicate preparation failure; caller handles it.
            # CN: 返回 None 表示准备失败；由调用方处理。
            logger.error(f"Error preparing transaction data: {str(e)}")
            return None

    def insert_transaction(self, purchase_data: dict) -> bool:
        """Insert a single transaction into transactions feature group"""
        """
        EN: Insert a single transaction record into the 'transactions' feature group.
            Returns True on success, False otherwise.

        CN: 将单条交易写入 'transactions' 特征组。
            成功返回 True，失败返回 False。
        """
        try:
            # EN: Convert request payload into a schema-valid DataFrame.
            # CN: 将输入 payload 转成 schema 合法的 DataFrame。
            transaction_df = self._prepare_transaction_for_insertion(purchase_data)

            if transaction_df is not None:


                logger.info("Inserting transaction...")
                # EN: Show Streamlit spinner for better UX during insertion.
                # CN: 写入期间展示 Streamlit spinner，提升交互体验。
                with st.spinner("💫 Recording transaction..."):
                    # EN: multi_part_insert is used for efficient ingestion.
                    # CN: multi_part_insert 用于更高效的批量/分片写入。
                    st.session_state.transactions_fg.multi_part_insert(transaction_df)
                logger.info("✅ Transaction inserted successfully")
                return True

        except Exception as e:
            # EN: Surface error to UI and logs.
            # CN: 在 UI 与日志中提示错误。
            logger.error(f"Failed to insert transaction: {str(e)}")
            st.error("❌ Failed to insert transaction. Check terminal for details.")

        return False

    def _prepare_interactions_for_insertion(self, df: pd.DataFrame) -> pd.DataFrame:
        """Prepare interactions dataframe for insertion"""
        """
        EN: Prepare an interactions DataFrame for insertion into the 'interactions' feature group.
            Expected columns typically include:
              - t_dat
              - customer_id
              - article_id
              - interaction_score
              - prev_article_id

            Also normalizes:
              - t_dat to Unix seconds (int64)

        CN: 将交互数据 DataFrame 准备为可写入 'interactions' 特征组的格式。
            典型需要的列包括：
              - t_dat
              - customer_id
              - article_id
              - interaction_score
              - prev_article_id

            同时标准化：
              - t_dat 统一为 Unix 秒（int64）
        """
        # EN: Guard clause for empty input.
        # CN: 空数据直接返回，避免下游异常。
        if df is None or df.empty:
            return None

        try:
            # Convert timestamp to Unix timestamp if needed
            # EN: If t_dat isn't integer-like, parse as datetime then convert to Unix seconds.
            #     Note: astype("int64") on datetime64 yields ns; divide by 1e9 -> seconds.
            #
            # CN: 如果 t_dat 不是整数类型，则按时间解析后转为 Unix 秒。
            #     注意：datetime64 转 int64 得到的是纳秒，需要 // 1e9 转为秒。
            if not pd.api.types.is_integer_dtype(df["t_dat"]):
                df["t_dat"] = pd.to_datetime(df["t_dat"]).astype("int64") // 10**9


            # EN: Build a new DataFrame with explicit casting (schema enforcement).
            # CN: 构造一个新 DataFrame 并显式转换类型（schema 强约束）。
            prepared_df = pd.DataFrame(
                {
                    "t_dat": df["t_dat"].astype("int64"),
                    "customer_id": df["customer_id"].astype(str),
                    "article_id": df["article_id"].astype(str),
                    "interaction_score": df["interaction_score"].astype("int64"),
                    "prev_article_id": df["prev_article_id"].astype(str),
                }
            )

            logger.info("Prepared interaction for insertion")
            # EN: Preparation failures return None; caller decides whether to proceed.
            # CN: 准备失败返回 None；由调用方决定是否继续。
            return prepared_df

        except Exception as e:
            logger.error(f"Error preparing interaction data: {str(e)}")
            return None

    def process_interactions(self, tracker, force: bool = False) -> bool:
        """Process and insert interactions immediately"""
        """
        EN: Fetch interactions from a tracker object and insert into the 'interactions' feature group.
            - tracker is expected to implement: get_interactions_data() -> pd.DataFrame
            - force is currently unused (kept for future extension, e.g. forcing flush)

        CN: 从 tracker 获取交互数据并立即写入 'interactions' 特征组。
            - tracker 需要实现：get_interactions_data() -> pd.DataFrame
            - force 当前未使用（可用于未来扩展，例如强制刷新/写入）
        """
        try:
            # EN: Pull interactions accumulated in the tracker (e.g., in-memory events).
            # CN: 获取 tracker 中累计的交互事件（例如内存中缓存的行为日志）。
            interactions_df = tracker.get_interactions_data()

            # EN: No data -> nothing to insert.
            # CN: 没有数据就不写入。
            if interactions_df.empty:
                return False


            # EN: Normalize schema/dtypes before insertion.
            # CN: 写入前做 schema/类型标准化。
            prepared_df = self._prepare_interactions_for_insertion(interactions_df)
            if prepared_df is not None:
                logger.info("Inserting interactions...")
                # EN: Insert into interactions feature group.
                # CN: 写入 interactions 特征组。
                st.session_state.feature_group.multi_part_insert(prepared_df)
                logger.info("✅ Interactions inserted successfully")
                return True

        except Exception as e:
            # EN: Keep failure silent in UI (optional), but log for debugging.
            # CN: UI 是否提示可按需调整；这里优先记录日志便于排查。
            logger.error(f"Error processing interactions: {str(e)}")
            return False

        return False


def get_fg_updater():
    """Get or create FeatureGroupUpdater instance"""
    """
    EN: Streamlit-friendly factory:
        - Creates the FeatureGroupUpdater once per session and reuses it on reruns.

    CN: 适配 Streamlit 的工厂函数：
        - 每个 session 只创建一次 FeatureGroupUpdater，并在 rerun 时复用。
    """
    if "fg_updater" not in st.session_state:
        st.session_state.fg_updater = FeatureGroupUpdater()
    return st.session_state.fg_updater
