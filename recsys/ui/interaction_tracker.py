"""
================================================================================
Interaction Tracking Module (Product-Level)
交互行为追踪模块（产品级）

EN:
This module provides an in-app (Streamlit) interaction tracking layer for a
recommendation system demo / prototype. It records user-item events such as:
- purchase
- click
- ignore (implicit negative / non-engagement signal)

The collected interactions can be exported to a pandas DataFrame and used for:
- Two-Tower training (positive/negative labels, implicit feedback)
- Learning-to-Rank training (graded relevance: purchase > click > ignore)
- Offline evaluation (CTR proxy, conversion proxy)
- Session / sequential modeling (prev_article_id)

Design notes:
1) "Shown items" are recorded as IGNORE by default, then overwritten if user
   clicks or purchases the same item later (dedup key ensures last write wins).
2) Per-user state is stored to support UI behavior and business rules:
   - purchased_items: avoid re-showing purchased items
   - current_items: what is currently displayed (for UI / debugging)
   - last_interaction: supports sequential features (prev_article_id)

CN:
本模块为推荐系统 Demo/原型（Streamlit 应用）提供交互行为追踪能力。
它会记录用户对商品的行为事件：
- 购买（purchase）
- 点击（click）
- 忽略（ignore，代表曝光但未产生交互的隐式负反馈/未参与信号）

交互数据可导出为 pandas DataFrame，用于：
- Two-Tower 训练（正负样本、隐式反馈）
- Learning-to-Rank 训练（分级相关性：购买 > 点击 > 忽略）
- 离线评估（CTR/转化的代理指标）
- 会话/序列建模（prev_article_id 特征）

设计要点：
1）对“曝光/展示”的商品默认记为 IGNORE，若后续发生点击/购买，
   会覆盖同一 (user,item,type) 记录（字典去重，last write wins）。
2）维护用户级状态，用于 UI 与业务规则：
   - purchased_items：避免重复推荐已购商品
   - current_items：当前展示列表（便于 UI/调试）
   - last_interaction：用于序列特征（prev_article_id）
================================================================================
"""


import logging
from dataclasses import dataclass
from datetime import datetime
from enum import Enum, auto
from typing import Dict, List, Optional, Set, Tuple

import pandas as pd
import streamlit as st

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class InteractionType(Enum):
    """
    EN:
    Interaction type enum (standardized internal representation).

    Why Enum:
    - prevents typos in interaction types
    - centralizes mapping from type -> score
    - makes training signal definition explicit and consistent

    Score semantics (typical for implicit feedback):
    - PURCHASE: strongest positive signal (conversion)
    - CLICK: weak/medium positive signal (engagement)
    - IGNORE: negative / non-engagement (exposure without action)

    CN:
    交互类型枚举（统一内部表达）。

    为什么用 Enum：
    - 防止 interaction_type 拼写错误
    - 统一维护 type -> score 的映射
    - 明确并一致地定义训练信号强度

    分值语义（推荐系统隐式反馈常见设定）：
    - PURCHASE：最强正信号（转化）
    - CLICK：较弱正信号（浏览/兴趣）
    - IGNORE：负信号/无交互（曝光但未点击）
    """
    PURCHASE = auto()
    CLICK = auto()
    IGNORE = auto()

    @property
    def score(self) -> int:
        """
        EN:
        Numeric relevance score used as training label or sample weight.
        You can adapt this mapping based on business goals (e.g., purchase=5).

        CN:
        数值相关性分数，可作为训练 label 或样本权重。
        可按业务目标调整（例如 purchase=5）。
        """
        return {
            InteractionType.PURCHASE: 2,
            InteractionType.CLICK: 1,
            InteractionType.IGNORE: 0,
        }[self]

    @classmethod
    def from_str(cls, value: str) -> "InteractionType":
        """
        EN:
        Parse user input / UI string to enum.
        This ensures downstream logic always uses canonical types.

        CN:
        将 UI/外部输入的字符串解析为枚举，
        保证后续逻辑使用统一标准类型。
        """
        return {"purchase": cls.PURCHASE, "click": cls.CLICK, "ignore": cls.IGNORE}[
            value.lower()
        ]


@dataclass
class Interaction:
    """
    EN:
    A single interaction event record.

    Fields:
    - t_dat: Unix timestamp (seconds). Suitable for ordering and time-based features.
    - customer_id: user identifier
    - article_id: item identifier
    - interaction_type: raw type string ("click"/"purchase"/"ignore")
    - interaction_score: numeric score derived from InteractionType.score
    - prev_article_id: previous interacted item (sequence context)

    Typical uses:
    - Ranking datasets: (user, item, score/label)
    - Session models: (prev_item -> next_item)
    - Attribution: exposure -> click -> purchase funnel analysis (in simple form)

    CN:
    单条交互事件记录。

    字段：
    - t_dat：Unix 时间戳（秒），用于排序与时间特征
    - customer_id：用户ID
    - article_id：商品ID
    - interaction_type：交互类型字符串
    - interaction_score：由 InteractionType 映射得到的数值分数
    - prev_article_id：上一次交互商品（序列上下文）

    常见用途：
    - 排序训练数据：(user, item, label/score)
    - 会话/序列模型：(prev_item -> next_item)
    - 简易漏斗分析：曝光->点击->购买
    """
    t_dat: int  # Unix timestamp
    customer_id: str
    article_id: str
    interaction_type: str
    interaction_score: int
    prev_article_id: Optional[str]


class InteractionTracker:
    """
    EN:
    Stateful interaction tracking engine for an interactive recommender UI.

    Core design:
    - interactions: stores "events" in a dict with a composite key to handle duplicates.
      Key = (customer_id, article_id, interaction_type)
      This makes the tracker idempotent for repeated writes and enables "overwrite"
      behaviors (e.g., ignore overwritten by click/purchase).

    - current_items: tracks the currently shown items per customer.
      Useful for UI rendering, debugging, and "shown => ignore" generation.

    - purchased_items: tracks purchased items per customer.
      Used for business rule: don't show already purchased items again.

    - last_interaction: tracks the last clicked/purchased item per customer.
      Used for sequential features: prev_article_id.

    CN:
    交互追踪引擎（有状态），用于交互式推荐 UI。

    核心设计：
    - interactions：用字典存“事件”，通过复合 key 去重
      key = (customer_id, article_id, interaction_type)
      这样重复写入是幂等的，并支持覆盖行为（例如同一商品的 ignore 记录在
      click/purchase 发生后仍保留，但 click/purchase 有各自 key；同一类型会覆盖旧值）。

    - current_items：记录每个用户当前展示的推荐列表
      用于 UI 渲染、调试，以及“曝光 => ignore”的数据生成。

    - purchased_items：记录已购商品集合
      业务规则：避免重复展示已购商品。

    - last_interaction：记录用户最近一次 click/purchase 的商品
      用于 prev_article_id 序列特征。
    """
    def __init__(self):
        """
        EN:
        Initialize in-memory containers.

        Note:
        This is an in-session tracker (demo/prototype scale).
        In production, you'd likely send events to a queue (Kafka/PubSub),
        and persist to a data lake / warehouse.

        CN:
        初始化内存容器。

        注意：
        这里是 session 内追踪（适合 demo/原型）。
        生产环境通常会把事件发送到消息队列（Kafka/PubSub），并落地到数仓/湖。
        """
        # Key: (customer_id, article_id, type) -> Interaction
        # CN: 复合 key 用于去重与覆盖，同一 key 后写覆盖先写
        self.interactions: Dict[Tuple[str, str, str], Interaction] = {}
        # Key: customer_id -> list of article_ids
        # CN: 当前展示列表，常用于“曝光=>ignore”生成
        self.current_items: Dict[str, List[str]] = {}
        # Key: customer_id -> set of article_ids
        # CN: 已购集合，用于快速判断是否应展示
        self.purchased_items: Dict[str, Set[str]] = {}
        # Key: customer_id -> last clicked/purchased article_id
        # CN: 序列特征 prev_article_id 的来源
        self.last_interaction: Dict[str, str] = {}
        logger.info("Initialized InteractionTracker")

    def track_shown_items(self, customer_id: str, items_with_scores: list):
        """
        EN:
        Record the recommendation list shown to a user.

        Behavior:
        - Ensures purchased_items[customer_id] exists
        - Stores item_ids into current_items[customer_id]
        - For each shown item that is not purchased, logs an "ignore" interaction.
          This creates implicit negative / non-engagement examples.

        Important:
        - We use a single timestamp for the entire exposure list so that the
          exposure batch is temporally consistent.
        - prev_article_id for ignore is set to the previous item in the list
          (or itself if first). This can serve as a simple positional/sequence proxy.

        CN:
        记录某用户“被展示”的推荐列表。

        行为：
        - 确保 purchased_items[customer_id] 初始化
        - 保存展示商品到 current_items
        - 对每个未购买的曝光商品，记录一次 ignore
          用于生成隐式负反馈样本

        重要说明：
        - 同一批曝光使用同一个 timestamp，保证曝光批次时间一致
        - ignore 的 prev_article_id 设置为列表中的上一个商品（首个则为自身），
          可作为简单的顺序/位置代理特征
        """
        if customer_id not in self.purchased_items:
            self.purchased_items[customer_id] = set()


        # EN: normalize item IDs to string for consistency across systems
        # CN: 统一转为字符串，避免 int/str 混用导致 join/lookup 异常
        item_ids = [str(item_id) for item_id, _ in items_with_scores]
        self.current_items[customer_id] = item_ids

        # EN: record exposure-time once for the whole batch
        # CN: 批量曝光用同一时间戳
        timestamp = int(datetime.now().timestamp())

        for idx, item_id in enumerate(item_ids):
            # EN: Only log ignore if item is not already purchased
            # CN: 已购商品不再记录 ignore（也通常不应再展示）
            if item_id not in self.purchased_items.get(customer_id, set()):
                # EN: previous item in the displayed list (sequence/position proxy)
                # CN: 前一个曝光商品，作为 prev_article_id（序列/位置代理）
                prev_id = item_ids[idx - 1] if idx > 0 else item_id
                self._add_interaction(
                    customer_id=customer_id,
                    article_id=item_id,
                    interaction_type="ignore",
                    prev_article_id=prev_id,
                    timestamp=timestamp,
                )

        logger.info(f"Tracked {len(item_ids)} shown items for customer {customer_id}")

    def track(self, customer_id: str, article_id: str, interaction_type: str):
        """
        EN:
        Record a user interaction event (click or purchase).

        Steps:
        1) Normalize article_id to string
        2) Ensure purchased_items container exists
        3) Determine prev_article_id from last_interaction (sequence context)
        4) Add interaction event via _add_interaction
        5) Update state + provide Streamlit UI feedback:
           - PURCHASE: add to purchased_items, toast, log
           - CLICK: toast, log
        6) Update last_interaction for click/purchase

        Why update last_interaction only for click/purchase?
        - Because ignore happens frequently and would pollute sequence context.
        - click/purchase are more meaningful “anchor” events in a session.

        CN:
        记录用户交互事件（点击或购买）。

        流程：
        1）article_id 统一转字符串
        2）确保 purchased_items 初始化
        3）从 last_interaction 获取 prev_article_id（序列上下文）
        4）调用 _add_interaction 写入事件
        5）更新状态并给 Streamlit UI 反馈：
           - 购买：加入 purchased_items，toast，log
           - 点击：toast，log
        6）对 click/purchase 更新 last_interaction

        为什么 last_interaction 只对 click/purchase 更新？
        - ignore 太频繁，会污染序列上下文
        - click/purchase 更能代表有效的会话“锚点”行为
        """
        article_id = str(article_id)

        if customer_id not in self.purchased_items:
            self.purchased_items[customer_id] = set()

        # EN: sequence context: last meaningful interaction (click/purchase)
        # CN: 序列上下文：最近一次有效交互（click/purchase）
        prev_article_id = self.last_interaction.get(customer_id, article_id)

        self._add_interaction(
            customer_id=customer_id,
            article_id=article_id,
            interaction_type=interaction_type,
            prev_article_id=prev_article_id,
        )

        # EN: Update tracking state and UI feedback
        # CN: 更新状态并提供 UI 提示
        int_type = InteractionType.from_str(interaction_type)
        if int_type == InteractionType.PURCHASE:
            self.purchased_items[customer_id].add(article_id)
            # EN: purchased state affects should_show_item business rule
            # CN: 购买状态会影响 should_show_item 的展示规则
            st.toast(f"🛍️ Purchased item {article_id}", icon="🛍️")
            logger.info(
                f"Tracked purchase of item {article_id} by customer {customer_id}"
            )
        elif int_type == InteractionType.CLICK:
            st.toast(f"Viewed details of item {article_id}", icon="👁️")
            logger.info(f"Tracked click on item {article_id} by customer {customer_id}")

        # EN: Only click/purchase count as "last interaction" for sequential context
        # CN: 只有 click/purchase 更新 last_interaction，用于 prev_article_id
        if int_type in (InteractionType.CLICK, InteractionType.PURCHASE):
            self.last_interaction[customer_id] = article_id

    def _add_interaction(
        self, customer_id, article_id, interaction_type, prev_article_id, timestamp=None
    ):
        """
        EN:
        Low-level write method for interactions with duplicate handling.

        Duplicate policy:
        - Uses dictionary with key=(customer_id, article_id, interaction_type)
        - Repeated writes overwrite previous record (last write wins)

        Why this is useful:
        - Idempotency in UI events (double clicks, repeated renders)
        - Simple "update" behavior without needing a database

        Timestamp:
        - If not passed, uses current time.
        - track_shown_items passes a batch timestamp for consistent exposures.

        CN:
        交互写入底层方法，包含去重/覆盖逻辑。

        去重策略：
        - 字典 key=(customer_id, article_id, interaction_type)
        - 重复写入会覆盖之前记录（后写覆盖先写）

        价值：
        - UI 事件可能重复触发（双击、重复渲染），该策略保证幂等
        - 无需数据库也能实现简单更新行为

        时间戳：
        - 若未传入，使用当前时间
        - track_shown_items 会传入批次时间戳以保证曝光一致性
        """
        if timestamp is None:
            timestamp = int(datetime.now().timestamp())


        # EN: composite key to deduplicate per user-item-interaction_type
        # CN: 复合 key 去重：同一用户-商品-交互类型只保留最新一次
        key = (customer_id, article_id, interaction_type)

        # EN: validate interaction type and get score
        # CN: 校验交互类型并得到分数
        int_type = InteractionType.from_str(interaction_type)


        # EN: create/update interaction record
        # CN: 创建/更新交互记录
        self.interactions[key] = Interaction(
            t_dat=timestamp,
            customer_id=str(customer_id),
            article_id=str(article_id),
            interaction_type=interaction_type,
            interaction_score=int_type.score,
            # EN: store prev_article_id as string for consistency
            # CN: prev_article_id 也统一为字符串，避免后续 join/lookup 类型不一致
            prev_article_id=str(prev_article_id),
        )

        logger.debug(
            f"Added {interaction_type} interaction: "
            f"customer={customer_id}, article={article_id}, score={int_type.score}"
        )

    def get_interactions_data(self) -> pd.DataFrame:
        """
        EN:
        Export all recorded interactions to a pandas DataFrame.

        Output columns:
        - t_dat
        - customer_id
        - article_id
        - interaction_type
        - interaction_score
        - prev_article_id

        Typical downstream usage:
        - Two-Tower: build (user_features, item_features, label)
          label could be:
            - binary: click/purchase=1, ignore=0
            - graded: interaction_score
        - Ranking: use interaction_score as relevance or training weight

        CN:
        将所有交互导出为 pandas DataFrame。

        输出列：
        - t_dat
        - customer_id
        - article_id
        - interaction_type
        - interaction_score
        - prev_article_id

        下游常见用法：
        - Two-Tower：构造 (用户特征, 商品特征, label)
          label 可选：
            - 二分类：click/purchase=1, ignore=0
            - 多级：interaction_score
        - 排序模型：interaction_score 作为相关性或样本权重
        """
        if not self.interactions:
            logger.info("No interactions recorded yet")
            return pd.DataFrame(
                columns=[
                    "t_dat",
                    "customer_id",
                    "article_id",
                    "interaction_type",
                    "interaction_score",
                    "prev_article_id",
                ]
            )

        df = pd.DataFrame([vars(i) for i in self.interactions.values()])
        logger.info(f"Retrieved {len(df)} interactions")
        return df

    def should_show_item(self, customer_id: str, article_id: str) -> bool:
        """
        EN:
        Business rule helper: do not show items that the user has purchased.

        This is a minimal "post-filter" constraint often applied in recommenders.

        CN:
        业务规则：已购买商品不再展示。

        这是推荐系统常见的最小后处理约束（post-filter）。
        """
        return str(article_id) not in self.purchased_items.get(customer_id, set())

    def get_current_items(self, customer_id: str) -> List[str]:
        """
        EN:
        Return the most recently shown recommendation list for this user.
        Useful for UI rendering and debugging.

        CN:
        返回该用户最近一次展示的推荐列表，
        用于 UI 渲染与调试。
        """
        return self.current_items.get(customer_id, [])

    def clear_interactions(self):
        """
        EN:
        Clear recorded interaction events while preserving purchase history.

        Why preserve purchased_items?
        - Purchase is a durable state (business constraint)
        - You may want to reset session interactions without losing purchase filter

        CN:
        清空交互事件，但保留已购集合。

        为什么保留 purchased_items？
        - 购买是相对“持久”的状态（业务约束）
        - 你可能只想重置会话交互，不想丢失已购过滤条件
        """
        self.interactions.clear()
        logger.info("Cleared all recorded interactions")


def get_tracker():
    """
    EN:
    Get or create an InteractionTracker stored in Streamlit session_state.

    Why session_state:
    - Keeps state across Streamlit reruns
    - Ensures per-session isolation
    - Avoids global singleton issues in multi-user environments

    CN:
    从 Streamlit session_state 获取或创建 InteractionTracker。

    使用 session_state 的原因：
    - Streamlit 会频繁 rerun，session_state 可保持状态
    - 会话隔离，避免用户间数据混淆
    - 避免全局单例在多用户环境的问题
    """
    if "interaction_tracker" not in st.session_state:
        st.session_state.interaction_tracker = InteractionTracker()
        logger.info("Created new InteractionTracker instance")
    return st.session_state.interaction_tracker
