import numpy as np
import polars as pl
from tqdm import tqdm


def generate_interaction_data(trans_df):
    """
    Generate synthetic implicit-feedback interaction logs (ignore/click/purchase)
    from a transactional purchase table.

    从交易（购买）数据中，生成更贴近真实行为的“隐式反馈”交互日志（忽略/点击/购买）。

    Expected input schema / 输入数据要求:
      - customer_id: string-like (用户/客户 ID)
      - article_id:  string-like (商品/内容 ID)
      - t_dat:       integer timestamp in milliseconds (毫秒时间戳，越大代表越新)

    Output schema / 输出:
      - t_dat:              int64, event timestamp (事件时间戳)
      - customer_id:        utf8, customer id
      - article_id:         utf8, item/article id
      - interaction_score:  int64, 0=ignore, 1=click, 2=purchase (交互强度)
      - prev_article_id:    utf8, previous article for that customer (同一用户上一个交互的商品，用于序列建模)
    """

    # -----------------------------
    # 1) Pre-compute global sets once for performance
    # 1) 预先计算全局唯一集合，避免在循环中重复计算（性能关键）
    # -----------------------------
    unique_customers = trans_df["customer_id"].unique()
    all_articles = trans_df["article_id"].unique()
    all_articles_set = set(all_articles) # Used for fast set difference operations / 用于高效集合差集运算


    # We accumulate event dicts here then build a single Polars DataFrame at the end.
    # 先用 Python list 收集事件字典，最后一次性转成 Polars DataFrame（减少频繁拼表开销）
    interactions = []

    # -----------------------------
    # Helper: generate timestamps before a given base time
    # 辅助函数：基于基准时间，往前随机生成若干时间戳（“发生在之前”）
    # -----------------------------
    def generate_timestamps(base_timestamp, count, min_hours, max_hours):
        """
        Create `count` timestamps earlier than `base_timestamp`.

        生成 `count` 个早于 `base_timestamp` 的时间戳：
        - 从[min_hours, max_hours)中随机采样小时数
        - 然后用 base_timestamp - hours * 3600000 得到毫秒时间戳
        """
        hours = np.random.randint(min_hours, max_hours, size=count)
        return base_timestamp - (hours * 3600000)

    # -----------------------------
    # 2) Behavior knobs (probabilities & ranges)
    # 2) 行为模拟的“旋钮”（概率与范围）——用来控制生成数据的逼真度
    CLICK_BEFORE_PURCHASE_PROB = 0.9
    MIN_IGNORES = 40
    MAX_IGNORES = 60
    MIN_EXTRA_CLICKS = 5
    MAX_EXTRA_CLICKS = 8
    EXTRA_CLICKS_PROB = 0.95


    # -----------------------------
    # 3) Chunking customers to reduce repeated filtering overhead
    # 3) 分块处理客户：降低一次性 filter 巨大 is_in 的压力，减少内存峰值
    # -----------------------------
    chunk_size = 1000
    for chunk_start in tqdm(
        range(0, len(unique_customers), chunk_size), desc="Processing customer chunks"
    ):
        chunk_end = min(chunk_start + chunk_size, len(unique_customers))
        chunk_customers = unique_customers[chunk_start:chunk_end]
        # Filter only transactions for the customers in the current chunk.
        # 先把当前块的交易记录筛出来：后续每个用户再在块内过滤（比全表过滤更省）
        chunk_transactions = trans_df.filter(
            pl.col("customer_id").is_in(chunk_customers)
        )

        # Iterate customers within the chunk
        # 遍历当前块的每个用户
        for customer_id in chunk_customers:
            # Extract this customer's purchases
            # 取出该用户的购买记录
            customer_purchases = chunk_transactions.filter(
                pl.col("customer_id") == customer_id
            )


            # No purchase => we skip (this generator is purchase-anchored)
            # 没有购买记录则跳过：本生成器以“购买”为锚点去补齐点击/忽略
            if len(customer_purchases) == 0:
                continue
            # Track which articles the customer has interacted with to avoid duplicates
            # 记录该用户已购买/点击/忽略过的商品，用于后续做差集采样
            customer_articles = {"purchased": set(), "clicked": set(), "ignored": set()}

            # Use the latest purchase timestamp as a reference anchor
            # 用最后一次购买时间作为“近期行为”参考锚点
            last_purchase_timestamp = customer_purchases["t_dat"].max()

            # =========================================================
            # A) Generate ignores (score=0) first
            # A) 先生成“忽略”事件（interaction_score=0）
            #    逻辑：用户在购买前的某个时间窗口内“刷到但没点”的若干商品
            # =========================================================
            num_ignores = np.random.randint(MIN_IGNORES, MAX_IGNORES)
            available_articles = list(all_articles_set)

            if available_articles and num_ignores > 0:
                # Timestamps are before last purchase: 1~96 hours earlier
                # 忽略事件发生在最后购买之前：向前 1~96 小时
                ignore_timestamps = generate_timestamps(
                    last_purchase_timestamp, num_ignores, 1, 96
                )
                # Sample unique articles to ignore (no replacement)
                # 采样不重复的“被忽略商品”（无放回）
                selected_ignores = np.random.choice(
                    available_articles,
                    size=min(num_ignores, len(available_articles)),
                    replace=False,
                )

                # For each selected ignore article, create 1-2 ignore events
                # 对每个被选中的忽略商品，再制造 1-2 次忽略事件（模拟重复曝光）
                for ts, art_id in zip(ignore_timestamps, selected_ignores):
                    # Add 1-2 ignore events for the same article
                    num_ignore_events = np.random.randint(1, 3)
                    for _ in range(num_ignore_events):
                        # Stagger the ignore timestamp a bit more backward (1~11 hours)
                        # 再额外往前错开 1~11 小时，让时间分布更自然
                        ignore_ts = (
                            ts - np.random.randint(1, 12) * 3600000
                        )  # Add some random hours difference
                        interactions.append(
                            {
                                "t_dat": ignore_ts,
                                "customer_id": customer_id,
                                "article_id": art_id,
                                "interaction_score": 0,
                                "prev_article_id": None,
                            }
                        )
                    customer_articles["ignored"].add(art_id)

            # =========================================================
            # B) Process actual purchases; optionally add pre-purchase clicks
            # B) 处理真实购买记录，并按概率补“购买前点击”（interaction_score=1）
            # =========================================================
            # iter_rows(named=True) yields Python dict-like rows
            # iter_rows(named=True) 会产生 Python dict 行，便于取字段
            purchase_rows = customer_purchases.iter_rows(named=True)
            for row in purchase_rows:
                purchase_timestamp = row["t_dat"]
                article_id = row["article_id"]

                # --- B1) Add 1-2 clicks before this purchase with high probability
                # --- B1) 以较高概率在购买前补 1-2 次点击（模拟“先看/再买”）
                if np.random.random() < CLICK_BEFORE_PURCHASE_PROB:
                    num_pre_clicks = np.random.randint(1, 3)
                    for _ in range(num_pre_clicks):
                        # Click occurs 1~48 hours before purchase
                        # 点击发生在购买前 1~48 小时
                        click_timestamp = generate_timestamps(
                            purchase_timestamp, 1, 1, 48
                        )[0]
                        interactions.append(
                            {
                                "t_dat": click_timestamp,
                                "customer_id": customer_id,
                                "article_id": article_id,
                                "interaction_score": 1,
                                "prev_article_id": None,
                            }
                        )
                        customer_articles["clicked"].add(article_id)

                # --- B2) Add the purchase itself (score=2)
                # --- B2) 添加购买事件本身（interaction_score=2）
                # Add purchase
                interactions.append(
                    {
                        "t_dat": purchase_timestamp,
                        "customer_id": customer_id,
                        "article_id": article_id,
                        "interaction_score": 2,
                        "prev_article_id": None,
                    }
                )
                customer_articles["purchased"].add(article_id)

            # Generate extra clicks
            # =========================================================
            # C) Generate extra clicks on other items (not purchased/clicked/ignored)
            # C) 额外点击：挑一些用户没买/没点/没忽略过的商品点几下（增加负样本多样性）
            # =========================================================
            if np.random.random() < EXTRA_CLICKS_PROB:
                num_extra_clicks = np.random.randint(
                    MIN_EXTRA_CLICKS, MAX_EXTRA_CLICKS + 1
                )
                # Candidate pool excludes anything already interacted with
                # 候选池：排除已购买/已点击/已忽略的商品
                available_for_clicks = list(
                    all_articles_set
                    - customer_articles["purchased"]
                    - customer_articles["clicked"]
                    - customer_articles["ignored"]
                )

                if available_for_clicks and num_extra_clicks > 0:
                    # Extra clicks happen 1~72 hours before last purchase (roughly recent session)
                    # 额外点击发生在最后购买前 1~72 小时内（近似模拟近期 session）
                    click_timestamps = generate_timestamps(
                        last_purchase_timestamp, num_extra_clicks, 1, 72
                    )
                    selected_clicks = np.random.choice(
                        available_for_clicks,
                        size=min(num_extra_clicks, len(available_for_clicks)),
                        replace=False,
                    )

                    for ts, art_id in zip(click_timestamps, selected_clicks):
                        interactions.append(
                            {
                                "t_dat": ts,
                                "customer_id": customer_id,
                                "article_id": art_id,
                                "interaction_score": 1,
                                "prev_article_id": None,
                            }
                        )
                        # Note: We don't add these to clicked set, since we don't sample again anyway.
                        # 备注：这里不更新 clicked 集合也行，因为当前用户后续不再采样点击池；
                        #       但为了严谨也可以加上：customer_articles["clicked"].add(art_id)

    # -----------------------------
    # 4) Edge case: no interactions generated
    # 4) 边界情况：如果没生成任何事件，返回空表但带 schema（方便下游稳定）
    # -----------------------------
    if not interactions:
        return pl.DataFrame(
            schema={
                "t_dat": pl.Int64,
                "customer_id": pl.Utf8,
                "article_id": pl.Utf8,
                "interaction_score": pl.Int64,
                "prev_article_id": pl.Utf8,
            }
        )

    # -----------------------------
    # 5) Build DataFrame, sort, then compute prev_article_id per customer
    # 5) 构建 DataFrame -> 排序 -> 按用户生成 prev_article_id（序列特征）
    # -----------------------------
    interaction_df = pl.DataFrame(interactions)

    # Sort by customer then time to ensure "previous" is well-defined
    # 按 customer_id、t_dat 排序，保证“上一个交互”定义正确
    sorted_df = interaction_df.sort(["customer_id", "t_dat"])


    # prev_article_id = previous row's article_id within each customer
    # prev_article_id = 同一用户上一条记录的 article_id（用于 Markov/序列推荐等）
    final_df = sorted_df.with_columns(
        [
            pl.col("article_id")
            .alias("prev_article_id")
            .shift(1)
            .over("customer_id")
            .fill_null("START")  # First event gets START token / 每个用户第一条用 START 占位
        ]
    )
    
    return final_df
