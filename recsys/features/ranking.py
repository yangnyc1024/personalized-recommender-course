import polars as pl

def compute_ranking_dataset(trans_fg, articles_fg, customers_fg) -> pl.DataFrame:
    """
    Build a two-tower / ranking training dataset with (query features + item features + label).

    EN:
      - Positives: (customer, article) pairs observed in transactions.
      - Negatives: randomly sampled (customer, article) pairs as implicit negatives.
      - Output: a single Polars DataFrame with:
          * query-side columns: customer_id, age, article_id
          * item-side columns: various product attributes
          * label: 1 for positive, 0 for negative

    中文：
      - 正样本：交易中真实发生过的 (customer, article) 组合。
      - 负样本：通过随机采样 (customer, article) 组合构造的“隐式负样本”（近似）。
      - 输出：一个 Polars DataFrame，包含：
          * query 侧特征：customer_id, age, article_id
          * item 侧特征：一系列商品属性
          * label：正样本=1，负样本=0
    """

    # -------------------------------------------------------------------------
    # 1) Read minimal columns from feature groups
    # -------------------------------------------------------------------------
    # EN: Read transaction pairs (article_id, customer_id).
    #     Keep only the columns needed for pairing to reduce IO/memory.
    # 中文：从交易特征组中读取 (article_id, customer_id) 配对；
    #      仅保留必要字段，降低 IO 和内存消耗。
    trans_df = trans_fg.select(
        ["article_id", "customer_id"]
    ).read(dataframe_type="polars")

    # EN: Read article metadata, but exclude heavy/unneeded fields (text, embeddings, image).
    #     This keeps the join light and avoids moving large blobs around.
    # 中文：读取商品元数据，但排除体积大/训练不需要的字段（描述文本、向量 embedding、图片 URL），
    #      避免 join 时搬运大字段。
    articles_df = articles_fg.select_except(
        ["article_description", "embeddings", "image_url"]
    ).read(dataframe_type="polars")

    # EN: Read customer features used on the query side (here: age).
    # 中文：读取用户侧特征（这里仅用 age）。
    customers_df = customers_fg.select(["customer_id", "age"]).read(dataframe_type="polars")

    # -------------------------------------------------------------------------
    # 2) Type normalization for join keys
    # -------------------------------------------------------------------------
    # EN: Ensure article_id has identical dtype in both dataframes before joining.
    #     Polars join requires matching dtypes; casting avoids silent mismatch / join failure.
    # 中文：join key 的类型必须一致；这里统一将 article_id 转为字符串，
    #      防止因 dtype 不一致导致 join 失败或结果为空。
    trans_df = trans_df.with_columns(pl.col("article_id").cast(pl.Utf8))
    articles_df = articles_df.with_columns(pl.col("article_id").cast(pl.Utf8))

    # -------------------------------------------------------------------------
    # 3) Merge: transaction pairs + article meta + customer features
    # -------------------------------------------------------------------------
    # EN: Left join keeps all transaction records, attaches article fields when available.
    #     If an article_id is missing in articles_df, its fields become null.
    # 中文：左连接保证所有交易记录保留；如果某 article 在 articles_df 缺失，则对应字段为 null。    
    df = trans_df.join(articles_df, on="article_id", how="left")

    # EN: Attach customer age. Missing customers will yield null age.
    # 中文：再拼接用户 age；若 customers_df 中缺失对应 customer，则 age 为 null。
    df = df.join(customers_df, on="customer_id", how="left")

    # -------------------------------------------------------------------------
    # 4) Select query-side features
    # -------------------------------------------------------------------------
    # EN: Query features are what the "user/query tower" sees.
    #     Keep only the fields needed for query representation.
    # 中文：query 特征是“用户塔/查询塔”看到的字段；这里只保留建模所需字段。
    query_features = ["customer_id", "age", "article_id"]
    df = df.select(query_features)

    # -------------------------------------------------------------------------
    # 5) Positive pairs (label=1)
    # -------------------------------------------------------------------------
    # EN: Positives are just the observed interactions. We clone to keep immutability semantics clear.
    # 中文：正样本就是观测到的交互；clone 一份便于后面分别加 label、拼接。
    positive_pairs = df.clone()

    # -------------------------------------------------------------------------
    # 6) Negative sampling (implicit negatives)
    # -------------------------------------------------------------------------
    # EN: Choose a negative ratio (here: 10 negatives per positive).
    #     This is a common heuristic for implicit feedback learning.
    # 中文：负采样比例（这里 10:1）是隐式反馈学习常用经验值；
    #      实际可根据数据规模/训练稳定性/线上指标调参。    
    n_neg = len(positive_pairs) * 10

    # EN: Sample article_ids from the unique set to prevent over-sampling the same few ids too much.
    #     with_replacement=True allows n_neg > unique count.
    #     seed ensures reproducibility.
    # 中文：从去重后的 article_id 集合中采样，避免极端偏向少数商品；
    #      with_replacement=True 允许采样数超过唯一值数量；seed 保证可复现。
    article_ids = (df.select("article_id")
                    .unique()
                    .sample(n=n_neg, with_replacement=True, seed=2)
                    .get_column("article_id"))
    

    # EN: Sample customer_ids independently (uniformly from observed customers in df).
    #     This creates random (customer, article) pairs as negatives.
    # 中文：customer_id 独立采样（从 df 中出现过的 customer 均匀抽取），
    #      与 article_ids 组合形成随机负样本。
    customer_ids = (df.select("customer_id")
                     .sample(n=n_neg, with_replacement=True, seed=3)
                     .get_column("customer_id"))

    # EN: Sample other query features aligned with customer sampling.
    #     Here we only have age; in general, you should sample/join customer features consistently.
    # 中文：对其它 query 特征也进行对齐采样；这里仅 age。
    #      更“严格”的做法通常是对 customer_id 再回表/join 客户特征，确保一致性。
    other_features = (df.select(["age"])
                       .sample(n=n_neg, with_replacement=True, seed=4))

    # EN: Construct negative pairs DataFrame.
    #     NOTE: This is a simplistic negative sampler: it may generate accidental positives
    #     (i.e., pairs that actually occurred). If you need strict negatives, you should filter them out.
    # 中文：构造负样本 DataFrame。
    #      注意：这种简单采样可能产生“假负样本”（随机到真实发生过的 pair）。
    #      若需要严格负样本，应在这里做 anti-join / 去重过滤。
    negative_pairs = pl.DataFrame({
        "article_id": article_ids,
        "customer_id": customer_ids,
        "age": other_features.get_column("age"),
    })

    # -------------------------------------------------------------------------
    # 7) Add labels and combine
    # -------------------------------------------------------------------------
    # EN: Label positives as 1, negatives as 0.
    # 中文：为正负样本添加标签。
    positive_pairs = positive_pairs.with_columns(pl.lit(1).alias("label"))
    negative_pairs = negative_pairs.with_columns(pl.lit(0).alias("label"))

    # EN: Concat into one ranking dataset.
    #     Ensure both sides have identical columns (same order) before concat.
    # 中文：拼接为一个训练集；concat 前确保列集合/顺序一致。
    ranking_df = pl.concat([
        positive_pairs,
        negative_pairs.select(positive_pairs.columns)
    ])

    # -------------------------------------------------------------------------
    # 8) Prepare item-side features and join to ranking_df
    # -------------------------------------------------------------------------
    # EN: Read full articles feature group for item attributes.
    #     (If this table is large, you can select only needed columns here too.)
    # 中文：读取商品特征表用于 item 侧属性；
    #      若表很大，建议这里也只 select 必要列以降低 IO。
    item_df = articles_fg.read(dataframe_type="polars")
    
    # EN: Align dtype for article_id again (safety), then deduplicate.
    # 中文：再次统一 article_id 类型（防御性处理），再按 article_id 去重。
    item_df = item_df.with_columns(pl.col("article_id").cast(pl.Utf8))
    
    # EN: Keep 1 row per article_id and select production-friendly categorical attributes.
    #     These are typical “item tower” side features.
    # 中文：每个 article_id 保留唯一一行，并选取常见的商品侧类别属性（适合 item tower）。
    item_df = (
        item_df.unique(subset=["article_id"])
        .select([
            "article_id",
            "product_type_name",
            "product_group_name",
            "graphical_appearance_name",
            "colour_group_name",
            "perceived_colour_value_name",
            "perceived_colour_master_name",
            "department_name",
            "index_name",
            "index_group_name",
            "section_name",
            "garment_group_name",
        ])
    )

        # EN: Final join to attach item features to each (customer, article) pair.
    #     Left join keeps all pairs even if some item metadata is missing.
    # 中文：最终 join，把 item 特征挂到每条 (customer, article) pair 上；
    #      左连接保证 pair 不丢失，缺失元数据则为 null。
    ranking_df = ranking_df.join(item_df, on="article_id", how="left")

    # EN: Return the final ranking dataset.
    # 中文：返回最终 ranking 训练数据集。
    return ranking_df