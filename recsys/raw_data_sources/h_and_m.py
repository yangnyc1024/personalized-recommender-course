import polars as pl
# Polars 是单机高性能计算引擎
# Spark 是分布式大数据计算框架
def extract_articles_df() -> pl.DataFrame:
    return pl.read_csv("https://repo.hops.works/dev/jdowling/h-and-m/articles.csv", try_parse_dates=True)


def extract_customers_df() -> pl.DataFrame:
    return pl.read_csv("https://repo.hops.works/dev/jdowling/h-and-m/customers.csv", try_parse_dates=True)


def extract_transactions_df() -> pl.DataFrame:
    return pl.read_csv(
        "https://repo.hops.works/dev/jdowling/h-and-m/transactions_train.csv", try_parse_dates=True
    )
