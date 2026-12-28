"""
sql_layer.py
------------
Uses DuckDB to do the customer-level aggregation from the raw daily panel
via SQL rather than pandas groupby -- this mirrors how the equivalent
aggregation would actually be written against a warehouse table in
production (e.g. dbt / Snowflake / BigQuery), and keeps the daily-grain
event table and the customer-grain analysis table clearly separated.
"""

import duckdb


def build_customer_level_table(daily_panel, customers, experiment_days=14):
    """
    Registers the daily panel and customer dimension table in DuckDB, then
    runs a SQL aggregation to produce the customer-level analysis table:
    one row per customer, final cumulative revenue at day `experiment_days`,
    joined to the pre-period covariate, segment, and treatment flag.
    """
    con = duckdb.connect(database=":memory:")
    con.register("daily_panel", daily_panel)
    con.register("customers", customers)

    query = f"""
        WITH final_day AS (
            SELECT customer_id, cum_revenue AS outcome
            FROM daily_panel
            WHERE day = {experiment_days}
        )
        SELECT
            c.customer_id,
            c.treatment,
            c.segment,
            c.pre_period_daily_avg_revenue AS pre_period_covariate,
            COALESCE(f.outcome, 0.0) AS outcome
        FROM customers c
        LEFT JOIN final_day f USING (customer_id)
    """
    result = con.execute(query).df()
    con.close()
    return result
