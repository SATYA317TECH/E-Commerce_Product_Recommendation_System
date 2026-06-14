/*
================================================================================
  HybridRecSys — vw_user_interactions
  Project : Hybrid E-Commerce Product Recommendation System
  Run in  : SQL Server Management Studio (SSMS) — after schema + ingest
================================================================================
  Purpose :
    Per-user behavioural summary (RFM-style) for feature engineering and EDA.

  Metrics :
    recency_days    — days since last interaction (unix event_timestamp → UTC)
    frequency       — total interaction count
    monetary_ratio  — verified_purchase interactions / total interactions
    favourite_category — top main_category by interaction count (ROW_NUMBER)
================================================================================
*/

USE HybridRecSys;
GO

SET ANSI_NULLS ON;
GO
SET QUOTED_IDENTIFIER ON;
GO

CREATE OR ALTER VIEW dbo.vw_user_interactions
AS
WITH user_base AS
(
    SELECT
        i.user_id,
        MAX(i.event_timestamp)                              AS last_event_timestamp,
        MIN(i.event_timestamp)                              AS first_event_timestamp,
        COUNT(*)                                            AS frequency,
        SUM(CASE WHEN i.verified_purchase = 1 THEN 1 ELSE 0 END) AS verified_count,
        AVG(CAST(i.rating AS FLOAT))                        AS avg_rating,
        COUNT(DISTINCT i.item_id)                           AS distinct_items
    FROM dbo.Interactions AS i
    INNER JOIN dbo.Items AS it
        ON it.item_id = i.item_id
    WHERE it.image_url IS NOT NULL
      AND LTRIM(RTRIM(it.image_url)) <> N''
    GROUP BY i.user_id
),
user_category_counts AS
(
    SELECT
        i.user_id,
        it.main_category,
        COUNT(*)                                            AS category_interactions,
        ROW_NUMBER() OVER (
            PARTITION BY i.user_id
            ORDER BY COUNT(*) DESC, it.main_category ASC
        )                                                   AS category_rank
    FROM dbo.Interactions AS i
    INNER JOIN dbo.Items AS it
        ON it.item_id = i.item_id
    WHERE it.image_url IS NOT NULL
      AND LTRIM(RTRIM(it.image_url)) <> N''
    GROUP BY i.user_id, it.main_category
),
favourite_categories AS
(
    SELECT
        ucc.user_id,
        ucc.main_category                                   AS favourite_category,
        ucc.category_interactions
    FROM user_category_counts AS ucc
    WHERE ucc.category_rank = 1
)
SELECT
    ub.user_id,
    DATEDIFF(
        DAY,
        DATEADD(SECOND, ub.last_event_timestamp, CAST(N'1970-01-01' AS DATETIME2)),
        SYSUTCDATETIME()
    )                                                       AS recency_days,
    ub.frequency,
    CAST(ub.verified_count AS FLOAT)
        / NULLIF(CAST(ub.frequency AS FLOAT), 0.0)          AS monetary_ratio,
    fc.favourite_category,
    fc.category_interactions                                AS favourite_category_count,
    ub.avg_rating,
    ub.distinct_items,
    ub.verified_count,
    ub.last_event_timestamp,
    ub.first_event_timestamp
FROM user_base AS ub
LEFT JOIN favourite_categories AS fc
    ON fc.user_id = ub.user_id;
GO

PRINT N'View dbo.vw_user_interactions created or altered successfully.';
GO

-- QUERY: SELECT * FROM dbo.vw_user_interactions
