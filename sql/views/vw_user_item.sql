/*
================================================================================
  HybridRecSys — vw_user_item
  Project : Hybrid E-Commerce Product Recommendation System
  Run in  : SQL Server Management Studio (SSMS) — after schema + ingest
================================================================================
  Purpose :
    Per (user_id, item_id) implicit feedback with item metadata joined.
    Used by collaborative filtering, sp_get_user_history, and extraction.py.

  implicit_score (per interaction row, then aggregated):
    1 + rating + helpful_vote_bonus + verified_bonus

  Weights (match config/config.yaml features.implicit):
    rating_weight            = 1.0  → rating term
    helpful_vote_weight      = 0.1  → helpful_vote * 0.1
    verified_purchase_weight = 0.2  → +0.2 when verified_purchase = 1

  Aggregation (GROUP BY user_id, item_id):
    MAX(implicit_score), AVG(rating), COUNT(*) AS interaction_count
================================================================================
*/

USE HybridRecSys;
GO

SET ANSI_NULLS ON;
GO
SET QUOTED_IDENTIFIER ON;
GO

CREATE OR ALTER VIEW dbo.vw_user_item
AS
WITH scored_interactions AS
(
    SELECT
        i.user_id,
        i.item_id,
        i.rating,
        i.helpful_vote,
        i.verified_purchase,
        i.event_timestamp,
        CAST(
            1.0
            + (COALESCE(i.rating, 0.0) * 1.0)
            + (CAST(i.helpful_vote AS FLOAT) * 0.1)
            + (CASE WHEN i.verified_purchase = 1 THEN 0.2 ELSE 0.0 END)
            AS FLOAT
        ) AS implicit_score_row
    FROM dbo.Interactions AS i
),
user_item_agg AS
(
    SELECT
        si.user_id,
        si.item_id,
        MAX(si.implicit_score_row)                          AS implicit_score,
        AVG(CAST(si.rating AS FLOAT))                       AS avg_rating,
        COUNT(*)                                            AS interaction_count,
        SUM(CASE WHEN si.verified_purchase = 1 THEN 1 ELSE 0 END) AS verified_count,
        MAX(si.event_timestamp)                             AS last_event_timestamp,
        MIN(si.event_timestamp)                             AS first_event_timestamp
    FROM scored_interactions AS si
    GROUP BY si.user_id, si.item_id
)
SELECT
    uia.user_id,
    uia.item_id,
    uia.implicit_score,
    uia.avg_rating,
    uia.interaction_count,
    uia.verified_count,
    uia.last_event_timestamp,
    uia.first_event_timestamp,
    it.title,
    it.brand,
    it.main_category,
    it.avg_rating                                       AS item_avg_rating,
    it.rating_count                                     AS item_rating_count,
    it.price,
    it.image_url,
    it.features,
    it.description
FROM user_item_agg AS uia
INNER JOIN dbo.Items AS it
    ON it.item_id = uia.item_id
WHERE it.image_url IS NOT NULL
  AND LTRIM(RTRIM(it.image_url)) <> N'';
GO

PRINT N'View dbo.vw_user_item created or altered successfully.';
GO

-- QUERY: SELECT * FROM dbo.vw_user_item
