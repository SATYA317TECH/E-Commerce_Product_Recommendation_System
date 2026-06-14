/*
================================================================================
  HybridRecSys — Sample / Debug Queries
  Project : Hybrid E-Commerce Product Recommendation System
  Run in  : SQL Server Management Studio (SSMS)
  Database: HybridRecSys
================================================================================
  Purpose :
    Manual validation, EDA support, and post-ingest health checks.
    Run individual sections as needed (highlight + Execute).

  Prerequisites :
    schema.sql, indexes.sql, ingest_via_bulk.sql, views, procedures deployed
================================================================================
*/

USE HybridRecSys;
GO

SET NOCOUNT ON;
GO

/* ========================================================================== */
/* 1. Row counts — all tables                                                 */
/* ========================================================================== */
PRINT N'--- 1. Row counts (all tables) ---';
GO

SELECT N'Items' AS table_name, COUNT(*) AS row_count
FROM dbo.Items
UNION ALL
SELECT N'Interactions', COUNT(*)
FROM dbo.Interactions
UNION ALL
SELECT N'RecommendationLog', COUNT(*)
FROM dbo.RecommendationLog
UNION ALL
SELECT N'ModelMetrics', COUNT(*)
FROM dbo.ModelMetrics
ORDER BY table_name;
GO

/* ========================================================================== */
/* 2. Sparsity check — user-item matrix density                               */
/* ========================================================================== */
PRINT N'--- 2. Sparsity check ---';
GO

WITH matrix_stats AS
(
    SELECT
        COUNT(DISTINCT user_id)                           AS distinct_users,
        COUNT(DISTINCT item_id)                           AS distinct_items,
        COUNT(*)                                          AS total_interactions,
        CAST(COUNT(DISTINCT user_id) AS FLOAT)
            * CAST(COUNT(DISTINCT item_id) AS FLOAT)      AS possible_pairs
    FROM dbo.Interactions
)
SELECT
    distinct_users,
    distinct_items,
    total_interactions,
    possible_pairs,
    CAST(total_interactions / NULLIF(possible_pairs, 0) AS DECIMAL(18, 10)) AS density,
    CAST(1.0 - (total_interactions / NULLIF(possible_pairs, 0)) AS DECIMAL(18, 10)) AS sparsity_ratio
FROM matrix_stats;
GO

/* ========================================================================== */
/* 3. Rating distribution                                                   */
/* ========================================================================== */
PRINT N'--- 3. Rating distribution ---';
GO

SELECT
    CAST(ROUND(rating, 0) AS INT)                       AS rating_bucket,
    COUNT(*)                                            AS interaction_count,
    CAST(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER () AS DECIMAL(5, 2)) AS pct_of_total
FROM dbo.Interactions
WHERE rating IS NOT NULL
GROUP BY CAST(ROUND(rating, 0) AS INT)
ORDER BY rating_bucket;
GO

/* ========================================================================== */
/* 4. Top 10 items by interaction count                                       */
/* ========================================================================== */
PRINT N'--- 4. Top 10 items by interactions ---';
GO

SELECT TOP 10
    i.item_id,
    it.title,
    it.main_category,
    it.avg_rating,
    it.price,
    COUNT(*)                                            AS interaction_count,
    COUNT(DISTINCT i.user_id)                           AS distinct_users
FROM dbo.Interactions AS i
INNER JOIN dbo.Items AS it
    ON it.item_id = i.item_id
GROUP BY
    i.item_id,
    it.title,
    it.main_category,
    it.avg_rating,
    it.price
ORDER BY interaction_count DESC;
GO

/* ========================================================================== */
/* 5. Top 10 most active users                                                */
/* ========================================================================== */
PRINT N'--- 5. Top 10 active users ---';
GO

SELECT TOP 10
    i.user_id,
    COUNT(*)                                            AS interaction_count,
    COUNT(DISTINCT i.item_id)                           AS distinct_items,
    AVG(CAST(i.rating AS FLOAT))                        AS avg_rating,
    SUM(CASE WHEN i.verified_purchase = 1 THEN 1 ELSE 0 END) AS verified_count
FROM dbo.Interactions AS i
GROUP BY i.user_id
ORDER BY interaction_count DESC;
GO

/* ========================================================================== */
/* 6. Items without images                                                    */
/* ========================================================================== */
PRINT N'--- 6. Items without images ---';
GO

SELECT
    COUNT(*)                                            AS items_without_image,
    CAST(COUNT(*) * 100.0 / NULLIF((SELECT COUNT(*) FROM dbo.Items), 0) AS DECIMAL(5, 2)) AS pct_of_catalog
FROM dbo.Items
WHERE image_url IS NULL OR LTRIM(RTRIM(image_url)) = N'';

SELECT TOP 20
    item_id,
    title,
    main_category,
    avg_rating,
    rating_count
FROM dbo.Items
WHERE image_url IS NULL OR LTRIM(RTRIM(image_url)) = N''
ORDER BY rating_count DESC, item_id;
GO

/* ========================================================================== */
/* 7. Category distribution                                                   */
/* ========================================================================== */
PRINT N'--- 7. Category distribution ---';
GO

SELECT
    it.main_category,
    COUNT(DISTINCT it.item_id)                          AS item_count,
    COUNT(i.interaction_id)                             AS interaction_count,
    AVG(it.avg_rating)                                  AS avg_item_rating,
    AVG(it.price)                                       AS avg_price
FROM dbo.Items AS it
LEFT JOIN dbo.Interactions AS i
    ON i.item_id = it.item_id
GROUP BY it.main_category
ORDER BY interaction_count DESC;
GO

/* ========================================================================== */
/* 8. 5-core filter check — users with fewer than 5 interactions              */
/*    (expect 0 rows — source data is pre-filtered)                           */
/* ========================================================================== */
PRINT N'--- 8. 5-core check — users ---';
GO

SELECT
    user_id,
    COUNT(*)                                            AS interaction_count
FROM dbo.Interactions
GROUP BY user_id
HAVING COUNT(*) < 5
ORDER BY interaction_count, user_id;
GO

SELECT
    COUNT(*)                                            AS users_below_5_core,
    CASE WHEN COUNT(*) = 0 THEN N'PASS' ELSE N'FAIL' END AS check_result
FROM (
    SELECT user_id
    FROM dbo.Interactions
    GROUP BY user_id
    HAVING COUNT(*) < 5
) AS failing_users;
GO

/* ========================================================================== */
/* 9. 5-core filter check — items with fewer than 5 interactions              */
/*    (expect 0 rows — source data is pre-filtered)                           */
/* ========================================================================== */
PRINT N'--- 9. 5-core check — items ---';
GO

SELECT
    item_id,
    COUNT(*)                                            AS interaction_count
FROM dbo.Interactions
GROUP BY item_id
HAVING COUNT(*) < 5
ORDER BY interaction_count, item_id;
GO

SELECT
    COUNT(*)                                            AS items_below_5_core,
    CASE WHEN COUNT(*) = 0 THEN N'PASS' ELSE N'FAIL' END AS check_result
FROM (
    SELECT item_id
    FROM dbo.Interactions
    GROUP BY item_id
    HAVING COUNT(*) < 5
) AS failing_items;
GO

/* ========================================================================== */
/* 10. Sample user history — sp_get_user_history                              */
/*     Uses the most active user in the dataset                               */
/* ========================================================================== */
PRINT N'--- 10. Sample user history (stored procedure) ---';
GO

DECLARE @SampleUserId NVARCHAR(128);

SELECT TOP 1
    @SampleUserId = user_id
FROM dbo.Interactions
GROUP BY user_id
ORDER BY COUNT(*) DESC;

PRINT N'Sample user_id: ' + @SampleUserId;

EXEC dbo.sp_get_user_history
    @user_id = @SampleUserId,
    @top_n   = 20;
GO

/* ========================================================================== */
/* 11. Recommendation log summary                                             */
/* ========================================================================== */
PRINT N'--- 11. Recommendation log summary ---';
GO

SELECT
    COUNT(*)                                            AS total_recommendations,
    COUNT(DISTINCT user_id)                             AS distinct_users_served,
    COUNT(DISTINCT item_id)                             AS distinct_items_recommended,
    COUNT(DISTINCT model_used)                          AS distinct_models,
    MIN(served_at)                                      AS first_served_at,
    MAX(served_at)                                      AS last_served_at,
    AVG(score)                                          AS avg_score,
    MIN(score)                                          AS min_score,
    MAX(score)                                          AS max_score
FROM dbo.RecommendationLog;
GO

SELECT
    model_used,
    COUNT(*)                                            AS recommendation_count,
    COUNT(DISTINCT user_id)                             AS distinct_users,
    AVG(score)                                          AS avg_score,
    MIN(served_at)                                      AS first_served_at,
    MAX(served_at)                                      AS last_served_at
FROM dbo.RecommendationLog
GROUP BY model_used
ORDER BY recommendation_count DESC;
GO

SELECT
    CAST(served_at AS DATE)                             AS served_date,
    model_used,
    COUNT(*)                                            AS daily_count
FROM dbo.RecommendationLog
GROUP BY CAST(served_at AS DATE), model_used
ORDER BY served_date DESC, model_used;
GO

PRINT N'Sample queries completed.';
GO
