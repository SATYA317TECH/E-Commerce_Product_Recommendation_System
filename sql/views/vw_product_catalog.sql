/*
================================================================================
  HybridRecSys — vw_product_catalog
  Project : Hybrid E-Commerce Product Recommendation System
  Run in  : SQL Server Management Studio (SSMS) — after schema + ingest
================================================================================
  Purpose :
    Content-based catalog: items with images and titles for TF-IDF / FAISS.
    Filters to recommendable products only.

  Filters :
    image_url IS NOT NULL AND title IS NOT NULL (non-empty)

  Derived columns :
    content_text    = title + brand + features + description (space-separated)
    popularity_score = avg_rating + LOG(rating_count + 1) + LOG(interaction_count + 1)
================================================================================
*/

USE HybridRecSys;
GO

SET ANSI_NULLS ON;
GO
SET QUOTED_IDENTIFIER ON;
GO

CREATE OR ALTER VIEW dbo.vw_product_catalog
AS
WITH item_interaction_counts AS
(
    SELECT
        i.item_id,
        COUNT(*) AS interaction_count
    FROM dbo.Interactions AS i
    GROUP BY i.item_id
)
SELECT
    it.item_id,
    it.title,
    it.brand,
    it.main_category,
    it.avg_rating,
    it.rating_count,
    it.price,
    it.image_url,
    it.features,
    it.description,
    CONCAT_WS(
        N' ',
        NULLIF(LTRIM(RTRIM(it.title)), N''),
        NULLIF(LTRIM(RTRIM(it.brand)), N''),
        NULLIF(LTRIM(RTRIM(it.features)), N''),
        NULLIF(LTRIM(RTRIM(it.description)), N'')
    )                                                   AS content_text,
    COALESCE(ic.interaction_count, 0)                   AS interaction_count,
    CAST(
        COALESCE(it.avg_rating, 0.0)
        + LOG(COALESCE(it.rating_count, 0) + 1.0)
        + LOG(COALESCE(ic.interaction_count, 0) + 1.0)
        AS FLOAT
    )                                                   AS popularity_score
FROM dbo.Items AS it
LEFT JOIN item_interaction_counts AS ic
    ON ic.item_id = it.item_id
WHERE it.image_url IS NOT NULL
  AND LTRIM(RTRIM(it.image_url)) <> N''
  AND it.title IS NOT NULL
  AND LTRIM(RTRIM(it.title)) <> N'';
GO

PRINT N'View dbo.vw_product_catalog created or altered successfully.';
GO

-- QUERY: SELECT * FROM dbo.vw_product_catalog
