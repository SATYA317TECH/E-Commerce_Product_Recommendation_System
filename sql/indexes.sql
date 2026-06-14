/*
================================================================================
  HybridRecSys — Performance Indexes
  Project : Hybrid E-Commerce Product Recommendation System
  Run in  : SQL Server Management Studio (SSMS)
  Order   : Execute AFTER schema.sql, BEFORE ingest_via_bulk.sql
================================================================================
  Indexes (9):
    1. Interactions — user_id
    2. Interactions — item_id
    3. Interactions — event_timestamp
    4. Interactions — user_id + item_id (composite)
    5. Items — main_category
    6. Items — image_url (filtered: non-null / non-empty)
    7. RecommendationLog — user_id
    8. RecommendationLog — served_at
    9. RecommendationLog — user_id + served_at (composite, for date-range queries)
================================================================================
*/

USE HybridRecSys;
GO

SET ANSI_NULLS ON;
GO
SET QUOTED_IDENTIFIER ON;
GO

/* -------------------------------------------------------------------------- */
/* Drop indexes if re-running script                                          */
/* -------------------------------------------------------------------------- */
IF EXISTS (SELECT 1 FROM sys.indexes WHERE name = N'IX_Interactions_UserId' AND object_id = OBJECT_ID(N'dbo.Interactions'))
    DROP INDEX IX_Interactions_UserId ON dbo.Interactions;
GO

IF EXISTS (SELECT 1 FROM sys.indexes WHERE name = N'IX_Interactions_ItemId' AND object_id = OBJECT_ID(N'dbo.Interactions'))
    DROP INDEX IX_Interactions_ItemId ON dbo.Interactions;
GO

IF EXISTS (SELECT 1 FROM sys.indexes WHERE name = N'IX_Interactions_EventTimestamp' AND object_id = OBJECT_ID(N'dbo.Interactions'))
    DROP INDEX IX_Interactions_EventTimestamp ON dbo.Interactions;
GO

IF EXISTS (SELECT 1 FROM sys.indexes WHERE name = N'IX_Interactions_UserId_ItemId' AND object_id = OBJECT_ID(N'dbo.Interactions'))
    DROP INDEX IX_Interactions_UserId_ItemId ON dbo.Interactions;
GO

IF EXISTS (SELECT 1 FROM sys.indexes WHERE name = N'IX_Items_MainCategory' AND object_id = OBJECT_ID(N'dbo.Items'))
    DROP INDEX IX_Items_MainCategory ON dbo.Items;
GO

IF EXISTS (SELECT 1 FROM sys.indexes WHERE name = N'IX_Items_ImageUrl_Filtered' AND object_id = OBJECT_ID(N'dbo.Items'))
    DROP INDEX IX_Items_ImageUrl_Filtered ON dbo.Items;
GO

IF EXISTS (SELECT 1 FROM sys.indexes WHERE name = N'IX_RecommendationLog_UserId' AND object_id = OBJECT_ID(N'dbo.RecommendationLog'))
    DROP INDEX IX_RecommendationLog_UserId ON dbo.RecommendationLog;
GO

IF EXISTS (SELECT 1 FROM sys.indexes WHERE name = N'IX_RecommendationLog_ServedAt' AND object_id = OBJECT_ID(N'dbo.RecommendationLog'))
    DROP INDEX IX_RecommendationLog_ServedAt ON dbo.RecommendationLog;
GO

IF EXISTS (SELECT 1 FROM sys.indexes WHERE name = N'IX_RecommendationLog_UserId_ServedAt' AND object_id = OBJECT_ID(N'dbo.RecommendationLog'))
    DROP INDEX IX_RecommendationLog_UserId_ServedAt ON dbo.RecommendationLog;
GO

/* -------------------------------------------------------------------------- */
/* Interactions indexes                                                       */
/* -------------------------------------------------------------------------- */

-- 1. User history lookups (sp_get_user_history, collaborative filtering)
CREATE NONCLUSTERED INDEX IX_Interactions_UserId
ON dbo.Interactions (user_id)
INCLUDE (item_id, rating, helpful_vote, verified_purchase, event_timestamp);
GO

-- 2. Item-centric queries (item popularity, content-based joins)
CREATE NONCLUSTERED INDEX IX_Interactions_ItemId
ON dbo.Interactions (item_id)
INCLUDE (user_id, rating, event_timestamp);
GO

-- 3. Temporal splits and time-based evaluation (split.py)
CREATE NONCLUSTERED INDEX IX_Interactions_EventTimestamp
ON dbo.Interactions (event_timestamp)
INCLUDE (user_id, item_id, rating);
GO

-- 4. User + item composite (deduplication checks, pair lookups)
CREATE NONCLUSTERED INDEX IX_Interactions_UserId_ItemId
ON dbo.Interactions (user_id, item_id)
INCLUDE (rating, event_timestamp);
GO

/* -------------------------------------------------------------------------- */
/* Items indexes                                                              */
/* -------------------------------------------------------------------------- */

-- 5. Category filters (vw_product_catalog, Streamlit category filter)
CREATE NONCLUSTERED INDEX IX_Items_MainCategory
ON dbo.Items (main_category)
INCLUDE (item_id, title, brand, avg_rating, price, image_url);
GO

-- 6. Catalog with images only (vw_product_catalog WHERE image_url IS NOT NULL)
CREATE NONCLUSTERED INDEX IX_Items_ImageUrl_Filtered
ON dbo.Items (image_url)
INCLUDE (item_id, title, brand, main_category, avg_rating, price)
WHERE image_url IS NOT NULL AND image_url <> N'';
GO

/* -------------------------------------------------------------------------- */
/* RecommendationLog indexes                                                  */
/* -------------------------------------------------------------------------- */

-- 7. Per-user recommendation history
CREATE NONCLUSTERED INDEX IX_RecommendationLog_UserId
ON dbo.RecommendationLog (user_id)
INCLUDE (item_id, score, model_used, served_at);
GO

-- 8. Date-range reporting (Power BI daily volume)
CREATE NONCLUSTERED INDEX IX_RecommendationLog_ServedAt
ON dbo.RecommendationLog (served_at DESC)
INCLUDE (user_id, item_id, score, model_used);
GO

-- 9. User + date composite (CTR by user over time windows)
CREATE NONCLUSTERED INDEX IX_RecommendationLog_UserId_ServedAt
ON dbo.RecommendationLog (user_id, served_at DESC)
INCLUDE (item_id, score, model_used);
GO

PRINT N'HybridRecSys indexes created successfully (9 indexes).';
GO
