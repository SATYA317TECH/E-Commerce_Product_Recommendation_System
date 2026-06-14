/*
================================================================================
  HybridRecSys — BULK INSERT Ingestion
  Project : Hybrid E-Commerce Product Recommendation System
  Run in  : SQL Server Management Studio (SSMS)
  Order   : Execute AFTER schema.sql and indexes.sql
================================================================================
  Prerequisites:
    1. Run scripts/01_prepare_csv.py to generate pipe-delimited CSVs
    2. CSV files must exist at the path below (UTF-8 with BOM from Python)
    3. CSVs include a header row (FIRSTROW = 2)
    4. SQL Server service account must have read access to the folder
       (grant read permission on data\csv_temp\ to the SQL Server service user)

  Load order:
    Items  → Interactions  (FK: Interactions.item_id → Items.item_id)

  CSV files:
    items.csv        — 9 columns, matches dbo.Items (no identity columns)
    interactions.csv — 6 columns, NO interaction_id (IDENTITY on insert)
================================================================================
*/

USE HybridRecSys;
GO

SET NOCOUNT ON;
GO

/* -------------------------------------------------------------------------- */
/* Configuration                                                              */
/* -------------------------------------------------------------------------- */
DECLARE @CsvPath NVARCHAR(512) = N'C:\Users\satya\Projects\Data Science Projects\E-Commerce_Product_Recommendation_System\data\csv_temp\';
DECLARE @ItemsFile NVARCHAR(600) = @CsvPath + N'items.csv';
DECLARE @InteractionsFile NVARCHAR(600) = @CsvPath + N'interactions.csv';

DECLARE @ItemsBefore BIGINT;
DECLARE @InteractionsBefore BIGINT;
DECLARE @ItemsAfter BIGINT;
DECLARE @InteractionsAfter BIGINT;

/* -------------------------------------------------------------------------- */
/* Pre-flight checks                                                          */
/* -------------------------------------------------------------------------- */
IF NOT EXISTS (
    SELECT 1
    FROM sys.tables
    WHERE name = N'Items' AND schema_id = SCHEMA_ID(N'dbo')
)
BEGIN
    RAISERROR(N'Table dbo.Items does not exist. Run schema.sql first.', 16, 1);
    RETURN;
END;

IF NOT EXISTS (
    SELECT 1
    FROM sys.tables
    WHERE name = N'Interactions' AND schema_id = SCHEMA_ID(N'dbo')
)
BEGIN
    RAISERROR(N'Table dbo.Interactions does not exist. Run schema.sql first.', 16, 1);
    RETURN;
END;

PRINT N'CSV path: ' + @CsvPath;
PRINT N'Items file: ' + @ItemsFile;
PRINT N'Interactions file: ' + @InteractionsFile;
GO

/* -------------------------------------------------------------------------- */
/* Truncate target tables for idempotent re-load                              */
/* (RecommendationLog / ModelMetrics are runtime tables — left intact)        */
/* -------------------------------------------------------------------------- */
USE HybridRecSys;
GO

-- Truncate in FK-safe order (RecommendationLog references Items)
TRUNCATE TABLE dbo.RecommendationLog;
TRUNCATE TABLE dbo.Interactions;
TRUNCATE TABLE dbo.Items;
GO

PRINT N'Truncated dbo.Items and dbo.Interactions for fresh load.';
GO

/* -------------------------------------------------------------------------- */
/* BULK INSERT — Items                                                        */
/* -------------------------------------------------------------------------- */
USE HybridRecSys;
GO

DECLARE @CsvPath NVARCHAR(512) = N'C:\Users\satya\Projects\Data Science Projects\E-Commerce_Product_Recommendation_System\data\csv_temp\';
DECLARE @ItemsFile NVARCHAR(600) = @CsvPath + N'items.csv';
DECLARE @Sql NVARCHAR(MAX);

SET @Sql = N'
BULK INSERT dbo.Items
FROM ''' + REPLACE(@ItemsFile, '''', '''''') + N'''
WITH
(
    FIELDTERMINATOR  = ''|'',
    ROWTERMINATOR    = ''\n'',
    FIRSTROW         = 2,
    KEEPNULLS,
    CODEPAGE         = ''65001'',
    TABLOCK,
    MAXERRORS        = 0
);';

BEGIN TRY
    EXEC sys.sp_executesql @Sql;
    PRINT N'Items BULK INSERT completed.';
END TRY
BEGIN CATCH
    PRINT N'Items BULK INSERT failed.';
    THROW;
END CATCH;
GO

/* -------------------------------------------------------------------------- */
/* BULK INSERT — Interactions (no interaction_id in CSV)                      */
/* -------------------------------------------------------------------------- */
USE HybridRecSys;
GO

DECLARE @CsvPath NVARCHAR(512) = N'C:\Users\satya\Projects\Data Science Projects\E-Commerce_Product_Recommendation_System\data\csv_temp\';
DECLARE @InteractionsFile NVARCHAR(600) = @CsvPath + N'interactions.csv';
DECLARE @Sql NVARCHAR(MAX);

SET @Sql = N'
BULK INSERT dbo.Interactions
(
    user_id,
    item_id,
    rating,
    helpful_vote,
    verified_purchase,
    event_timestamp
)
FROM ''' + REPLACE(@InteractionsFile, '''', '''''') + N'''
WITH
(
    FIELDTERMINATOR  = ''|'',
    ROWTERMINATOR    = ''\n'',
    FIRSTROW         = 2,
    KEEPNULLS,
    CODEPAGE         = ''65001'',
    TABLOCK,
    MAXERRORS        = 0
);';

BEGIN TRY
    EXEC sys.sp_executesql @Sql;
    PRINT N'Interactions BULK INSERT completed.';
END TRY
BEGIN CATCH
    PRINT N'Interactions BULK INSERT failed.';
    THROW;
END CATCH;
GO

/* -------------------------------------------------------------------------- */
/* Post-load validation                                                       */
/* -------------------------------------------------------------------------- */
USE HybridRecSys;
GO

DECLARE @ItemCount BIGINT;
DECLARE @InteractionCount BIGINT;
DECLARE @OrphanInteractions BIGINT;
DECLARE @ItemsNoImage BIGINT;
DECLARE @DistinctUsers BIGINT;
DECLARE @DistinctItems BIGINT;

SELECT @ItemCount = COUNT(*) FROM dbo.Items;
SELECT @InteractionCount = COUNT(*) FROM dbo.Interactions;

SELECT @OrphanInteractions = COUNT(*)
FROM dbo.Interactions i
WHERE NOT EXISTS (SELECT 1 FROM dbo.Items it WHERE it.item_id = i.item_id);

SELECT @ItemsNoImage = COUNT(*)
FROM dbo.Items
WHERE image_url IS NULL OR image_url = N'';

SELECT @DistinctUsers = COUNT(DISTINCT user_id) FROM dbo.Interactions;
SELECT @DistinctItems = COUNT(DISTINCT item_id) FROM dbo.Interactions;

PRINT N'';
PRINT N'========== Ingestion Summary ==========';
PRINT N'Items loaded:              ' + CAST(@ItemCount AS NVARCHAR(20));
PRINT N'Interactions loaded:       ' + CAST(@InteractionCount AS NVARCHAR(20));
PRINT N'Distinct users:            ' + CAST(@DistinctUsers AS NVARCHAR(20));
PRINT N'Distinct items (interactions): ' + CAST(@DistinctItems AS NVARCHAR(20));
PRINT N'Items without image URL:   ' + CAST(@ItemsNoImage AS NVARCHAR(20));
PRINT N'Orphan interactions (FK):  ' + CAST(@OrphanInteractions AS NVARCHAR(20));
PRINT N'=======================================';
GO

-- Sample integrity checks (5-core already in source data — spot-check only)
IF EXISTS (
    SELECT user_id
    FROM dbo.Interactions
    GROUP BY user_id
    HAVING COUNT(*) < 5
)
    PRINT N'WARNING: Some users have fewer than 5 interactions (unexpected for 5-core data).';
ELSE
    PRINT N'5-core spot check passed: all users have >= 5 interactions.';
GO

IF EXISTS (
    SELECT item_id
    FROM dbo.Interactions
    GROUP BY item_id
    HAVING COUNT(*) < 5
)
    PRINT N'WARNING: Some items have fewer than 5 interactions (unexpected for 5-core data).';
ELSE
    PRINT N'5-core spot check passed: all items have >= 5 interactions.';
GO

PRINT N'HybridRecSys bulk ingestion finished successfully.';
GO
