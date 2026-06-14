/*
================================================================================
  HybridRecSys — Database Schema
  Project : Hybrid E-Commerce Product Recommendation System
  Run in  : SQL Server Management Studio (SSMS)
  Order   : Execute BEFORE indexes.sql and ingest_via_bulk.sql
================================================================================
  Tables  : Items, Interactions, RecommendationLog, ModelMetrics
  Notes   :
    - interactions.csv has NO interaction_id — IDENTITY generates it on load
    - Items must be loaded before Interactions (FK dependency)
================================================================================
*/

/* -------------------------------------------------------------------------- */
/* Create database                                                            */
/* -------------------------------------------------------------------------- */
IF NOT EXISTS (
    SELECT 1
    FROM sys.databases
    WHERE name = N'HybridRecSys'
)
BEGIN
    CREATE DATABASE HybridRecSys;
END;
GO

USE HybridRecSys;
GO

SET ANSI_NULLS ON;
GO
SET QUOTED_IDENTIFIER ON;
GO

/* -------------------------------------------------------------------------- */
/* Drop existing objects (dependency order)                                   */
/* -------------------------------------------------------------------------- */
IF OBJECT_ID(N'dbo.Interactions', N'U') IS NOT NULL
    DROP TABLE dbo.Interactions;
GO

IF OBJECT_ID(N'dbo.RecommendationLog', N'U') IS NOT NULL
    DROP TABLE dbo.RecommendationLog;
GO

IF OBJECT_ID(N'dbo.ModelMetrics', N'U') IS NOT NULL
    DROP TABLE dbo.ModelMetrics;
GO

IF OBJECT_ID(N'dbo.Items', N'U') IS NOT NULL
    DROP TABLE dbo.Items;
GO

/* -------------------------------------------------------------------------- */
/* Items — product catalog (from meta_Electronics + computed ratings)         */
/* CSV columns (pipe-delimited, header row):                                 */
/*   item_id | title | brand | main_category | avg_rating | rating_count |   */
/*   price | image_url | features | description                              */
/* -------------------------------------------------------------------------- */
CREATE TABLE dbo.Items
(
    item_id         NVARCHAR(128)   NOT NULL,
    title           NVARCHAR(500)   NOT NULL,
    brand           NVARCHAR(256)   NOT NULL    CONSTRAINT DF_Items_Brand DEFAULT (N''),
    main_category   NVARCHAR(256)   NOT NULL,
    avg_rating      FLOAT           NULL,
    rating_count    INT             NULL,
    price           DECIMAL(10, 2)  NULL,
    image_url       NVARCHAR(2048)  NULL,
    features        NVARCHAR(1000)  NULL,
    description     NVARCHAR(1000)  NULL,
    created_at      DATETIME2(3)    NOT NULL    CONSTRAINT DF_Items_CreatedAt DEFAULT (SYSUTCDATETIME()),

    CONSTRAINT PK_Items PRIMARY KEY CLUSTERED (item_id),
    CONSTRAINT CK_Items_AvgRating CHECK (
        avg_rating IS NULL OR (avg_rating >= 1.0 AND avg_rating <= 5.0)
    ),
    CONSTRAINT CK_Items_RatingCount CHECK (
        rating_count IS NULL OR rating_count >= 0
    ),
    CONSTRAINT CK_Items_Price CHECK (
        price IS NULL OR price >= 0
    )
);
GO

/* -------------------------------------------------------------------------- */
/* Interactions — user reviews (from Electronics_5.json.gz)                    */
/* CSV columns (NO interaction_id — IDENTITY supplies it):                     */
/*   user_id | item_id | rating | helpful_vote | verified_purchase |         */
/*   event_timestamp                                                         */
/* -------------------------------------------------------------------------- */
CREATE TABLE dbo.Interactions
(
    interaction_id      BIGINT          NOT NULL    IDENTITY(1, 1),
    user_id             NVARCHAR(64)    NOT NULL,
    item_id             NVARCHAR(128)   NOT NULL,
    rating              FLOAT           NULL,
    helpful_vote        INT             NOT NULL    CONSTRAINT DF_Interactions_HelpfulVote DEFAULT (0),
    verified_purchase   BIT             NOT NULL    CONSTRAINT DF_Interactions_Verified DEFAULT (0),
    event_timestamp     BIGINT          NOT NULL,
    created_at          DATETIME2(3)    NOT NULL    CONSTRAINT DF_Interactions_CreatedAt DEFAULT (SYSUTCDATETIME()),

    CONSTRAINT PK_Interactions PRIMARY KEY CLUSTERED (interaction_id),
    CONSTRAINT FK_Interactions_Items FOREIGN KEY (item_id)
        REFERENCES dbo.Items (item_id),
    CONSTRAINT CK_Interactions_Rating CHECK (
        rating IS NULL OR (rating >= 1.0 AND rating <= 5.0)
    ),
    CONSTRAINT CK_Interactions_HelpfulVote CHECK (helpful_vote >= 0),
    CONSTRAINT CK_Interactions_VerifiedPurchase CHECK (verified_purchase IN (0, 1)),
    CONSTRAINT CK_Interactions_EventTimestamp CHECK (event_timestamp > 0)
);
GO

/* -------------------------------------------------------------------------- */
/* RecommendationLog — served recommendations (API inference + Power BI)   */
/* -------------------------------------------------------------------------- */
CREATE TABLE dbo.RecommendationLog
(
    log_id      BIGINT          NOT NULL    IDENTITY(1, 1),
    user_id     NVARCHAR(64)    NOT NULL,
    item_id     NVARCHAR(128)   NOT NULL,
    score       FLOAT           NOT NULL,
    model_used  NVARCHAR(128)   NOT NULL,
    served_at   DATETIME2(3)    NOT NULL    CONSTRAINT DF_RecommendationLog_ServedAt DEFAULT (SYSUTCDATETIME()),

    CONSTRAINT PK_RecommendationLog PRIMARY KEY CLUSTERED (log_id),
    CONSTRAINT FK_RecommendationLog_Items FOREIGN KEY (item_id)
        REFERENCES dbo.Items (item_id),
    CONSTRAINT CK_RecommendationLog_Score CHECK (score >= 0.0)
);
GO

/* -------------------------------------------------------------------------- */
/* ModelMetrics — offline evaluation KPIs (monitoring + Power BI)            */
/* -------------------------------------------------------------------------- */
CREATE TABLE dbo.ModelMetrics
(
    metric_id       BIGINT          NOT NULL    IDENTITY(1, 1),
    model_name      NVARCHAR(128)   NOT NULL,
    metric_name     NVARCHAR(64)    NOT NULL,
    metric_value    FLOAT           NOT NULL,
    k_value         INT             NULL,
    recorded_at     DATETIME2(3)    NOT NULL    CONSTRAINT DF_ModelMetrics_RecordedAt DEFAULT (SYSUTCDATETIME()),

    CONSTRAINT PK_ModelMetrics PRIMARY KEY CLUSTERED (metric_id),
    CONSTRAINT CK_ModelMetrics_Value CHECK (metric_value >= 0.0),
    CONSTRAINT CK_ModelMetrics_KValue CHECK (k_value IS NULL OR k_value > 0)
);
GO

PRINT N'HybridRecSys schema created successfully.';
GO
