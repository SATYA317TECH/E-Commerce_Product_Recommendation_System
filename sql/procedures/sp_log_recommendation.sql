/*
================================================================================
  HybridRecSys — sp_log_recommendation
  Project : Hybrid E-Commerce Product Recommendation System
  Run in  : SQL Server Management Studio (SSMS) — after schema is created
================================================================================
  Purpose :
    Persist every served recommendation for monitoring and Power BI.
    Called by FastAPI after hybrid ranking (src/database/queries.py).

  Parameters :
    @user_id     NVARCHAR(128)
    @item_id     NVARCHAR(128)
    @score       FLOAT
    @model_used  NVARCHAR(128) — e.g. 'hybrid_weighted_blend', 'als', 'ncf'

  Inserts into : dbo.RecommendationLog
================================================================================
*/

USE HybridRecSys;
GO

SET ANSI_NULLS ON;
GO
SET QUOTED_IDENTIFIER ON;
GO

CREATE OR ALTER PROCEDURE dbo.sp_log_recommendation
    @user_id    NVARCHAR(128),
    @item_id    NVARCHAR(128),
    @score      FLOAT,
    @model_used NVARCHAR(128)
AS
BEGIN
    SET NOCOUNT ON;

    IF @user_id IS NULL OR LTRIM(RTRIM(@user_id)) = N''
    BEGIN
        RAISERROR(N'@user_id must not be null or empty.', 16, 1);
        RETURN;
    END;

    IF @item_id IS NULL OR LTRIM(RTRIM(@item_id)) = N''
    BEGIN
        RAISERROR(N'@item_id must not be null or empty.', 16, 1);
        RETURN;
    END;

    IF @model_used IS NULL OR LTRIM(RTRIM(@model_used)) = N''
    BEGIN
        RAISERROR(N'@model_used must not be null or empty.', 16, 1);
        RETURN;
    END;

    IF @score IS NULL OR @score < 0.0
    BEGIN
        RAISERROR(N'@score must be a non-negative value.', 16, 1);
        RETURN;
    END;

    IF NOT EXISTS (
        SELECT 1
        FROM dbo.Items
        WHERE item_id = @item_id
    )
    BEGIN
        RAISERROR(N'Item_id ''%s'' does not exist in dbo.Items.', 16, 1, @item_id);
        RETURN;
    END;

    INSERT INTO dbo.RecommendationLog
    (
        user_id,
        item_id,
        score,
        model_used,
        served_at
    )
    VALUES
    (
        @user_id,
        @item_id,
        @score,
        @model_used,
        SYSUTCDATETIME()
    );

    SELECT
        SCOPE_IDENTITY()    AS log_id,
        @user_id            AS user_id,
        @item_id            AS item_id,
        @score              AS score,
        @model_used         AS model_used,
        SYSUTCDATETIME()    AS served_at;
END;
GO

PRINT N'Procedure dbo.sp_log_recommendation created or altered successfully.';
GO

-- EXEC: EXEC dbo.sp_log_recommendation @user_id = :user_id, @item_id = :item_id, @score = :score, @model_used = :model_used
