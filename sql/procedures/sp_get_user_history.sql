/*
================================================================================
  HybridRecSys — sp_get_user_history
  Project : Hybrid E-Commerce Product Recommendation System
  Run in  : SQL Server Management Studio (SSMS) — after views are created
================================================================================
  Purpose :
    Return a user's interaction history ranked by implicit score.
    Called by FastAPI at inference time (src/database/queries.py).

  Parameters :
    @user_id  NVARCHAR(128) — Amazon reviewerID
    @top_n    INT = 50       — maximum rows returned

  Source : dbo.vw_user_item
================================================================================
*/

USE HybridRecSys;
GO

SET ANSI_NULLS ON;
GO
SET QUOTED_IDENTIFIER ON;
GO

CREATE OR ALTER PROCEDURE dbo.sp_get_user_history
    @user_id NVARCHAR(128),
    @top_n   INT = 50
AS
BEGIN
    SET NOCOUNT ON;

    IF @user_id IS NULL OR LTRIM(RTRIM(@user_id)) = N''
    BEGIN
        RAISERROR(N'@user_id must not be null or empty.', 16, 1);
        RETURN;
    END;

    IF @top_n IS NULL OR @top_n < 1
    BEGIN
        SET @top_n = 50;
    END;

    SELECT TOP (@top_n)
        v.user_id,
        v.item_id,
        v.implicit_score,
        v.avg_rating,
        v.interaction_count,
        v.verified_count,
        v.last_event_timestamp,
        v.first_event_timestamp,
        v.title,
        v.brand,
        v.main_category,
        v.item_avg_rating,
        v.item_rating_count,
        v.price,
        v.image_url,
        v.features,
        v.description
    FROM dbo.vw_user_item AS v
    WHERE v.user_id = @user_id
    ORDER BY
        v.implicit_score DESC,
        v.last_event_timestamp DESC,
        v.interaction_count DESC;
END;
GO

PRINT N'Procedure dbo.sp_get_user_history created or altered successfully.';
GO

-- EXEC: EXEC dbo.sp_get_user_history @user_id = :user_id, @top_n = :top_n
