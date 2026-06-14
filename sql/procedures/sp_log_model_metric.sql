/*
================================================================================
  HybridRecSys — sp_log_model_metric
  Project : Hybrid E-Commerce Product Recommendation System
  Run in  : SQL Server Management Studio (SSMS) — after schema is created
================================================================================
  Purpose :
    Persist monitoring and offline evaluation KPIs into dbo.ModelMetrics.
    Called by src/monitoring/performance_tracker.py via queries.py.

  Parameters :
    @model_name     NVARCHAR(128)
    @metric_name    NVARCHAR(64)
    @metric_value   FLOAT
    @k_value        INT — optional rank cut-off (NULL when encoded in metric_name)

  Inserts into : dbo.ModelMetrics
================================================================================
*/

USE HybridRecSys;
GO

SET ANSI_NULLS ON;
GO
SET QUOTED_IDENTIFIER ON;
GO

CREATE OR ALTER PROCEDURE dbo.sp_log_model_metric
    @model_name   NVARCHAR(128),
    @metric_name  NVARCHAR(64),
    @metric_value FLOAT,
    @k_value      INT = NULL
AS
BEGIN
    SET NOCOUNT ON;

    IF @model_name IS NULL OR LTRIM(RTRIM(@model_name)) = N''
    BEGIN
        RAISERROR(N'@model_name must not be null or empty.', 16, 1);
        RETURN;
    END;

    IF @metric_name IS NULL OR LTRIM(RTRIM(@metric_name)) = N''
    BEGIN
        RAISERROR(N'@metric_name must not be null or empty.', 16, 1);
        RETURN;
    END;

    IF @metric_value IS NULL OR @metric_value < 0.0
    BEGIN
        RAISERROR(N'@metric_value must be a non-negative value.', 16, 1);
        RETURN;
    END;

    IF @k_value IS NOT NULL AND @k_value <= 0
    BEGIN
        RAISERROR(N'@k_value must be NULL or a positive integer.', 16, 1);
        RETURN;
    END;

    INSERT INTO dbo.ModelMetrics
    (
        model_name,
        metric_name,
        metric_value,
        k_value,
        recorded_at
    )
    VALUES
    (
        @model_name,
        @metric_name,
        @metric_value,
        @k_value,
        SYSUTCDATETIME()
    );

    SELECT
        SCOPE_IDENTITY()    AS metric_id,
        @model_name         AS model_name,
        @metric_name        AS metric_name,
        @metric_value       AS metric_value,
        @k_value            AS k_value,
        SYSUTCDATETIME()    AS recorded_at;
END;
GO

PRINT N'Procedure dbo.sp_log_model_metric created or altered successfully.';
GO

-- EXEC: EXEC dbo.sp_log_model_metric @model_name = :model_name, @metric_name = :metric_name, @metric_value = :metric_value, @k_value = :k_value
