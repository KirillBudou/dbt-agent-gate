SELECT
    CAST(rate_date AS DATE) AS rate_date,
    UPPER(currency) AS currency,
    CAST(eur_rate AS NUMBER(18, 6)) AS eur_rate
FROM {{ source('raw_fx', 'daily_rates') }}
