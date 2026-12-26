{{
    config(
        materialized='incremental',
        incremental_strategy='merge',
        unique_key='entry_id',
        incremental_predicates=["DBT_INTERNAL_DEST.entry_date >= DATEADD(day, -7, CURRENT_DATE())"],
        cluster_by=['entry_date'],
        tags=['marts', 'ledger']
    )
}}

SELECT
    p.payment_id || '-LEDGER' AS entry_id,
    p.payment_id,
    p.customer_id,
    p.payment_date AS entry_date,
    p.created_at AS entry_created_at,
    p.currency,
    fx.eur_rate,
    p.gross_amount_eur,
    p.fee_amount_eur,
    p.net_amount_eur
FROM {{ ref('int_payments_eur') }} AS p
LEFT JOIN {{ ref('stg_fx_daily_rates') }} AS fx
    ON p.payment_date = fx.rate_date
    AND p.currency = fx.currency
{% if is_incremental() %}
WHERE p.created_at >= (SELECT MAX(entry_created_at) FROM {{ this }})
{% endif %}
