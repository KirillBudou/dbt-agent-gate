SELECT
    p.payment_id,
    p.customer_id,
    p.payment_date,
    p.created_at,
    p.currency,
    p.status,
    fx.eur_rate,
    ROUND(p.gross_amount * fx.eur_rate, 2) AS gross_amount_eur,
    ROUND(p.fee_amount * fx.eur_rate, 2) AS fee_amount_eur,
    ROUND((p.gross_amount - p.fee_amount) * fx.eur_rate, 2) AS net_amount_eur
FROM {{ ref('stg_stripe_payments') }} AS p
INNER JOIN {{ ref('stg_fx_daily_rates') }} AS fx
    ON p.payment_date = fx.rate_date
    AND p.currency = fx.currency
