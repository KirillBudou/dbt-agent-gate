SELECT
    payment_id,
    customer_id,
    CAST(NVL(amount_cents, 0) AS NUMBER(18, 2)) / 100.0 AS gross_amount,
    CAST(NVL(fee_cents, 0) AS NUMBER(18, 2)) / 100.0 AS fee_amount,
    UPPER(currency) AS currency,
    IFF(status = 'settled', 'settled', status) AS status,
    DATE_TRUNC('day', created_at)::DATE AS payment_date,
    created_at
FROM {{ source('raw_stripe', 'payments') }}
