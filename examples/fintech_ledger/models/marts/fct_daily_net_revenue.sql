SELECT
    p.payment_date AS revenue_date,
    c.country_code,
    COUNT(DISTINCT p.payment_id) AS payment_count,
    ROUND(SUM(p.gross_amount_eur), 2) AS gross_revenue_eur,
    ROUND(SUM(p.net_amount_eur), 2) AS net_revenue_eur
FROM {{ ref('int_payments_eur') }} AS p
INNER JOIN {{ ref('stg_kyc_customers') }} AS c
    ON p.customer_id = c.customer_id
WHERE p.status = 'settled'
GROUP BY 1, 2
