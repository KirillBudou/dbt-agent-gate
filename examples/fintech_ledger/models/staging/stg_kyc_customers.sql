SELECT
    customer_id,
    email,
    iban,
    UPPER(country_code) AS country_code,
    kyc_tier,
    updated_at
FROM {{ source('raw_kyc', 'customers') }}
QUALIFY ROW_NUMBER() OVER (
    PARTITION BY customer_id
    ORDER BY updated_at DESC
) = 1
