{{
    config(
        materialized='table',
        copy_grants=true,
        post_hook="{{ apply_snowflake_tags() }}"
    )
}}

SELECT
    customer_id,
    SHA2(email, 256) AS email_hash,
    iban,
    country_code,
    kyc_tier,
    updated_at
FROM {{ ref('stg_kyc_customers') }}
