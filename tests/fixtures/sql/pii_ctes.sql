with customers as (
    select email, flag from {{ source('raw_kyc', 'customers') }}
), secured as (
    select sha2(email, 256) as digest, email as contact, flag
    from customers
)
select digest as email_hash, lower(trim(contact)) as email_lower, flag
from secured
