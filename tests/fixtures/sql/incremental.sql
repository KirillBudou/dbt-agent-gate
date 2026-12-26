{{ config(
    materialized='incremental',
    meta={'note': '}}'}
) }}
{# Header
   describing this model #}
select customer_id, updated_at
from {{ ref('stg_customers') }}
{% if is_incremental() %}
where updated_at > (select max(updated_at) from {{ this }})
{% endif %}
