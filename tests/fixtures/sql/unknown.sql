select {{ dbt_utils.generate_surrogate_key(['a', 'b']) }} as sk,
       {{ custom_macro() }} as example,
       {{ custom_macro() }} as repeated
from {{ ref("events") }}
