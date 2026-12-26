with events as (
    select * exclude (payload_id) from raw.logs.events
)
select e.* rename (event_id as id), f.value as item
from events e,
lateral flatten(input => e.items) f
qualify row_number() over (partition by e.event_id order by e.created_at) = 1
