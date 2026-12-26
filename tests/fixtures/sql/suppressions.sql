-- dbt-agent-gate: ignore-file[MED-003, MED-005] reason="Fixture relations"
-- dbt-agent-gate: ignore[FINOPS-003] reason='Wide export'

/* skip
   this block */
-- dbt-agent-gate: ignore[PII-001, PII-002]
-- another comment
select *
from raw.logs.events -- dbt-agent-gate: ignore[FINOPS-005]
