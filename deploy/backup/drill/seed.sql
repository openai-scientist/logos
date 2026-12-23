-- Rows of the restore drill. Every address is under example.com.
-- Users join the default tenant that the tenants migration creates.
insert into users (id, tenant_id, email, email_normalized, display_name, status, created_at, updated_at)
select gen_random_uuid(),
       '00000000-0000-4000-8000-000000000001',
       'drill-' || n || '@example.com',
       'drill-' || n || '@example.com',
       'Drill user ' || n,
       'active',
       now(),
       now()
from generate_series(1, 5) as n;
