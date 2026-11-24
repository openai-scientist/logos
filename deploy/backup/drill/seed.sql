-- Rows of the restore drill. Every address is under example.com.
insert into users (id, email, email_normalized, display_name, status, created_at, updated_at)
select gen_random_uuid(),
       'drill-' || n || '@example.com',
       'drill-' || n || '@example.com',
       'Drill user ' || n,
       'active',
       now(),
       now()
from generate_series(1, 5) as n;
