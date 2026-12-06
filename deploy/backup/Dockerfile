# The backup job: pg_dump and psql from the same Postgres major as the stack, plus rclone.
FROM postgres:16-alpine@sha256:0cefaabd882e42bcb2a2f3dc56d3ce4770560ba62fd7f197f1a2e008fd5731ab
RUN apk add --no-cache rclone
COPY backup.sh restore.sh verify.sh nightly.sh /backup/
ENTRYPOINT []
CMD ["sh", "/backup/nightly.sh"]
