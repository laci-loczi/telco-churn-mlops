#!/bin/bash
# Creates Prefect's database next to MLflow's, in the same Postgres.
# Runs ONLY on the first initialisation of the postgres volume (that is how
# docker-entrypoint-initdb.d works). For an existing volume see docs/hw3.md.
set -e
psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" <<-SQL
    CREATE DATABASE ${PREFECT_DB:-prefectdb};
SQL
echo "created database ${PREFECT_DB:-prefectdb}"
