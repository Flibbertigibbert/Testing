"""
csv_to_wallaby.py  -  load DBeaver CSV exports into existing wallaby tables.

Flow:  DBeaver (Hive query) -> export to CSV -> this script -> SQL Server (wallaby)

What it does for each load defined in LOADS below:
  1. Reads the CSV (in chunks) and works out the expected row count and total.
  2. Checks the CSV columns against the target table (names, case-insensitive).
  3. Drops the 7 audit columns if present in the CSV (the table defaults fill them).
  4. Inserts everything in ONE transaction (any error = nothing is loaded).
  5. Compares before/after row count and total with the CSV, and checks audit columns.

Usage (from a terminal, or in a notebook cell: import csv_to_wallaby as m; m.main(['--test-connection']); with no arguments it does a DRY RUN, nothing is written):
    python csv_to_wallaby.py                      # dry run of every load
    python csv_to_wallaby.py --run                # real load of every load
    python csv_to_wallaby.py --run --only ORDERS_DAILY_REF
    python csv_to_wallaby.py --list-drivers       # show installed ODBC drivers
    python csv_to_wallaby.py --test-connection    # check login + permissions, then exit

Contains code and settings only. No HPE data, no passwords.
Windows login (Trusted_Connection) is used, same as SSMS.
"""
import argparse
import sys
import urllib.parse

import pandas as pd
import sqlalchemy as sa

# ----------------------------------------------------------------------------
# 1. CONNECTION SETTINGS
# ----------------------------------------------------------------------------
SERVER = "tartarus.americas.hpqcorp.net"
DATABASE = "wallaby"
ODBC_DRIVER = None          # None = pick the newest "ODBC Driver xx for SQL Server"

# ----------------------------------------------------------------------------
# 2. THE LOADS  -  edit the csv path for each new grain, nothing else
# ----------------------------------------------------------------------------
# table      : schema.table in wallaby (must already exist, made in SSMS)
# csv        : path to the file exported from DBeaver
# total_col  : numeric column summed for the before/after check
# rename     : {csv_column: table_column} only where the names differ
# truncate   : True = empty the table first (use for one-off reference loads,
#              NEVER for grain-by-grain appends like the eap tables)
LOADS = [
    dict(name="ORDERS_DAILY_REF",
         table="eap.ORDERS_DAILY_REF",
         csv=r"C:\exports\orders_daily_ref_US_DIRECT.csv",
         total_col="net_amount_usd",
         rename={}, truncate=False),

    dict(name="ORDER_QUOTE_OPTY",
         table="eap.ORDER_QUOTE_OPTY",
         csv=r"C:\exports\order_quote_opty_US_DIRECT.csv",
         total_col="net_amount_usd",
         rename={}, truncate=False),

    dict(name="UNIVERSE_QUOTE_OPTY",
         table="eap.UNIVERSE_QUOTE_OPTY",
         csv=r"C:\exports\universe_quote_opty_US_DIRECT.csv",
         total_col="quote_net_amount",
         rename={}, truncate=False),

    dict(name="MARKET_SHARE_REF",
         table="idc.MARKET_SHARE_REF",
         csv=r"C:\exports\MarketShare.csv",
         total_col="revenue_m",
         rename={}, truncate=True),

    dict(name="BACKLOG_DAILY_REF",
         table="supply_chain.BACKLOG_DAILY_REF",
         csv=r"C:\exports\Backlog_LT_SY.csv",
         total_col="total_orders",
         rename={}, truncate=True),
]

AUDIT_COLS = ["is_active", "is_deleted", "is_indexed",
              "create_date", "update_date", "create_user", "update_user"]
CHUNK = 20_000


# ----------------------------------------------------------------------------
# connection
# ----------------------------------------------------------------------------
def make_engine():
    import pyodbc
    drivers = pyodbc.drivers()
    modern = [d for d in drivers if d.startswith("ODBC Driver") and "SQL Server" in d]
    if ODBC_DRIVER:
        driver = ODBC_DRIVER
    elif modern:
        # highest version number, e.g. "ODBC Driver 18 for SQL Server"
        driver = max(modern, key=lambda d: int("".join(ch for ch in d.split("Driver")[1].split("for")[0] if ch.isdigit()) or 0))
    else:
        sys.exit("Only the old 'SQL Server' ODBC driver is installed (it fails with 'Invalid precision value'). "
                 "Ask IT for 'ODBC Driver 17 or 18 for SQL Server'.\nInstalled drivers: " + ", ".join(drivers))
    print(f"Using ODBC driver: {driver}")
    conn = (f"DRIVER={{{driver}}};SERVER={SERVER};DATABASE={DATABASE};"
            "Trusted_Connection=yes;TrustServerCertificate=yes;")
    url = "mssql+pyodbc:///?odbc_connect=" + urllib.parse.quote_plus(conn)
    return sa.create_engine(url, fast_executemany=True)


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def read_chunks(path):
    # keep_default_na=False matters: country code "NA" (Namibia) must not become NULL.
    # Only truly empty cells become NULL.
    return pd.read_csv(path, chunksize=CHUNK, keep_default_na=False,
                       na_values=[""], low_memory=False, encoding="utf-8-sig")


def bar(done, total, width=30):
    pct = done / total if total else 1
    fill = int(width * pct)
    print(f"  [{'#' * fill}{'.' * (width - fill)}] {pct:6.1%}  {done:,}/{total:,}", end="\r", flush=True)


def split_name(qualified):
    schema, table = qualified.split(".")
    return schema, table


def table_columns(engine, qualified):
    schema, table = split_name(qualified)
    cols = sa.inspect(engine).get_columns(table, schema=schema)
    if not cols:
        sys.exit(f"Table {qualified} not found. Create it in SSMS first.")
    return [c["name"] for c in cols]


def scalar(conn, sql):
    return conn.execute(sa.text(sql)).scalar()


def prepare(chunk, rename, tbl_cols):
    """Rename, drop audit columns, match names to the table's exact spelling."""
    chunk = chunk.rename(columns=rename)
    lower_to_real = {c.lower(): c for c in tbl_cols}
    chunk.columns = [lower_to_real.get(str(c).strip().lower(), c) for c in chunk.columns]
    chunk = chunk.drop(columns=[c for c in chunk.columns if c.lower() in AUDIT_COLS])
    return chunk.astype(object).where(chunk.notna(), None)


# ----------------------------------------------------------------------------
# one load
# ----------------------------------------------------------------------------
def load_one(engine, spec, run):
    name, qt, path = spec["name"], spec["table"], spec["csv"]
    schema, table = split_name(qt)
    print(f"\n=== {name} -> {qt} ===")

    tbl_cols = table_columns(engine, qt)
    data_cols = [c for c in tbl_cols if c.lower() not in AUDIT_COLS]
    missing_audit = [c for c in AUDIT_COLS if c not in [x.lower() for x in tbl_cols]]
    if missing_audit:
        print(f"  WARNING: table has no audit columns {missing_audit}")

    # pass 1: read CSV, find expected rows and total, validate columns
    exp_rows, exp_total, csv_cols = 0, 0.0, None
    for ch in read_chunks(path):
        ch = prepare(ch, spec["rename"], tbl_cols)
        if csv_cols is None:
            csv_cols = list(ch.columns)
            extra = [c for c in csv_cols if c not in data_cols]
            lack = [c for c in data_cols if c not in csv_cols]
            if extra or lack:
                print(f"  COLUMN MISMATCH  in CSV not in table: {extra}  |  in table not in CSV: {lack}")
                print("  Fix with 'rename' in LOADS or re-export. Nothing loaded.")
                return False
        exp_rows += len(ch)
        print(f"  reading CSV... {exp_rows:,} rows", end="\r", flush=True)
        exp_total += pd.to_numeric(ch[spec["total_col"]], errors="coerce").fillna(0).sum()

    with engine.connect() as c:
        before_rows = scalar(c, f"SELECT COUNT(*) FROM {qt}")
        before_total = float(scalar(c, f"SELECT COALESCE(SUM({spec['total_col']}),0) FROM {qt}") or 0)

    print(" " * 50, end="\r")
    print(f"  CSV      : {exp_rows:,} rows, {spec['total_col']} total {exp_total:,.2f}")
    print(f"  Table now: {before_rows:,} rows, total {before_total:,.2f}"
          + ("  (will be TRUNCATED first)" if spec["truncate"] else "  (rows will be appended)"))

    if not run:
        print("  DRY RUN - nothing written. Use --run to load.")
        return True

    # pass 2: load in one transaction
    with engine.begin() as c:
        if spec["truncate"]:
            c.execute(sa.text(f"DELETE FROM {qt}"))   # DELETE not TRUNCATE: no ALTER permission needed
        done = 0
        for ch in read_chunks(path):
            ch = prepare(ch, spec["rename"], tbl_cols)
            ch.to_sql(table, c, schema=schema, if_exists="append", index=False)
            done += len(ch)
            bar(done, exp_rows)
    print()

    # checks
    with engine.connect() as c:
        after_rows = scalar(c, f"SELECT COUNT(*) FROM {qt}")
        after_total = float(scalar(c, f"SELECT COALESCE(SUM({spec['total_col']}),0) FROM {qt}") or 0)
        bad_audit = scalar(c, f"SELECT COUNT(*) FROM {qt} WHERE create_date IS NULL OR create_user IS NULL OR is_active IS NULL")
    base_rows = 0 if spec["truncate"] else before_rows
    base_total = 0.0 if spec["truncate"] else before_total
    ok_rows = (after_rows - base_rows) == exp_rows
    ok_total = abs((after_total - base_total) - exp_total) < 0.05
    print(f"  Rows added : {after_rows - base_rows:,} (expected {exp_rows:,})  {'OK' if ok_rows else 'MISMATCH'}")
    print(f"  Total added: {after_total - base_total:,.2f} (expected {exp_total:,.2f})  {'OK' if ok_total else 'MISMATCH'}")
    print(f"  Audit cols missing: {bad_audit}  {'OK' if bad_audit == 0 else 'CHECK'}")
    return ok_rows and ok_total and bad_audit == 0


def test_connection(engine):
    """Confirms login works and shows what you are allowed to do on each target table."""
    with engine.connect() as c:
        row = c.execute(sa.text("SELECT @@SERVERNAME, DB_NAME(), SUSER_SNAME()")).one()
        print(f"Connected OK\n  server  : {row[0]}\n  database: {row[1]}\n  login   : {row[2]}")
        print("\nPermissions on target tables (1 = yes):")
        print(f"  {'table':40} SELECT INSERT DELETE")
        for l in LOADS:
            qt = l["table"]
            try:
                p = [scalar(c, f"SELECT HAS_PERMS_BY_NAME('{qt}','OBJECT','{x}')") for x in ("SELECT", "INSERT", "DELETE")]
                exists = "" if p[0] is not None else "  <- table not found"
                print(f"  {qt:40} {p[0]!s:6} {p[1]!s:6} {p[2]!s:6}{exists}")
            except Exception as e:
                print(f"  {qt:40} error: {e}")


# ----------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true", help="really load (default is dry run)")
    ap.add_argument("--only", help="load name to run, e.g. ORDERS_DAILY_REF")
    ap.add_argument("--list-drivers", action="store_true")
    ap.add_argument("--test-connection", action="store_true", help="check login and table permissions, then exit")
    a, _ = ap.parse_known_args(argv)   # tolerates Jupyter's extra --f=... argument

    if a.list_drivers:
        import pyodbc
        print("\n".join(pyodbc.drivers()))
        return

    engine = make_engine()
    if a.test_connection:
        try:
            test_connection(engine)
        except Exception as e:
            sys.exit(f"Connection FAILED: {e}")
        return
    todo = [l for l in LOADS if not a.only or l["name"].lower() == a.only.lower()]
    if not todo:
        sys.exit(f"No load named {a.only}")
    results = {l["name"]: load_one(engine, l, a.run) for l in todo}
    print("\nSummary:", {k: ("OK" if v else "FAILED") for k, v in results.items()})


if __name__ == "__main__":
    main()
