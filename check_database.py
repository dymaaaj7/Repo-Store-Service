#!/usr/bin/env python3
"""Check database state and show sample entries"""

import sqlite3
import json


def main():
    conn = sqlite3.connect("repo_store.db")
    cursor = conn.cursor()

    cursor.execute('SELECT name FROM sqlite_master WHERE type="table"')
    tables = cursor.fetchall()

    print("=" * 80)
    print("DATABASE STATE")
    print("=" * 80)
    print(f"\nTables: {[t[0] for t in tables]}\n")

    for table_name in [t[0] for t in tables]:
        cursor.execute(f"SELECT COUNT(*) FROM {table_name}")
        count = cursor.fetchone()[0]
        print(f"{table_name}: {count} rows")

    # Show sample from metadata table if it exists
    if "metadata" in [t[0] for t in tables]:
        cursor.execute("SELECT * FROM metadata LIMIT 2")
        rows = cursor.fetchall()
        if rows:
            print("\n" + "=" * 80)
            print("SAMPLE METADATA ENTRIES")
            print("=" * 80)
            for i, row in enumerate(rows, 1):
                print(f"\nEntry {i}:")
                print(f"  Name: {row[1]}")
                print(f"  Type: {row[2]}")
                print(f"  File: {row[3]}")
                print(f"  Lines: {row[4]}-{row[5]}")
                desc = row[6] if row[6] else "N/A"
                print(
                    f"  Description: {desc[:200]}..."
                    if len(desc) > 200
                    else f"  Description: {desc}"
                )

    conn.close()


if __name__ == "__main__":
    main()
