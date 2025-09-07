import sqlite3
import shutil
import os

OLD_DB = "faq.db"          # your existing db (possibly unsupported/corrupted)
NEW_DB = "faq_new.db"      # fresh migrated db


def migrate_data():
    if not os.path.exists(OLD_DB):
        print(f"❌ Database '{OLD_DB}' not found in the folder.")
        return

    # Backup the old db
    shutil.copy(OLD_DB, f"{OLD_DB}.backup")
    print(f"✅ Backup created: {OLD_DB}.backup")

    # Connect to old and new DB
    old_conn = sqlite3.connect(OLD_DB)
    new_conn = sqlite3.connect(NEW_DB)

    old_cursor = old_conn.cursor()
    new_cursor = new_conn.cursor()

    try:
        # Create new schema in NEW_DB
        new_cursor.execute("""
        CREATE TABLE IF NOT EXISTS faqs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            question TEXT NOT NULL,
            answer TEXT NOT NULL
        )
        """)

        # Try reading from old db
        old_cursor.execute("SELECT question, answer FROM faqs")
        rows = old_cursor.fetchall()

        if not rows:
            print("⚠️ No records found in old database.")
        else:
            new_cursor.executemany(
                "INSERT INTO faqs (question, answer) VALUES (?, ?)", rows
            )
            new_conn.commit()
            print(f"✅ Migrated {len(rows)} rows → {NEW_DB}")

    except sqlite3.Error as e:
        print("❌ SQLite error while migrating:", e)
    finally:
        old_conn.close()
        new_conn.close()


if __name__ == "__main__":
    migrate_data()
