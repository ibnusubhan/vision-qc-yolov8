import os
import psycopg2
from psycopg2.extras import RealDictCursor
from werkzeug.security import generate_password_hash

DB_CONFIG = {
    "host": os.environ.get("PGHOST", "127.0.0.1"),
    "port": int(os.environ.get("PGPORT", "5432")),
    "dbname": os.environ.get("PGDATABASE", "db_vision_qc"),
    "user": os.environ.get("PGUSER", "postgres"),
    "password": os.environ.get("PGPASSWORD", "sangwan2026"),
}


def get_conn():
    return psycopg2.connect(**DB_CONFIG, cursor_factory=RealDictCursor)


def init_db():
    conn = get_conn()
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id SERIAL PRIMARY KEY,
            username VARCHAR(50) UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            role VARCHAR(20) NOT NULL CHECK (role IN ('admin', 'operator')),
            is_active BOOLEAN NOT NULL DEFAULT TRUE,
            created_at TIMESTAMP NOT NULL DEFAULT NOW()
        );
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS settings (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            min_accuracy NUMERIC(5,2) NOT NULL DEFAULT 85.0,
            auto_delay_sec INTEGER NOT NULL DEFAULT 3,
            roi_x1 INTEGER NOT NULL DEFAULT 200,
            roi_y1 INTEGER NOT NULL DEFAULT 120,
            roi_x2 INTEGER NOT NULL DEFAULT 1080,
            roi_y2 INTEGER NOT NULL DEFAULT 600,
            updated_at TIMESTAMP NOT NULL DEFAULT NOW()
        );
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS master_items (
            id SERIAL PRIMARY KEY,
            filename VARCHAR(255) NOT NULL,
            kode_barang VARCHAR(100) NOT NULL DEFAULT '',
            nama_barang VARCHAR(255) NOT NULL DEFAULT '',
            supplier VARCHAR(255) DEFAULT '',
            remark TEXT DEFAULT '',
            is_active BOOLEAN NOT NULL DEFAULT TRUE,
            created_at TIMESTAMP NOT NULL DEFAULT NOW()
        );
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS inspection_logs (
            id SERIAL PRIMARY KEY,
            operator_name VARCHAR(50) NOT NULL,
            kode_barang VARCHAR(100) DEFAULT '',
            nama_barang VARCHAR(255) DEFAULT '',
            status VARCHAR(5) NOT NULL CHECK (status IN ('OK', 'NG')),
            score NUMERIC(5,2) NOT NULL,
            image_path TEXT NOT NULL,
            created_at TIMESTAMP NOT NULL DEFAULT NOW()
        );
    """)

    # Pastikan kolom baru ada jika tabel inspection_logs lama sudah terbuat
    cur.execute("ALTER TABLE inspection_logs ADD COLUMN IF NOT EXISTS kode_barang VARCHAR(100) DEFAULT '';")
    cur.execute("ALTER TABLE inspection_logs ADD COLUMN IF NOT EXISTS nama_barang VARCHAR(255) DEFAULT '';")

    cur.execute("""
        INSERT INTO settings (id, min_accuracy, auto_delay_sec, roi_x1, roi_y1, roi_x2, roi_y2)
        VALUES (1, 85.0, 3, 200, 120, 1080, 600)
        ON CONFLICT (id) DO NOTHING;
    """)

    for uname, pwd, role in [
        ("admin", "admin123", "admin"),
        ("operator1", "operator123", "operator"),
    ]:
        cur.execute("SELECT COUNT(*) AS cnt FROM users WHERE username = %s;", (uname,))
        if cur.fetchone()["cnt"] == 0:
            cur.execute(
                "INSERT INTO users (username, password_hash, role) VALUES (%s, %s, %s);",
                (uname, generate_password_hash(pwd), role),
            )

    conn.commit()
    cur.close()
    conn.close()


if __name__ == "__main__":
    init_db()
    print("Database PostgreSQL db_vision_qc siap!")
