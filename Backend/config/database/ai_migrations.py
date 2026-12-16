"""Apply the reviewable AI logging SQL files on demand.

These files were applied once and no longer run when the app starts. Run this
module by hand only when the AI logging tables must be created or repaired:

    python -m config.database.ai_migrations   (from the Backend folder)

The migration files are intentionally idempotent. MySQL/TiDB commits DDL
implicitly; each statement is executed separately and each migration is
committed before the next begins.
"""

from pathlib import Path

from config.database import get_db_connection


PROJECT_ROOT = Path(__file__).resolve().parents[3]
MIGRATION_FILES = (
    "001_schema.sql",
    "002_backfill.sql",
    "003_seed.sql",
    "004_prediction_items.sql",
    "005_model_class_accuracies.sql",
)


def _statements(sql: str):
    """Split ordinary MySQL statements on semicolons outside strings/comments."""
    statement = []
    quote = None
    index = 0
    length = len(sql)

    while index < length:
        char = sql[index]
        next_char = sql[index + 1] if index + 1 < length else ""

        if quote:
            statement.append(char)
            if char == "\\" and index + 1 < length:
                index += 1
                statement.append(sql[index])
            elif char == quote:
                if next_char == quote:
                    index += 1
                    statement.append(sql[index])
                else:
                    quote = None
        elif char in ("'", '"', "`"):
            quote = char
            statement.append(char)
        elif char == "#":
            while index < length and sql[index] not in "\r\n":
                index += 1
            continue
        elif char == "-" and next_char == "-" and (
            index + 2 == length or sql[index + 2].isspace()
        ):
            while index < length and sql[index] not in "\r\n":
                index += 1
            continue
        elif char == "/" and next_char == "*":
            index += 2
            while index + 1 < length and sql[index:index + 2] != "*/":
                index += 1
            index += 2
            continue
        elif char == ";":
            text = "".join(statement).strip()
            if text:
                yield text
            statement = []
        else:
            statement.append(char)

        index += 1

    text = "".join(statement).strip()
    if text:
        yield text


def _execute_script(cursor, sql: str) -> None:
    for statement in _statements(sql):
        cursor.execute(statement)
        if cursor.with_rows:
            cursor.fetchall()
        while cursor.nextset():
            if cursor.with_rows:
                cursor.fetchall()


def run_ai_logging_migrations() -> None:
    """Apply/recheck schema, backfill, and seeds in the documented order."""
    connection = None
    cursor = None
    try:
        connection = get_db_connection()
        cursor = connection.cursor()
        for filename in MIGRATION_FILES:
            path = PROJECT_ROOT / "db" / "migrations" / filename
            sql = path.read_text(encoding="utf-8")
            _execute_script(cursor, sql)
            connection.commit()
            print(f"[AI Logs] Applied/rechecked {filename}")
    except Exception:
        if connection is not None:
            connection.rollback()
        raise
    finally:
        if cursor is not None:
            cursor.close()
        if connection is not None:
            connection.close()


if __name__ == "__main__":
    run_ai_logging_migrations()
