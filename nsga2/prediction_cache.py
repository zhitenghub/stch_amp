from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Iterable, Mapping


class PredictionCache:
    """Small persistent cache keyed by evaluator version and peptide sequence.

    External predictors are substantially slower than sequence mutation.  A
    SQLite cache prevents unchanged parents and archived Pareto candidates from
    being evaluated again in later generations or outer cycles.
    """

    def __init__(self, path: str | Path | None) -> None:
        self.path = None if path is None else Path(path)
        self.connection: sqlite3.Connection | None = None
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.connection = sqlite3.connect(self.path)
            self.connection.execute(
                """
                CREATE TABLE IF NOT EXISTS predictions (
                    evaluator_key TEXT NOT NULL,
                    sequence TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    PRIMARY KEY (evaluator_key, sequence)
                )
                """
            )
            self.connection.commit()

    def get_many(
        self, evaluator_key: str, sequences: Iterable[str]
    ) -> dict[str, dict[str, object]]:
        values = list(dict.fromkeys(str(sequence) for sequence in sequences))
        if not values or self.connection is None:
            return {}
        result: dict[str, dict[str, object]] = {}
        chunk_size = 800
        for start in range(0, len(values), chunk_size):
            chunk = values[start : start + chunk_size]
            placeholders = ",".join("?" for _ in chunk)
            rows = self.connection.execute(
                f"SELECT sequence, payload FROM predictions "
                f"WHERE evaluator_key = ? AND sequence IN ({placeholders})",
                [evaluator_key, *chunk],
            )
            for sequence, payload in rows:
                result[str(sequence)] = json.loads(str(payload))
        return result

    def set_many(
        self,
        evaluator_key: str,
        records: Mapping[str, Mapping[str, object]],
    ) -> None:
        if not records or self.connection is None:
            return
        rows = [
            (
                evaluator_key,
                str(sequence),
                json.dumps(payload, sort_keys=True, separators=(",", ":")),
            )
            for sequence, payload in records.items()
        ]
        with self.connection:
            self.connection.executemany(
                "INSERT OR REPLACE INTO predictions "
                "(evaluator_key, sequence, payload) VALUES (?, ?, ?)",
                rows,
            )

    def close(self) -> None:
        if self.connection is not None:
            self.connection.close()
            self.connection = None

    def __enter__(self) -> "PredictionCache":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()


__all__ = ["PredictionCache"]
