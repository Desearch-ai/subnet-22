//! Tasks each miner claimed per five minutes and how those claims ended (completed, handed back or let expire), counted from the round log.

use std::collections::BTreeMap;

use anyhow::Result;
use rusqlite::types::Value as Sql;
use rusqlite::{params, params_from_iter, Connection, OptionalExtension};

use crate::db::real;

pub const BUCKET_S: i64 = 300;
/// A week and a day, so a week's view always has whole buckets.
const KEPT_S: i64 = 8 * 24 * 3600;
const MARK: &str = "claim_buckets";
pub const COUNTS: [&str; 4] = ["claimed", "completed", "handed_back", "expired"];

pub type Counts = [i64; 4];

pub fn create(conn: &Connection) -> Result<()> {
    conn.execute_batch(
        "
        CREATE TABLE IF NOT EXISTS claim_buckets (
            miner       TEXT NOT NULL,
            kind        TEXT NOT NULL,
            at          INTEGER NOT NULL,
            claimed     INTEGER NOT NULL DEFAULT 0,
            completed   INTEGER NOT NULL DEFAULT 0,
            handed_back INTEGER NOT NULL DEFAULT 0,
            expired     INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (miner, kind, at)
        ) WITHOUT ROWID;
        CREATE INDEX IF NOT EXISTS claim_buckets_at ON claim_buckets (at);
        ",
    )?;
    Ok(())
}

fn last_entry(conn: &Connection) -> Result<i64> {
    Ok(conn.query_row("SELECT COALESCE(MAX(id), 0) FROM entries", [], |row| row.get(0))?)
}

/// The first entry served at or after `at`, searched by id: the log has no time index, and ids rise with time.
fn first_entry_since(conn: &Connection, at: f64) -> Result<i64> {
    let last = last_entry(conn)?;
    let (mut low, mut high) = (1, last + 1);
    while low < high {
        let middle = low + (high - low) / 2;
        let served: Option<f64> = conn.query_row("SELECT served_at FROM entries WHERE id >= ? ORDER BY id LIMIT 1", [middle], |row| real(row, 0)).optional()?;
        if served.is_some_and(|served| served < at) {
            low = middle + 1;
        } else {
            high = middle;
        }
    }
    let first: Option<i64> = conn.query_row("SELECT id FROM entries WHERE id >= ? ORDER BY id LIMIT 1", [low], |row| row.get(0)).optional()?;
    Ok(first.unwrap_or(last + 1))
}

/// The last entry counted; at first, the last one before the kept window.
fn counted_through(conn: &Connection, now: f64) -> Result<i64> {
    if let Some(mark) = conn.query_row("SELECT mark FROM retention WHERE name = ?", [MARK], |row| real(row, 0)).optional()? {
        return Ok(mark as i64);
    }
    let start = first_entry_since(conn, now - KEPT_S as f64)? - 1;
    conn.execute("INSERT INTO retention VALUES (?, ?)", params![MARK, start as f64])?;
    Ok(start)
}

/// Counts the next `span` log entries into the buckets, in id order, and returns how many it went past.
pub fn roll_up(conn: &Connection, span: i64, now: f64) -> Result<i64> {
    let counted = counted_through(conn, now)?;
    let through = last_entry(conn)?.min(counted + span);
    if through <= counted {
        return Ok(0);
    }
    // An end counts in the bucket of its claim; one whose claim is no longer in the log, in its own.
    let mut statement = conn.prepare(
        "SELECT e.hotkey, COALESCE(r.kind, 'crawl'),
         CAST(COALESCE(CASE WHEN e.outcome = 'issued' THEN e.served_at ELSE
             (SELECT c.served_at FROM entries c WHERE c.task_id = e.task_id AND c.hotkey = e.hotkey AND c.outcome = 'issued' AND c.id < e.id
              ORDER BY c.id DESC LIMIT 1) END, e.served_at) / ? AS INTEGER) * ?,
         e.outcome, e.cause
         FROM entries e LEFT JOIN rounds r ON r.round_id = e.round_id
         WHERE e.id > ? AND e.id <= ? AND e.outcome IN ('issued', 'completed', 'reclaimed')",
    )?;
    let rows = statement.query_map(params![BUCKET_S, BUCKET_S, counted, through], |row| {
        Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?, row.get::<_, i64>(2)?, row.get::<_, String>(3)?, row.get::<_, Option<String>>(4)?))
    })?;
    let mut totals: BTreeMap<(String, String, i64), Counts> = BTreeMap::new();
    for row in rows {
        let (miner, kind, at, outcome, cause) = row?;
        let slot = match (outcome.as_str(), cause.as_deref()) {
            ("issued", _) => 0,
            ("completed", _) => 1,
            ("reclaimed", Some("abandoned")) => 2,
            ("reclaimed", Some("expired")) => 3,
            _ => continue,
        };
        totals.entry((miner, kind, at)).or_default()[slot] += 1;
    }
    for ((miner, kind, at), [claimed, completed, handed_back, expired]) in totals {
        conn.execute(
            "INSERT INTO claim_buckets VALUES (?, ?, ?, ?, ?, ?, ?)
             ON CONFLICT (miner, kind, at) DO UPDATE SET claimed = claimed + excluded.claimed, completed = completed + excluded.completed,
             handed_back = handed_back + excluded.handed_back, expired = expired + excluded.expired",
            params![miner, kind, at, claimed, completed, handed_back, expired],
        )?;
    }
    conn.execute("UPDATE retention SET mark = ? WHERE name = ?", params![through as f64, MARK])?;
    Ok(through - counted)
}

pub fn prune(conn: &Connection, now: f64) -> Result<()> {
    conn.execute("DELETE FROM claim_buckets WHERE at < ?", [now as i64 - KEPT_S])?;
    Ok(())
}

fn counts(row: &rusqlite::Row, from: usize) -> rusqlite::Result<Counts> {
    Ok([row.get(from)?, row.get(from + 1)?, row.get(from + 2)?, row.get(from + 3)?])
}

/// Each miner's claims from `since` to `until` and how they ended.
pub fn by_miner(conn: &Connection, kind: &str, since: i64, until: i64, miner: Option<&str>) -> Result<BTreeMap<String, Counts>> {
    let sql = format!(
        "SELECT miner, SUM(claimed), SUM(completed), SUM(handed_back), SUM(expired) FROM claim_buckets WHERE at >= ? AND at < ? AND kind = ?{} GROUP BY miner",
        if miner.is_some() { " AND miner = ?" } else { "" }
    );
    let mut args = vec![Sql::Integer(since), Sql::Integer(until), Sql::Text(kind.into())];
    args.extend(miner.map(|m| Sql::Text(m.into())));
    let mut statement = conn.prepare(&sql)?;
    let rows = statement.query_map(params_from_iter(args), |row| Ok((row.get::<_, String>(0)?, counts(row, 1)?)))?;
    Ok(rows.collect::<rusqlite::Result<_>>()?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::roundlog::{self, Receipt};

    fn logged(times: &[(f64, &'static str, Option<&str>, Option<&str>)]) -> Connection {
        let conn = Connection::open_in_memory().unwrap();
        roundlog::create(&conn).unwrap();
        crate::roundstore::create(&conn).unwrap();
        crate::validations::create(&conn).unwrap();
        create(&conn).unwrap();
        for (at, outcome, cause, task) in times {
            let receipt = Receipt {
                round_id: "r".into(),
                hotkey: "m".into(),
                outcome,
                cause: cause.map(Into::into),
                task_id: task.map(Into::into),
                ..Receipt::default()
            };
            roundlog::record(&conn, &receipt, "sig", *at).unwrap();
        }
        conn
    }

    #[test]
    fn the_first_entry_of_a_time_is_found_without_a_time_index() {
        let conn = logged(&(0..11).map(|n| (100.0 + n as f64, "issued", None, None)).collect::<Vec<_>>());
        assert_eq!(first_entry_since(&conn, 105.0).unwrap(), 6);
        assert_eq!(first_entry_since(&conn, 0.0).unwrap(), 1);
        assert_eq!(first_entry_since(&conn, 1000.0).unwrap(), 12, "past the last entry");
        conn.execute("DELETE FROM entries WHERE id <= 8", []).unwrap();
        assert_eq!(first_entry_since(&conn, 0.0).unwrap(), 9, "a log that starts late starts at its first entry");
    }

    #[test]
    fn each_claim_is_counted_with_its_end_in_the_bucket_it_was_claimed_in() {
        let now = 1_800_000_000.0;
        let next = now + BUCKET_S as f64;
        let old = now - KEPT_S as f64 - 1.0;
        let conn = logged(&[
            (old, "issued", None, Some("x")),
            (now, "issued", None, Some("a")),
            (now, "issued", None, Some("b")),
            (now + 1.0, "issued", None, Some("c")),
            (next, "completed", None, Some("a")),
            (next, "reclaimed", Some("abandoned"), Some("b")),
            (next, "reclaimed", Some("expired"), Some("c")),
            (next, "reclaimed", Some("restart"), Some("x")),
            (next, "completed", None, Some("x")),
            (next, "refused", None, None),
        ]);
        assert_eq!(roll_up(&conn, 3, now).unwrap(), 3);
        assert_eq!(roll_up(&conn, 100, now).unwrap(), 6);
        assert_eq!(roll_up(&conn, 100, now).unwrap(), 0);
        let bucket = now as i64;
        assert_eq!(by_miner(&conn, "crawl", bucket, bucket + BUCKET_S, None).unwrap()["m"], [3, 1, 1, 1]);
        assert!(by_miner(&conn, "crawl", bucket + BUCKET_S, i64::MAX, None).unwrap().is_empty(), "every end went to its claim's bucket");
        let before = old as i64 / BUCKET_S * BUCKET_S;
        assert_eq!(
            by_miner(&conn, "crawl", before, before + BUCKET_S, Some("m")).unwrap()["m"],
            [0, 1, 0, 0],
            "a claim from before the kept window is not counted, its end is"
        );
        assert!(by_miner(&conn, "crawl", bucket, bucket + BUCKET_S, Some("other")).unwrap().is_empty());
        prune(&conn, now + KEPT_S as f64 + 2.0 * BUCKET_S as f64).unwrap();
        assert!(by_miner(&conn, "crawl", 0, i64::MAX, None).unwrap().is_empty());
    }
}
