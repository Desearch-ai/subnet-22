//! Brings the current state up to the change log a cycle at a time: deltas per shard, merges, then the manifests.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::UNIX_EPOCH;

use anyhow::{anyhow, Context, Result};
use bytes::Bytes;
use desearch::feeds::{Feed, BULK, CHANGES};
use desearch::r2::{self, Bucket};
use serde::{Deserialize, Serialize};
use tokio::runtime::Handle;

use crate::current::{self, shard_dir, shard_of, ChangeRow, FileRef, Manifest, PageRow, Retired, Withdrawals, BULK_ORDER, SHARDS};

/// Objects in a bucket or a folder, as the compactor reads and writes them.
pub trait Store: Send + Sync {
    fn get(&self, key: &str) -> Result<Option<Bytes>>;
    fn put(&self, key: &str, body: Bytes) -> Result<()>;
    fn delete(&self, key: &str) -> Result<()>;
    /// When the object was last written, in seconds since the epoch; None when it does not exist.
    fn modified(&self, key: &str) -> Result<Option<f64>>;
}

pub struct LocalStore {
    pub root: PathBuf,
}

impl Store for LocalStore {
    fn get(&self, key: &str) -> Result<Option<Bytes>> {
        match std::fs::read(self.root.join(key)) {
            Ok(body) => Ok(Some(Bytes::from(body))),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(error).with_context(|| format!("reading {key}")),
        }
    }

    fn put(&self, key: &str, body: Bytes) -> Result<()> {
        let path = self.root.join(key);
        std::fs::create_dir_all(path.parent().expect("a key has a folder"))?;
        let partial = path.with_extension("partial");
        std::fs::write(&partial, body)?;
        Ok(std::fs::rename(partial, path)?)
    }

    fn delete(&self, key: &str) -> Result<()> {
        match std::fs::remove_file(self.root.join(key)) {
            Err(error) if error.kind() != std::io::ErrorKind::NotFound => Err(error.into()),
            _ => Ok(()),
        }
    }

    fn modified(&self, key: &str) -> Result<Option<f64>> {
        match std::fs::metadata(self.root.join(key)) {
            Ok(meta) => Ok(Some(meta.modified()?.duration_since(UNIX_EPOCH)?.as_secs_f64())),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(error.into()),
        }
    }
}

pub struct R2Store {
    pub bucket: Bucket,
    pub handle: Handle,
}

/// The current state under `prefix` in one store and everything else, the change log and snapshots, in another.
pub struct Split {
    pub prefix: String,
    pub current: Box<dyn Store>,
    pub log: Box<dyn Store>,
}

impl Split {
    fn holding(&self, key: &str) -> &dyn Store {
        if key.starts_with(&self.prefix) {
            self.current.as_ref()
        } else {
            self.log.as_ref()
        }
    }
}

impl Store for Split {
    fn get(&self, key: &str) -> Result<Option<Bytes>> {
        self.holding(key).get(key)
    }

    fn put(&self, key: &str, body: Bytes) -> Result<()> {
        self.holding(key).put(key, body)
    }

    fn delete(&self, key: &str) -> Result<()> {
        self.holding(key).delete(key)
    }

    fn modified(&self, key: &str) -> Result<Option<f64>> {
        self.holding(key).modified(key)
    }
}

const PART_BYTES: usize = 32 << 20;

impl Store for R2Store {
    fn get(&self, key: &str) -> Result<Option<Bytes>> {
        match self.handle.block_on(self.bucket.get(key)) {
            Ok(body) => Ok(Some(body)),
            Err(r2::Error::Missing) => Ok(None),
            Err(error) => Err(anyhow!("reading {key}: {error}")),
        }
    }

    fn put(&self, key: &str, body: Bytes) -> Result<()> {
        let kind = if key.ends_with(".json") { r2::JSON } else { "application/vnd.apache.parquet" };
        let put = if body.len() > PART_BYTES {
            self.handle.block_on(self.bucket.put_in_parts(key, body, kind, PART_BYTES, 4))
        } else {
            self.handle.block_on(self.bucket.put(key, body, kind, None))
        };
        put.map_err(|error| anyhow!("writing {key}: {error}"))
    }

    fn delete(&self, key: &str) -> Result<()> {
        self.handle.block_on(self.bucket.delete(key)).map_err(|error| anyhow!("deleting {key}: {error}"))
    }

    fn modified(&self, key: &str) -> Result<Option<f64>> {
        let head = self.handle.block_on(self.bucket.head(key)).map_err(|error| anyhow!("reading {key}: {error}"))?;
        Ok(head.and_then(|head| head.modified).map(|at| at as f64))
    }
}

pub struct Settings {
    /// Where the shards live, e.g. `current/`.
    pub prefix: String,
    /// Local room for rows waiting to be sorted into their shard.
    pub work: PathBuf,
    pub files_per_cycle: i64,
    /// Bulk feed files read a cycle at most, after the change log's, so a bulk run is folded without holding up crawled pages.
    pub bulk_files_per_cycle: i64,
    /// Once caught up, a cycle starts this long after the last one, so each delta holds a while of the log.
    pub every_s: f64,
    /// A shard's base is rewritten once its deltas hold this share of it.
    pub merge_ratio: f64,
    /// Deltas of one size combined into one of the next size, so a reader opens few files and a base is not rewritten for them.
    pub fanout: usize,
    /// Base rewrites per cycle; with no combine budget, combinings share it.
    pub merges_per_cycle: usize,
    /// Combinings per cycle, run before base rewrites so these never crowd them out; 0 leaves them the slots base rewrites leave.
    pub combines_per_cycle: usize,
    /// The oldest change file not read yet is warned about once it is this old.
    pub lag_warn_s: f64,
    /// Replaced files stay this long, so a reader mid-read is not cut off.
    pub retire_after_s: f64,
    /// Rows held in memory before they are written to the shard's spill files.
    pub spill_bytes: usize,
    /// Change files read and deltas written at once, and a merge's files fetched and retired files deleted at once.
    pub threads: usize,
    /// Shards merged at once; each holds every file it merges and the file it writes in memory.
    pub merge_threads: usize,
    /// A number still unwritten this long after a later one was written was never going to be, and is skipped.
    pub hole_wait_s: f64,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            prefix: "current/".into(),
            work: PathBuf::from("compactor-work"),
            files_per_cycle: 300,
            bulk_files_per_cycle: 30,
            merge_ratio: 1.0,
            every_s: 900.0,
            fanout: 12,
            merges_per_cycle: 64,
            combines_per_cycle: 0,
            lag_warn_s: 5.0 * 86_400.0,
            retire_after_s: 86_400.0,
            spill_bytes: 1 << 30,
            threads: 8,
            merge_threads: 1,
            hole_wait_s: 600.0,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Report {
    pub from: i64,
    pub through: i64,
    pub rows: u64,
    pub withdrawn: u64,
    pub deltas: usize,
    pub merged: usize,
    pub combined: usize,
    pub deleted: usize,
    /// Retired files whose delete failed, kept in their manifest to try again.
    pub delete_failed: usize,
    /// Rewrites that failed, each naming its shard; those shards stay as they were.
    pub failed: Vec<String>,
    /// Numbers never written, passed over.
    pub skipped: Vec<i64>,
    /// Runs of change files that expired before they were read, first and last number.
    pub expired: Vec<(i64, i64)>,
    /// The cycle stopped at a number not written yet.
    pub waiting: bool,
    pub lag: Lag,
    pub bulk_from: i64,
    pub bulk_through: i64,
    pub bulk_rows: u64,
    pub bulk_skipped: Vec<i64>,
    /// The bulk read stopped at a number not written yet.
    pub bulk_waiting: bool,
}

impl Report {
    /// Moves past change files `first` to `last`, which expired unread.
    fn pass_expired(&mut self, first: i64, last: i64) {
        match self.expired.last_mut() {
            Some(run) if run.1 + 1 == first => run.1 = last,
            _ => self.expired.push((first, last)),
        }
        self.through = last;
    }
}

/// How far behind the change log the cycle left the current state.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum Lag {
    /// Every change file numbered when the cycle started is read.
    #[default]
    CaughtUp,
    /// Seconds since the oldest change file not read yet was written.
    Behind(f64),
    /// Behind by an amount that could not be read, and why.
    Unknown(String),
}

/// Tasks taken back; their rows count as removals until every shard's base is rewritten past the last row of theirs read.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Withdrawn {
    pub tasks: BTreeMap<String, Withdrawal>,
}

impl Withdrawn {
    pub fn by_task(&self) -> Withdrawals {
        self.tasks.iter().map(|(task_id, taken)| (task_id.clone(), taken.seq)).collect()
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Withdrawal {
    /// The change file that took the task back.
    pub seq: i64,
    /// The last change file read with a row of the task: a publisher racing the take-back may log one after it.
    pub last: i64,
}

pub fn manifest_key(prefix: &str, shard: usize) -> String {
    format!("{prefix}{}/manifest.json", shard_dir(shard))
}

pub fn withdrawn_key(prefix: &str) -> String {
    format!("{prefix}withdrawn.json")
}

fn file_key(prefix: &str, shard: usize, kind: &str, through: i64, through_bulk: i64) -> String {
    match through_bulk {
        0 => format!("{prefix}{}/{kind}-{through:012}.parquet", shard_dir(shard)),
        bulk => format!("{prefix}{}/{kind}-{through:012}-b{bulk:012}.parquet", shard_dir(shard)),
    }
}

/// Runs `work` on every item across `threads` threads, keeping the results in item order.
pub(crate) fn each<T: Sync, R: Send>(items: &[T], threads: usize, work: impl Fn(&T) -> Result<R> + Sync) -> Result<Vec<R>> {
    let next = AtomicUsize::new(0);
    let done = Mutex::new(Vec::with_capacity(items.len()));
    std::thread::scope(|scope| {
        for _ in 0..threads.clamp(1, items.len().max(1)) {
            scope.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(item) = items.get(i) else { return };
                let result = work(item);
                done.lock().unwrap().push((i, result));
            });
        }
    });
    let mut done = done.into_inner().unwrap();
    done.sort_by_key(|(i, _)| *i);
    done.into_iter().map(|(_, result)| result).collect()
}

pub fn load_manifests(store: &dyn Store, prefix: &str, threads: usize) -> Result<Vec<Manifest>> {
    let shards: Vec<usize> = (0..SHARDS).collect();
    each(&shards, threads, |&shard| {
        let raw = store.get(&manifest_key(prefix, shard))?.ok_or_else(|| anyhow!("shard {shard} has no manifest; build or start the current state first"))?;
        Ok(serde_json::from_slice(&raw)?)
    })
}

pub fn load_withdrawn(store: &dyn Store, prefix: &str) -> Result<Withdrawn> {
    Ok(store.get(&withdrawn_key(prefix))?.map(|raw| serde_json::from_slice(&raw)).transpose()?.unwrap_or_default())
}

/// Empty shards that start following the change log after `through_seq`.
pub fn start_empty(store: &dyn Store, prefix: &str, through_seq: i64, threads: usize) -> Result<()> {
    let shards: Vec<usize> = (0..SHARDS).collect();
    each(&shards, threads, |&shard| -> Result<()> {
        if store.get(&manifest_key(prefix, shard))?.is_none() {
            let manifest = Manifest { shard, through_seq, merged_through: through_seq, ..Manifest::default() };
            store.put(&manifest_key(prefix, shard), Bytes::from(serde_json::to_vec(&manifest)?))?;
        }
        Ok(())
    })?;
    Ok(())
}

/// What the change files `seqs` say about one page key, in log order: each version and each removal.
pub fn history(store: &dyn Store, key: &str, seqs: &[i64], threads: usize) -> Result<Vec<String>> {
    let found = each(seqs, threads, |&seq| -> Result<Vec<String>> {
        let Some(file_key) = change_key(store, seq)? else { return Ok(Vec::new()) };
        let file = store.get(&file_key)?.ok_or_else(|| anyhow!("change file {seq} is missing"))?;
        Ok(current::decode_changes(file, seq)?
            .into_iter()
            .filter_map(|row| match row {
                ChangeRow::Page(page) if page.key == key => Some(format!("{seq}: page fetched {} task {}", page.record.fetched_at, page.record.task_id)),
                ChangeRow::Removed(removed) if removed == key => Some(format!("{seq}: removed")),
                _ => None,
            })
            .collect())
    })?;
    Ok(found.into_iter().flatten().collect())
}

/// Of these pages absent from the current state, the ones whose last logged event after `(key, seq)` is a removal.
fn removed_later(store: &dyn Store, prefix: &str, absent: &[(String, i64)], threads: usize) -> Result<HashSet<String>> {
    let Some(from) = absent.iter().map(|(_, seq)| seq + 1).min() else { return Ok(HashSet::new()) };
    let mut through = i64::MAX;
    for (key, _) in absent {
        let shard = shard_of(key).ok_or_else(|| anyhow!("{key} is not a page key"))?;
        let raw = store.get(&manifest_key(prefix, shard))?.ok_or_else(|| anyhow!("shard {shard} has no manifest"))?;
        through = through.min(serde_json::from_slice::<Manifest>(&raw)?.through_seq);
    }
    let logged: HashMap<&str, i64> = absent.iter().map(|(key, seq)| (key.as_str(), *seq)).collect();
    let seqs: Vec<i64> = (from..=through).collect();
    let events = each(&seqs, threads, |&seq| -> Result<Vec<(String, bool)>> {
        let Some(file_key) = change_key(store, seq)? else { return Ok(Vec::new()) };
        let file = store.get(&file_key)?.ok_or_else(|| anyhow!("change file {seq} is missing"))?;
        let after = |key: &str| logged.get(key).is_some_and(|&logged| seq > logged);
        Ok(current::decode_changes(file, seq)?
            .into_iter()
            .filter_map(|row| match row {
                ChangeRow::Page(page) if after(&page.key) => Some((page.key, false)),
                ChangeRow::Removed(key) if after(&key) => Some((key, true)),
                _ => None,
            })
            .collect())
    })?;
    let last: HashMap<String, bool> = events.into_iter().flatten().collect();
    Ok(last.into_iter().filter(|&(_, removed)| removed).map(|(key, _)| key).collect())
}

/// Samples pages of `shards` logged in change files `seqs` and checks each reads back from the current state as that version or a newer one.
pub fn check(store: &dyn Store, prefix: &str, seqs: &[i64], per_file: usize, shards: &Range<usize>, threads: usize) -> Result<(usize, usize, Vec<String>)> {
    let mut sampled: Vec<(PageRow, i64)> = Vec::new();
    for &seq in seqs {
        let Some(key) = change_key(store, seq)? else { continue };
        let file = store.get(&key)?.ok_or_else(|| anyhow!("change file {seq} ({key}) is missing"))?;
        let pages: Vec<PageRow> = current::decode_changes(file, seq)?
            .into_iter()
            .filter_map(|row| match row {
                ChangeRow::Page(page) if shard_of(&page.key).is_some_and(|shard| shards.contains(&shard)) => Some(*page),
                _ => None,
            })
            .collect();
        let step = (pages.len() / per_file.max(1)).max(1);
        sampled.extend(pages.into_iter().step_by(step).take(per_file).map(|page| (page, seq)));
    }
    let mut by_shard: BTreeMap<usize, HashSet<String>> = BTreeMap::new();
    for (page, _) in &sampled {
        by_shard.entry(shard_of(&page.key).expect("a sampled key has a shard")).or_default().insert(page.key.clone());
    }
    let asked: Vec<(usize, HashSet<String>)> = by_shard.into_iter().collect();
    let found: HashMap<String, PageRow> = each(&asked, threads, |(shard, keys)| winners(store, prefix, *shard, keys.clone()))?.into_iter().flatten().collect();
    let (mut removed, mut wrong, mut absent) = (0, Vec::new(), Vec::new());
    for (page, seq) in &sampled {
        match found.get(&page.key) {
            Some(found) if found.removed && found.change_seq > *seq => removed += 1,
            Some(found) if !found.removed && !page.replaces(found) => {}
            Some(found) => wrong.push(format!(
                "{} in change file {seq}: current is {} {} from change file {}, logged {} {}",
                page.key,
                if found.removed { "a removal" } else { found.record.fetched_at.as_str() },
                found.version,
                found.change_seq,
                page.record.fetched_at,
                page.version
            )),
            None => absent.push((page.key.clone(), *seq)),
        }
    }
    let removed_since = removed_later(store, prefix, &absent, threads)?;
    for (key, seq) in absent {
        if removed_since.contains(&key) {
            removed += 1;
        } else {
            wrong.push(format!("{key} in change file {seq}: not in the current state"));
        }
    }
    Ok((sampled.len(), removed, wrong))
}

/// The newest bulk feed number, 0 before the first bulk file.
pub fn latest_bulk(store: &dyn Store) -> Result<i64> {
    let Some(raw) = store.get(&BULK.latest_key())? else { return Ok(0) };
    let latest: serde_json::Value = serde_json::from_slice(&raw)?;
    latest["seq"].as_i64().ok_or_else(|| anyhow!("{} has no seq", BULK.latest_key()))
}

/// The newest numbered change file; None when the log holds none, as once every file of it expired.
pub fn latest_seq(store: &dyn Store) -> Result<Option<i64>> {
    let Some(raw) = store.get(&CHANGES.latest_key())? else { return Ok(None) };
    let latest: serde_json::Value = serde_json::from_slice(&raw)?;
    latest["seq"].as_i64().map(Some).ok_or_else(|| anyhow!("{} has no seq", CHANGES.latest_key()))
}

/// The change file numbered `seq`, None while its number is not written yet.
pub fn change_key(store: &dyn Store, seq: i64) -> Result<Option<String>> {
    feed_key(store, &CHANGES, seq)
}

/// The file `feed` numbered `seq`, None while its number is not written yet.
pub fn feed_key(store: &dyn Store, feed: &Feed, seq: i64) -> Result<Option<String>> {
    let Some(raw) = store.get(&feed.seq_key(seq as u64))? else { return Ok(None) };
    let pointer: serde_json::Value = serde_json::from_slice(&raw)?;
    Ok(pointer["key"].as_str().map(String::from))
}

/// Rows on their way to their shard: in memory up to a budget, then in spill files.
pub(crate) struct Spill {
    dir: PathBuf,
    budget: usize,
    held: usize,
    rows: Vec<Mutex<Vec<PageRow>>>,
    files: Vec<usize>,
}

impl Spill {
    pub(crate) fn new(dir: &Path, budget: usize) -> Result<Spill> {
        let _ = std::fs::remove_dir_all(dir);
        std::fs::create_dir_all(dir)?;
        Ok(Spill { dir: dir.to_path_buf(), budget, held: 0, rows: (0..SHARDS).map(|_| Mutex::default()).collect(), files: vec![0; SHARDS] })
    }

    fn path(&self, shard: usize, n: usize) -> PathBuf {
        self.dir.join(format!("{shard:04}-{n:06}.parquet"))
    }

    pub(crate) fn push(&mut self, shard: usize, row: PageRow) -> Result<()> {
        self.held += row.record.held_bytes();
        self.rows[shard].get_mut().unwrap().push(row);
        if self.held > self.budget {
            for shard in 0..SHARDS {
                let rows = std::mem::take(self.rows[shard].get_mut().unwrap());
                if !rows.is_empty() {
                    std::fs::write(self.path(shard, self.files[shard]), current::encode(&rows)?)?;
                    self.files[shard] += 1;
                }
            }
            self.held = 0;
        }
        Ok(())
    }

    /// The shard's rows in the order they were pushed.
    pub(crate) fn take(&self, shard: usize) -> Result<Vec<PageRow>> {
        let mut rows = Vec::new();
        for n in 0..self.files[shard] {
            let path = self.path(shard, n);
            rows.extend(current::decode(Bytes::from(std::fs::read(&path)?))?);
            std::fs::remove_file(path)?;
        }
        rows.append(&mut self.rows[shard].lock().unwrap());
        Ok(rows)
    }
}

/// Numbers looked at one by one for the next file written; a longer gap is searched this far apart.
const GAP_STRIDE: i64 = 64;

/// A numbered file missing this long after its number was written expired; a newer one is an error.
const EXPIRED_AFTER_S: f64 = 86_400.0;

/// The first number after `seq` that is written, and when; None when none is up to `latest`.
fn next_written(store: &dyn Store, feed: &Feed, seq: i64, latest: i64, threads: usize) -> Result<Option<(i64, f64)>> {
    let written = |n: i64| -> Result<Option<(i64, f64)>> { Ok(store.modified(&feed.seq_key(n as u64))?.map(|at| (n, at))) };
    for n in seq + 1..=latest.min(seq + GAP_STRIDE) {
        if let Some(found) = written(n)? {
            return Ok(Some(found));
        }
    }
    let probes: Vec<i64> = (seq + 2 * GAP_STRIDE..latest).step_by(GAP_STRIDE as usize).chain((latest > seq + GAP_STRIDE).then_some(latest)).collect();
    for chunk in probes.chunks(threads.max(1) * 8) {
        let Some((probe, _)) = each(chunk, threads, |&n| written(n))?.into_iter().flatten().next() else { continue };
        // Two strides back, as the probe before may itself be a number never written.
        let near: Vec<i64> = ((probe - 2 * GAP_STRIDE).max(seq) + 1..=probe).collect();
        return Ok(each(&near, threads, |&n| written(n))?.into_iter().flatten().next());
    }
    Ok(None)
}

/// A numbered change file, as the compactor finds it.
enum Found {
    Rows(Vec<ChangeRow>),
    Unwritten,
    Expired,
}

fn read_change(store: &dyn Store, seq: i64, now: f64) -> Result<Found> {
    let Some(key) = change_key(store, seq)? else { return Ok(Found::Unwritten) };
    if let Some(file) = store.get(&key)? {
        return Ok(Found::Rows(current::decode_changes(file, seq).with_context(|| format!("change file {seq} ({key})"))?));
    }
    match store.modified(&CHANGES.seq_key(seq as u64))? {
        Some(numbered) if now - numbered < EXPIRED_AFTER_S => Err(anyhow!("change file {seq} ({key}) is numbered but missing")),
        _ => Ok(Found::Expired),
    }
}

/// How long ago the first change file numbered after `through` was written, `latest` being the newest number.
fn unread_age(store: &dyn Store, through: i64, latest: i64, now: f64, threads: usize) -> Result<Lag> {
    if through >= latest {
        return Ok(Lag::CaughtUp);
    }
    Ok(match next_written(store, &CHANGES, through, latest, threads)? {
        Some((_, at)) => Lag::Behind((now - at).max(0.0)),
        None => Lag::Unknown(format!("none of change files {}..={latest} is numbered", through + 1)),
    })
}

/// What `write_files` wrote.
struct Written {
    deltas: usize,
    merged: usize,
    combined: usize,
    failed: Vec<String>,
}

/// Writes this cycle's deltas, combined deltas and merged bases and notes them in `manifests`, which are not saved yet; a failed rewrite leaves its shard as it was.
fn write_files(
    store: &dyn Store,
    settings: &Settings,
    manifests: &mut [Manifest],
    spill: &Spill,
    gone: &Withdrawals,
    (from, through, now): (i64, i64, f64),
    (bulk_from, bulk_through): (i64, i64),
    written: &Mutex<Vec<String>>,
) -> Result<Written> {
    let prefix = settings.prefix.as_str();
    let shards: Vec<usize> = (0..SHARDS).collect();
    let deltas = each(&shards, settings.threads, |&shard| -> Result<Option<FileRef>> {
        let rows = current::merge(spill.take(shard)?, gone, true);
        if rows.is_empty() || (through < from && bulk_through < bulk_from) {
            return Ok(None);
        }
        let key = file_key(prefix, shard, "delta", through, bulk_through);
        let file = current::encode(&rows)?;
        let bytes = file.len() as u64;
        store.put(&key, Bytes::from(file))?;
        written.lock().unwrap().push(key.clone());
        Ok(Some(FileRef { key, rows: rows.len() as u64, bytes, through_seq: through, level: 0 }))
    })?;
    let wrote_deltas = deltas.iter().flatten().count();
    for (manifest, delta) in manifests.iter_mut().zip(deltas) {
        if let Some(delta) = delta {
            manifest.deltas.push(delta);
        }
        manifest.through_seq = manifest.through_seq.max(through);
        manifest.through_bulk = manifest.through_bulk.max(bulk_through);
    }

    let due = due_rewrites(manifests, settings);
    let made = each(&due, settings.merge_threads, |rewrite| -> Result<Result<FileRef>> {
        let manifest = &manifests[rewrite.shard];
        Ok((|| -> Result<FileRef> {
            let inputs = rewrite.inputs(manifest);
            let files = each(&inputs, settings.threads, |file| store.get(&file.key)?.ok_or_else(|| anyhow!("{} is in a manifest but missing", file.key)))?;
            let (file, rows) = current::merge_files(files, gone, rewrite.level.is_some())?;
            let (key, level) = match rewrite.level {
                None => (file_key(prefix, rewrite.shard, "base", manifest.through_seq, manifest.through_bulk), 0),
                Some(level) => (file_key(prefix, rewrite.shard, &format!("delta{}", level + 1), manifest.through_seq, manifest.through_bulk), level + 1),
            };
            let bytes = file.len() as u64;
            store.put(&key, Bytes::from(file))?;
            written.lock().unwrap().push(key.clone());
            Ok(FileRef { key, rows, bytes, through_seq: inputs.iter().map(|f| f.through_seq).max().unwrap_or(manifest.through_seq), level })
        })())
    })?;
    let (mut merged, mut combined, mut failed) = (0, 0, Vec::new());
    for (rewrite, made) in due.iter().zip(made) {
        let made = match made {
            Ok(made) => made,
            Err(error) => {
                let what = rewrite.level.map_or("base rewrite".to_string(), |level| format!("combining of level {level}"));
                failed.push(format!("shard {} {what}: {error:#}", rewrite.shard));
                continue;
            }
        };
        let manifest = &mut manifests[rewrite.shard];
        match rewrite.level {
            None => {
                let replaced: Vec<Retired> = manifest.files().filter(|f| f.key != made.key).map(|f| Retired { key: f.key.clone(), at: now }).collect();
                manifest.retired.extend(replaced);
                manifest.merged_through = manifest.through_seq;
                manifest.base = Some(made);
                manifest.deltas.clear();
                merged += 1;
            }
            Some(level) => {
                let (old, kept): (Vec<FileRef>, Vec<FileRef>) = manifest.deltas.drain(..).partition(|delta| delta.level == level);
                manifest.retired.extend(old.into_iter().filter(|f| f.key != made.key).map(|f| Retired { key: f.key, at: now }));
                manifest.deltas = kept;
                manifest.deltas.push(made);
                combined += 1;
            }
        }
    }
    Ok(Written { deltas: wrote_deltas, merged, combined, failed })
}

/// A base rewrite (`level` None) or a combining of one size of deltas.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rewrite {
    pub shard: usize,
    pub level: Option<u32>,
}

impl Rewrite {
    /// The files it merges, oldest first.
    fn inputs<'a>(&self, manifest: &'a Manifest) -> Vec<&'a FileRef> {
        match self.level {
            None => manifest.files().collect(),
            Some(level) => manifest.deltas.iter().filter(|delta| delta.level == level).collect(),
        }
    }
}

/// This cycle's rewrites in the order they run: combinings first, the shards with the most files to combine ahead, then base rewrites, the most delta rows ahead; each kind within its own budget.
pub fn due_rewrites(manifests: &[Manifest], settings: &Settings) -> Vec<Rewrite> {
    let (mut combines, mut bases): (Vec<Rewrite>, Vec<Rewrite>) = manifests
        .iter()
        .enumerate()
        .filter_map(|(shard, manifest)| rewrite_due(manifest, settings).map(|level| Rewrite { shard, level }))
        .partition(|rewrite| rewrite.level.is_some());
    bases.sort_by_key(|rewrite| std::cmp::Reverse(manifests[rewrite.shard].delta_rows()));
    bases.truncate(settings.merges_per_cycle);
    if settings.combines_per_cycle == 0 {
        // Without a budget of their own, combinings take the slots base rewrites leave, after them.
        combines.sort_by_key(|rewrite| std::cmp::Reverse(manifests[rewrite.shard].delta_rows()));
        combines.truncate(settings.merges_per_cycle - bases.len());
        return bases.into_iter().chain(combines).collect();
    }
    combines.sort_by_key(|rewrite| std::cmp::Reverse(rewrite.inputs(&manifests[rewrite.shard]).len()));
    combines.truncate(settings.combines_per_cycle);
    combines.into_iter().chain(bases).collect()
}

/// What a shard's files are due: its base rewritten once its deltas reach `merge_ratio` of it, else the smallest size of delta with `fanout` files combined.
fn rewrite_due(manifest: &Manifest, settings: &Settings) -> Option<Option<u32>> {
    if manifest.deltas.is_empty() {
        return None;
    }
    let base_rows = manifest.base.as_ref().map_or(0, |b| b.rows) as f64;
    if manifest.delta_rows() as f64 >= settings.merge_ratio * base_rows {
        return Some(None);
    }
    let mut levels: BTreeMap<u32, usize> = BTreeMap::new();
    for delta in &manifest.deltas {
        *levels.entry(delta.level).or_default() += 1;
    }
    levels.into_iter().find(|&(_, count)| count >= settings.fanout.max(2)).map(|(level, _)| Some(level))
}

/// The bulk feed's pages read up to `bulk_files_per_cycle` files past the shard furthest behind, placed before every change-log row in log order.
fn read_bulk(store: &dyn Store, settings: &Settings, manifests: &[Manifest], spill: &mut Spill, report: &mut Report, now: f64) -> Result<()> {
    let from = manifests.iter().map(|m| m.through_bulk).min().unwrap_or(0) + 1;
    (report.bulk_from, report.bulk_through) = (from, from - 1);
    let latest = latest_bulk(store)?;
    let wanted: Vec<i64> = (from..=latest.min(from + settings.bulk_files_per_cycle - 1)).collect();
    for chunk in wanted.chunks(settings.threads.max(1) * 2) {
        let decoded = each(chunk, settings.threads, |&seq| -> Result<Option<Vec<ChangeRow>>> {
            let Some(key) = feed_key(store, &BULK, seq)? else { return Ok(None) };
            let file = store.get(&key)?.ok_or_else(|| anyhow!("bulk file {seq} ({key}) is numbered but missing"))?;
            Ok(Some(current::decode_changes(file, BULK_ORDER + seq).with_context(|| format!("bulk file {seq} ({key})"))?))
        })?;
        for (&seq, rows) in chunk.iter().zip(decoded) {
            let rows = match rows {
                Some(rows) => rows,
                None if next_written(store, &BULK, seq, latest, settings.threads)?.is_some_and(|(_, at)| now - at >= settings.hole_wait_s) => {
                    report.bulk_skipped.push(seq);
                    report.bulk_through = seq;
                    continue;
                }
                None => {
                    report.bulk_waiting = true;
                    return Ok(());
                }
            };
            for row in rows {
                // Only pages: a bulk removal sits before every crawl row it should hide, and a crawl row a bulk page beat is no longer kept.
                let ChangeRow::Page(page) = row else {
                    eprintln!("bulk file {seq} holds a removal or take-back; the bulk feed carries pages only, so it is ignored");
                    continue;
                };
                let Some(shard) = shard_of(&page.key) else { continue };
                if seq > manifests[shard].through_bulk {
                    spill.push(shard, *page)?;
                    report.bulk_rows += 1;
                }
            }
            report.bulk_through = seq;
        }
    }
    Ok(())
}

/// One pass: the change log read up to `files_per_cycle` files past the shard furthest behind, then merges and cleanup.
pub fn cycle(store: &dyn Store, settings: &Settings, now: f64) -> Result<Report> {
    let prefix = settings.prefix.as_str();
    let mut manifests = load_manifests(store, prefix, settings.threads)?;
    let mut withdrawn = load_withdrawn(store, prefix)?;
    let from = manifests.iter().map(|m| m.through_seq).min().unwrap_or(0) + 1;
    let latest = latest_seq(store)?.unwrap_or(from - 1);
    let mut report = Report { from, through: from - 1, ..Report::default() };
    let mut spill = Spill::new(&settings.work.join("spill"), settings.spill_bytes)?;
    let wanted: Vec<i64> = (from..=latest.min(from + settings.files_per_cycle - 1)).collect();
    'read: for chunk in wanted.chunks(settings.threads.max(1) * 2) {
        let decoded = each(chunk, settings.threads, |&seq| read_change(store, seq, now))?;
        for (&seq, found) in chunk.iter().zip(decoded) {
            let rows = match found {
                Found::Rows(rows) => rows,
                Found::Expired => {
                    report.pass_expired(seq, seq);
                    continue;
                }
                Found::Unwritten => match next_written(store, &CHANGES, seq, latest, settings.threads)? {
                    Some((next, at)) if now - at >= settings.hole_wait_s => {
                        if next - seq > GAP_STRIDE {
                            report.pass_expired(seq, next - 1);
                            break 'read;
                        }
                        report.skipped.push(seq);
                        report.through = seq;
                        continue;
                    }
                    _ => {
                        report.waiting = true;
                        break 'read;
                    }
                },
            };
            for row in rows {
                let (shard, row) = match row {
                    ChangeRow::TaskWithdrawn(task_id) => {
                        let taken = withdrawn.tasks.entry(task_id).or_insert(Withdrawal { seq, last: seq });
                        taken.last = taken.last.max(seq);
                        report.withdrawn += 1;
                        continue;
                    }
                    ChangeRow::Page(page) => {
                        if let Some(taken) = withdrawn.tasks.get_mut(&page.record.task_id) {
                            taken.last = taken.last.max(seq);
                        }
                        (shard_of(&page.key), *page)
                    }
                    ChangeRow::Removed(key) => (shard_of(&key), PageRow::removal(key, seq)),
                };
                let Some(shard) = shard else { continue };
                if seq > manifests[shard].through_seq {
                    spill.push(shard, row)?;
                    report.rows += 1;
                }
            }
            report.through = seq;
        }
    }
    read_bulk(store, settings, &manifests, &mut spill, &mut report, now)?;
    let through = report.through;
    // Kept before any manifest moves past the rows that withdrew them.
    store.put(&withdrawn_key(prefix), Bytes::from(serde_json::to_vec(&withdrawn)?))?;
    let gone = withdrawn.by_task();

    let referenced: HashSet<String> = manifests.iter().flat_map(|m| m.files().map(|f| f.key.clone())).collect();
    let written = Mutex::new(Vec::new());
    let bulk = (report.bulk_from, report.bulk_through);
    match write_files(store, settings, &mut manifests, &spill, &gone, (from, through, now), bulk, &written) {
        Ok(done) => {
            for failure in &done.failed {
                eprintln!("{failure}; the shard stays as it was");
            }
            (report.deltas, report.merged, report.combined, report.failed) = (done.deltas, done.merged, done.combined, done.failed);
        }
        Err(error) => {
            for key in written.into_inner().unwrap().iter().filter(|key| !referenced.contains(*key)) {
                let _ = store.delete(key);
            }
            return Err(error);
        }
    }

    let mut expired: Vec<(usize, Retired)> = Vec::new();
    for manifest in &mut manifests {
        // With no files a shard holds nothing a withdrawal could still need dropped.
        if manifest.base.is_none() && manifest.deltas.is_empty() {
            manifest.merged_through = manifest.through_seq;
        }
        let (old, keep): (Vec<Retired>, Vec<Retired>) = manifest.retired.drain(..).partition(|r| now - r.at >= settings.retire_after_s);
        manifest.retired = keep;
        expired.extend(old.into_iter().map(|r| (manifest.shard, r)));
    }
    // Deleted before the manifests are saved, so a file whose delete fails stays listed and is tried again.
    let deletes = each(&expired, settings.threads, |(_, retired)| Ok(store.delete(&retired.key)))?;
    let mut first_failure = None;
    for ((shard, retired), deleted) in expired.into_iter().zip(deletes) {
        match deleted {
            Ok(()) => report.deleted += 1,
            Err(error) => {
                first_failure.get_or_insert_with(|| format!("{}: {error:#}", retired.key));
                report.delete_failed += 1;
                manifests[shard].retired.push(retired);
            }
        }
    }
    if let Some(failure) = first_failure {
        eprintln!("{} retired files not deleted, kept to try again; the first: {failure}", report.delete_failed);
    }
    each(&manifests, settings.threads, |manifest| store.put(&manifest_key(prefix, manifest.shard), Bytes::from(serde_json::to_vec(manifest)?)))?;
    report.lag = unread_age(store, through, latest, now, settings.threads).unwrap_or_else(|error| Lag::Unknown(format!("{error:#}")));

    let merged_everywhere = manifests.iter().map(|m| m.merged_through).min().unwrap_or(0);
    let before = withdrawn.tasks.len();
    withdrawn.tasks.retain(|_, taken| taken.last > merged_everywhere);
    if withdrawn.tasks.len() != before {
        store.put(&withdrawn_key(prefix), Bytes::from(serde_json::to_vec(&withdrawn)?))?;
    }
    Ok(report)
}

/// The current version of one page from the store alone: its shard's base and deltas, newest wins, withdrawn tasks dropped.
pub fn lookup(store: &dyn Store, prefix: &str, key: &str) -> Result<Option<PageRow>> {
    Ok(winner(store, prefix, key)?.filter(|row| !row.removed))
}

/// The newest row kept for one page, a removal included; withdrawn tasks dropped.
pub fn winner(store: &dyn Store, prefix: &str, key: &str) -> Result<Option<PageRow>> {
    let shard = shard_of(key).ok_or_else(|| anyhow!("{key} is not a page key"))?;
    Ok(winners(store, prefix, shard, HashSet::from([key.to_string()]))?.remove(key))
}

/// The newest row kept for each of `keys` in one shard; the withdrawn tasks are read before the manifest, so a task pruned meanwhile cannot show.
fn winners(store: &dyn Store, prefix: &str, shard: usize, keys: HashSet<String>) -> Result<HashMap<String, PageRow>> {
    let gone = load_withdrawn(store, prefix)?.by_task();
    let raw = store.get(&manifest_key(prefix, shard))?.ok_or_else(|| anyhow!("shard {shard} has no manifest"))?;
    let manifest: Manifest = serde_json::from_slice(&raw)?;
    let keys = Arc::new(keys);
    let mut found = Vec::new();
    for file in manifest.files() {
        let wanted = keys.clone();
        let body = store.get(&file.key)?.ok_or_else(|| anyhow!("{} is missing", file.key))?;
        for row in current::rows(body, Some(Box::new(move |key| wanted.contains(key))))? {
            found.push(row?);
        }
    }
    let mut standing = HashMap::new();
    for row in current::merge(found, &gone, true) {
        if !row.removed || !standing.contains_key(&row.key) {
            standing.insert(row.key.clone(), row);
        }
    }
    Ok(standing)
}

/// Every current page of a shard, as a reader merges it.
pub fn shard_rows(store: &dyn Store, prefix: &str, shard: usize) -> Result<Vec<PageRow>> {
    let gone = load_withdrawn(store, prefix)?.by_task();
    let raw = store.get(&manifest_key(prefix, shard))?.ok_or_else(|| anyhow!("shard {shard} has no manifest"))?;
    let manifest: Manifest = serde_json::from_slice(&raw)?;
    let mut rows = Vec::new();
    for file in manifest.files() {
        rows.extend(current::decode(store.get(&file.key)?.ok_or_else(|| anyhow!("{} is missing", file.key))?)?);
    }
    Ok(current::merge(rows, &gone, false))
}

/// How the current state differs from a plain fold of the change log, page by page.
#[derive(Debug, Default)]
pub struct Compared {
    pub log_pages: u64,
    pub current_pages: u64,
    pub missing: Vec<String>,
    pub extra: Vec<String>,
    pub other_version: Vec<String>,
}

/// Compares every page of `shards` in the current state under `prefix` with a plain fold of the change log it covers, without shards or files; reads the whole log, so for test runs.
pub fn compare_log(store: &dyn Store, prefix: &str, shards: &Range<usize>, threads: usize) -> Result<Compared> {
    let manifests = load_manifests(store, prefix, threads)?;
    let through = manifests.iter().map(|m| m.through_seq).min().unwrap_or(0);
    let bulk_seqs: Vec<i64> = (1..=manifests.iter().map(|m| m.through_bulk).min().unwrap_or(0)).collect();
    let bulk_files = each(&bulk_seqs, threads, |&seq| -> Result<Vec<ChangeRow>> {
        let Some(key) = feed_key(store, &BULK, seq)? else { return Ok(Vec::new()) };
        let file = store.get(&key)?.ok_or_else(|| anyhow!("bulk file {seq} is missing"))?;
        current::decode_changes(file, BULK_ORDER + seq)
    })?;
    let seqs: Vec<i64> = (1..=through).collect();
    let files = each(&seqs, threads, |&seq| -> Result<Vec<ChangeRow>> {
        let Some(key) = change_key(store, seq)? else { return Ok(Vec::new()) };
        let file = store.get(&key)?.ok_or_else(|| anyhow!("change file {seq} is missing"))?;
        current::decode_changes(file, seq)
    })?;
    let (mut rows, mut withdrawn) = (Vec::new(), Withdrawals::new());
    let wanted = |key: &str| shard_of(key).is_some_and(|shard| shards.contains(&shard));
    for file in bulk_files {
        rows.extend(file.into_iter().filter_map(|row| match row {
            ChangeRow::Page(page) if wanted(&page.key) => Some(*page),
            _ => None,
        }));
    }
    for (&seq, file) in seqs.iter().zip(files) {
        for row in file {
            match row {
                ChangeRow::Page(page) if wanted(&page.key) => rows.push(*page),
                ChangeRow::Removed(key) if wanted(&key) => rows.push(PageRow::removal(key, seq)),
                ChangeRow::Page(_) | ChangeRow::Removed(_) => {}
                ChangeRow::TaskWithdrawn(task_id) => {
                    withdrawn.entry(task_id).or_insert(seq);
                }
            }
        }
    }
    let expected = current::merge(rows, &withdrawn, false).into_iter().map(|row| (row.key, row.version)).collect();
    compared(current_versions(store, prefix, shards, threads)?, expected)
}

fn current_versions(store: &dyn Store, prefix: &str, shards: &Range<usize>, threads: usize) -> Result<HashMap<String, String>> {
    let shards: Vec<usize> = shards.clone().collect();
    Ok(each(&shards, threads, |&shard| shard_rows(store, prefix, shard))?
        .into_iter()
        .flatten()
        .filter(|row| !row.removed)
        .map(|row| (row.key, row.version))
        .collect())
}

fn compared(mut current: HashMap<String, String>, expected: Vec<(String, String)>) -> Result<Compared> {
    let mut compared = Compared { current_pages: current.len() as u64, ..Compared::default() };
    for (key, version) in expected {
        compared.log_pages += 1;
        match current.remove(&key) {
            Some(found) if found == version => {}
            Some(found) => compared.other_version.push(format!("{key}: expected {version} current {found}")),
            None => compared.missing.push(key),
        }
    }
    compared.extra = current.into_keys().collect();
    Ok(compared)
}
