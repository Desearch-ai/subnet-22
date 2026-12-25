//! The current state built from the change log: shards, newest wins, removals, withdrawals, merges and cleanup.

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;

use arrow_array::RecordBatch;
use bytes::Bytes;
use desearch::feeds::CHANGES;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::ArrowWriter;
use publisher::changes::{self, Body, Change, Kind};
use publisher::compactor::{self, Lag, LocalStore, Settings, Split, Store};
use publisher::current::{self, shard_of, ChangeRow, PageRow, Withdrawals, SHARDS};
use publisher::records::{page_key, record_version, Record, ROW_COLUMNS_V2};

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("publisher-current-{name}-{}", uuid::Uuid::new_v4().simple()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn record(url: &str, fetched_at: &str, task_id: &str, text: &str) -> Record {
    Record {
        url: url.into(),
        domain: "news.example".into(),
        title: format!("title of {url}"),
        text: text.into(),
        fetched_at: fetched_at.into(),
        content_sha1: format!("sha1 of {text}"),
        assigned_url: url.into(),
        task_id: task_id.into(),
        miner: "5Miner".into(),
        validators: vec!["5Validator".into()],
        json_ld_types: vec![Some("NewsArticle".into())],
        status: Some(200),
        ..Record::default()
    }
}

fn v2_record(url: &str, fetched_at: &str, task_id: &str, text: &str) -> Record {
    Record {
        extraction: Some("v2".into()),
        text_mode: Some("main".into()),
        modified: Some("2026-10-07".into()),
        site_name: Some("News".into()),
        image: Some(format!("{url}.png")),
        section: Some("World".into()),
        tags: vec![Some("a".into()), None],
        breadcrumbs: vec![Some("Home".into())],
        entity: Some("{\"name\": \"News\"}".into()),
        ld: Some("{\"faq\": []}".into()),
        paywalled: Some(true),
        robots: vec![Some("noarchive".into())],
        ..record(url, fetched_at, task_id, text)
    }
}

fn page(url: &str, fetched_at: &str, task_id: &str, text: &str) -> Change {
    change_of(record(url, fetched_at, task_id, text))
}

fn v2_page(url: &str, fetched_at: &str, task_id: &str, text: &str) -> Change {
    change_of(v2_record(url, fetched_at, task_id, text))
}

fn change_of(record: Record) -> Change {
    Change {
        key: page_key(&record.url).unwrap(),
        kind: Kind::New,
        previous_content_sha1: String::new(),
        published_at: "2026-10-08T12:00:00+00:00".into(),
        body: Body::Page { version: record_version(&record), record: Box::new(record) },
    }
}

fn removed(url: &str) -> Change {
    Change {
        key: page_key(url).unwrap(),
        kind: Kind::Removed,
        previous_content_sha1: String::new(),
        published_at: "2026-10-08T12:00:00+00:00".into(),
        body: Body::Removed { url: url.into(), domain: "news.example".into() },
    }
}

/// A change log in a folder, numbered as the publisher numbers it.
struct Log {
    store: LocalStore,
    next: i64,
}

impl Log {
    fn new(root: PathBuf) -> Log {
        Log { store: LocalStore { root }, next: 1 }
    }

    fn append(&mut self, changes: &[Change]) -> i64 {
        let seq = self.next;
        self.next += 1;
        let key = format!("changes/dt=2026-10-08/{seq}.parquet");
        self.store.put(&key, Bytes::from(changes::encode(changes).unwrap())).unwrap();
        self.store.put(&CHANGES.seq_key(seq as u64), Bytes::from(format!("{{\"key\": \"{key}\", \"rows\": {}}}", changes.len()))).unwrap();
        self.store.put(&CHANGES.latest_key(), Bytes::from(format!("{{\"seq\": {seq}}}"))).unwrap();
        seq
    }
}

fn settings(work: PathBuf) -> Settings {
    Settings { work, threads: 4, spill_bytes: 4096, merge_ratio: 100.0, fanout: 100, retire_after_s: 3600.0, ..Settings::default() }
}

fn text_of(store: &dyn Store, url: &str) -> Option<String> {
    compactor::lookup(store, "current/", &page_key(url).unwrap()).unwrap().map(|row| row.record.text)
}

#[test]
fn a_key_s_shard_is_the_first_ten_bits_of_its_url_hash() {
    assert_eq!(shard_of("pages/news.example/000fffffffffffffffffffffffffffffffffffff"), Some(0));
    assert_eq!(shard_of("pages/news.example/004fffffffffffffffffffffffffffffffffffff"), Some(1));
    assert_eq!(shard_of("pages/news.example/fffaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"), Some(SHARDS - 1));
    assert_eq!(shard_of("pages/news.example/zz"), None);
    let spread: HashSet<usize> = (0..20_000).filter_map(|i| shard_of(&page_key(&format!("https://news.example/{i}")).unwrap())).collect();
    assert!(spread.len() > 1000, "keys spread over the shards: {}", spread.len());
}

#[test]
fn a_change_file_reads_back_row_for_row_and_a_pages_file_round_trips() {
    let changes = vec![
        page("https://news.example/a", "2026-10-08T10:00:00+00:00", "t1", "first"),
        removed("https://news.example/b"),
        Change::task_withdrawn("t9", "2026-10-08T12:00:00+00:00"),
    ];
    let rows = current::decode_changes(Bytes::from(changes::encode(&changes).unwrap()), 7).unwrap();
    let ChangeRow::Page(first) = &rows[0] else { panic!("a page first") };
    assert_eq!((first.change_seq, first.record.text.as_str(), first.record.json_ld_types.clone()), (7, "first", vec![Some("NewsArticle".to_string())]));
    assert_eq!(first.version, record_version(&first.record));
    assert_eq!(rows[1], ChangeRow::Removed(page_key("https://news.example/b").unwrap()));
    assert_eq!(rows[2], ChangeRow::TaskWithdrawn("t9".into()));
    let pages: Vec<PageRow> = vec![*first.clone()];
    assert_eq!(current::decode(Bytes::from(current::encode(&pages).unwrap())).unwrap(), pages);
}

#[test]
fn the_later_fetch_wins_whatever_order_it_was_logged_in_and_a_removal_goes_by_log_order() {
    let row = |fetched_at: &str, seq: i64, text: &str| {
        let ChangeRow::Page(row) =
            current::decode_changes(Bytes::from(changes::encode(&[page("https://news.example/a", fetched_at, "t1", text)]).unwrap()), seq).unwrap().remove(0)
        else {
            panic!("a page")
        };
        *row
    };
    let newer = row("2026-10-08T11:00:00+00:00", 1, "newer");
    let older_logged_later = row("2026-10-08T09:00:00+00:00", 2, "older");
    let merged = current::merge(vec![newer.clone(), older_logged_later], &Withdrawals::new(), false);
    assert_eq!(merged[0].record.text, "newer");
    let gone = PageRow { key: newer.key.clone(), removed: true, change_seq: 3, version: String::new(), published_at: String::new(), record: Record::default() };
    assert!(current::merge(vec![newer.clone(), gone.clone()], &Withdrawals::new(), false).is_empty());
    assert_eq!(current::merge(vec![newer.clone(), gone], &Withdrawals::new(), true).len(), 1, "a delta keeps the removal for the base");
    let withdrawn: Withdrawals = [("t1".to_string(), newer.change_seq)].into();
    assert!(current::merge(vec![newer.clone()], &withdrawn, false).is_empty());
    let taken_back_before: Withdrawals = [("t1".to_string(), newer.change_seq - 1)].into();
    assert!(current::merge(vec![newer], &taken_back_before, true).is_empty(), "logged after its take-back: never happened, not a removal");
}

#[test]
fn the_compactor_follows_the_log_into_shards_and_readers_see_the_newest_version() {
    let root = scratch("follow");
    let mut log = Log::new(root.join("bucket"));
    let store = LocalStore { root: root.join("bucket") };
    compactor::start_empty(&store, "current/", 0, 4).unwrap();
    let urls: Vec<String> = (0..300).map(|i| format!("https://news.example/story-{i}")).collect();
    log.append(&urls.iter().map(|u| page(u, "2026-10-08T10:00:00+00:00", "t1", "v1")).collect::<Vec<_>>());
    log.append(&[page(&urls[0], "2026-10-08T11:00:00+00:00", "t2", "v2"), page(&urls[1], "2026-10-08T09:00:00+00:00", "t2", "stale")]);
    let settings = settings(root.join("work"));
    let report = compactor::cycle(&store, &settings, 1_000.0).unwrap();
    assert_eq!((report.from, report.through, report.rows), (1, 2, 302));
    assert_eq!(text_of(&store, &urls[0]).as_deref(), Some("v2"));
    assert_eq!(text_of(&store, &urls[1]).as_deref(), Some("v1"), "an older fetch logged later does not win");
    assert_eq!(text_of(&store, "https://news.example/never").as_deref(), None);

    log.append(&[removed(&urls[2]), page(&urls[3], "2026-10-08T12:00:00+00:00", "t3", "v3"), Change::task_withdrawn("t2", "2026-10-08T13:00:00+00:00")]);
    let report = compactor::cycle(&store, &settings, 2_000.0).unwrap();
    assert_eq!((report.from, report.through, report.withdrawn), (3, 3, 1));
    assert_eq!(text_of(&store, &urls[2]), None, "removed");
    assert_eq!(text_of(&store, &urls[3]).as_deref(), Some("v3"));
    assert_eq!(text_of(&store, &urls[0]), None, "its current version came from the withdrawn task, so it is gone");
    let again = compactor::cycle(&store, &settings, 3_000.0).unwrap();
    assert_eq!((again.rows, again.deltas), (0, 0), "nothing new, nothing written");
    let all: usize = (0..SHARDS).map(|shard| compactor::shard_rows(&store, "current/", shard).unwrap().len()).sum();
    assert_eq!(all, 298);
    assert!(compactor::load_withdrawn(&store, "current/").unwrap().tasks.contains_key("t2"), "unmerged deltas still hold its rows");
}

#[test]
fn the_current_state_can_live_in_another_store_than_the_change_log() {
    let root = scratch("split");
    let mut log = Log::new(root.join("log"));
    let store =
        Split { prefix: "current/".into(), current: Box::new(LocalStore { root: root.join("state") }), log: Box::new(LocalStore { root: root.join("log") }) };
    compactor::start_empty(&store, "current/", 0, 4).unwrap();
    let urls: Vec<String> = (0..50).map(|i| format!("https://news.example/split-{i}")).collect();
    let first = log.append(&urls.iter().map(|u| page(u, "2026-10-08T10:00:00+00:00", "t1", "v1")).collect::<Vec<_>>());
    let report = compactor::cycle(&store, &settings(root.join("work")), 1_000.0).unwrap();
    assert_eq!((report.through, report.rows), (first, 50));
    assert_eq!(text_of(&store, &urls[7]).as_deref(), Some("v1"));
    assert!(root.join("state/current").is_dir() && !root.join("state/changes").exists(), "the state store holds only the current state");
    assert!(root.join("log/changes").is_dir() && !root.join("log/current").exists(), "the log store is only read");
    let (checked, _, wrong) = compactor::check(&store, "current/", &[first], 10, &(0..SHARDS), 4).unwrap();
    assert!(checked > 0 && wrong.is_empty(), "{wrong:?}");
}

#[test]
fn merges_fold_deltas_into_a_base_and_replaced_files_go_after_their_grace() {
    let root = scratch("merge");
    let mut log = Log::new(root.join("bucket"));
    let store = LocalStore { root: root.join("bucket") };
    compactor::start_empty(&store, "current/", 0, 4).unwrap();
    let url = "https://news.example/one";
    let shard = shard_of(&page_key(url).unwrap()).unwrap();
    let mut settings = settings(root.join("work"));
    settings.merge_ratio = 1.0;
    log.append(&[page(url, "2026-10-08T10:00:00+00:00", "t1", "v1")]);
    compactor::cycle(&store, &settings, 1_000.0).unwrap();
    let manifests = compactor::load_manifests(&store, "current/", 4).unwrap();
    let manifest = &manifests[shard];
    assert!(manifest.base.is_some() && manifest.deltas.is_empty(), "a delta outgrowing an empty base merges at once");
    assert_eq!(manifest.retired.len(), 1);
    let retired = manifest.retired[0].key.clone();
    assert!(store.get(&retired).unwrap().is_some(), "kept for readers mid-read");

    log.append(&[page(url, "2026-10-08T11:00:00+00:00", "t2", "v2"), Change::task_withdrawn("t9", "2026-10-08T11:00:00+00:00")]);
    let report = compactor::cycle(&store, &settings, 1_000.0 + 3_600.0).unwrap();
    assert!(report.deleted >= 1);
    assert!(store.get(&retired).unwrap().is_none(), "deleted after its grace");
    assert_eq!(text_of(&store, url).as_deref(), Some("v2"));
    assert!(!compactor::load_withdrawn(&store, "current/").unwrap().tasks.contains_key("t9"), "every shard merged past it, or holds nothing");
}

#[test]
fn a_number_not_written_yet_ends_the_cycle_without_skipping_it() {
    let root = scratch("hole");
    let mut log = Log::new(root.join("bucket"));
    let store = LocalStore { root: root.join("bucket") };
    compactor::start_empty(&store, "current/", 0, 4).unwrap();
    log.append(&[page("https://news.example/a", "2026-10-08T10:00:00+00:00", "t1", "a")]);
    let hole = log.append(&[page("https://news.example/b", "2026-10-08T10:00:00+00:00", "t1", "b")]);
    log.append(&[page("https://news.example/c", "2026-10-08T10:00:00+00:00", "t1", "c")]);
    store.delete(&CHANGES.seq_key(hole as u64)).unwrap();
    let settings = settings(root.join("work"));
    assert_eq!(compactor::cycle(&store, &settings, 1.0).unwrap().through, 1);
    assert_eq!(text_of(&store, "https://news.example/c"), None);
    let key = "changes/dt=2026-10-08/2.parquet";
    store.put(&CHANGES.seq_key(hole as u64), Bytes::from(format!("{{\"key\": \"{key}\", \"rows\": 1}}"))).unwrap();
    assert_eq!(compactor::cycle(&store, &settings, 2.0).unwrap().through, 3);
    assert_eq!(text_of(&store, "https://news.example/b").as_deref(), Some("b"));
    assert_eq!(text_of(&store, "https://news.example/c").as_deref(), Some("c"));
}

#[test]
fn the_check_counts_a_page_removed_later_as_removed_and_a_lost_page_as_wrong() {
    let root = scratch("check");
    let mut log = Log::new(root.join("bucket"));
    let store = LocalStore { root: root.join("bucket") };
    compactor::start_empty(&store, "current/", 0, 4).unwrap();
    let mut settings = settings(root.join("work"));
    settings.merge_ratio = 1.0;
    let (gone, lost) = ("https://news.example/gone", "https://news.example/lost");
    let first = log.append(&[page(gone, "2026-10-08T10:00:00+00:00", "t1", "v1"), page(lost, "2026-10-08T10:00:00+00:00", "t1", "v1")]);
    log.append(&[removed(gone)]);
    compactor::cycle(&store, &settings, 1_000.0).unwrap();
    assert!(compactor::winner(&store, "current/", &page_key(gone).unwrap()).unwrap().is_none(), "a merged base keeps no removals");
    assert_eq!(compactor::check(&store, "current/", &[first], 10, &(0..SHARDS), 4).unwrap(), (2, 1, Vec::new()));

    let shard = shard_of(&page_key(lost).unwrap()).unwrap();
    let mut manifest = compactor::load_manifests(&store, "current/", 4).unwrap().swap_remove(shard);
    (manifest.base, manifest.deltas) = (None, Vec::new());
    store.put(&compactor::manifest_key("current/", shard), Bytes::from(serde_json::to_vec(&manifest).unwrap())).unwrap();
    let (checked, removed, wrong) = compactor::check(&store, "current/", &[first], 10, &(0..SHARDS), 4).unwrap();
    assert_eq!((checked, removed), (2, 1));
    assert_eq!(wrong, vec![format!("{} in change file {first}: not in the current state", page_key(lost).unwrap())]);
}

#[test]
fn a_page_fetched_earlier_and_published_after_a_take_back_is_the_current_one() {
    let root = scratch("takeback-order");
    let mut log = Log::new(root.join("bucket"));
    let store = LocalStore { root: root.join("bucket") };
    compactor::start_empty(&store, "current/", 0, 4).unwrap();
    let url = "https://news.example/retaken";
    log.append(&[page(url, "2026-10-08T10:00:00+00:00", "t0", "first")]);
    log.append(&[page(url, "2026-10-08T12:00:00+00:00", "t2", "taken back")]);
    log.append(&[Change::task_withdrawn("t2", "2026-10-08T12:30:00+00:00")]);
    log.append(&[page(url, "2026-10-08T11:00:00+00:00", "t1", "published after")]);
    let mut settings = settings(root.join("work"));
    compactor::cycle(&store, &settings, 1_000.0).unwrap();
    assert_eq!(text_of(&store, url).as_deref(), Some("published after"), "as the publisher's index holds it");
    settings.merge_ratio = 0.0;
    log.append(&[page("https://news.example/other", "2026-10-08T13:00:00+00:00", "t3", "x")]);
    assert!(compactor::cycle(&store, &settings, 2_000.0).unwrap().merged > 0);
    assert_eq!(text_of(&store, url).as_deref(), Some("published after"), "and after the shard merges");
}

#[test]
fn a_number_never_written_is_skipped_once_a_later_one_is_old_enough() {
    let root = scratch("never-written");
    let mut log = Log::new(root.join("bucket"));
    let store = LocalStore { root: root.join("bucket") };
    compactor::start_empty(&store, "current/", 0, 4).unwrap();
    log.append(&[page("https://news.example/a", "2026-10-08T10:00:00+00:00", "t1", "a")]);
    let hole = log.append(&[page("https://news.example/b", "2026-10-08T10:00:00+00:00", "t1", "b")]);
    log.append(&[page("https://news.example/c", "2026-10-08T10:00:00+00:00", "t1", "c")]);
    store.delete(&CHANGES.seq_key(hole as u64)).unwrap();
    let mut settings = settings(root.join("work"));
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs_f64();
    let waited = compactor::cycle(&store, &settings, now).unwrap();
    assert_eq!((waited.through, waited.waiting), (1, true));
    settings.hole_wait_s = 0.0;
    let skipped = compactor::cycle(&store, &settings, now).unwrap();
    assert_eq!((skipped.through, skipped.skipped.clone(), skipped.waiting), (3, vec![hole], false));
    assert_eq!(text_of(&store, "https://news.example/c").as_deref(), Some("c"));
}

const DAY_S: f64 = 86_400.0;

fn now_s() -> f64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs_f64()
}

/// A log of one page a file, `a-1` to `a-<files>`, on a store the compactor starts empty at 0.
fn log_of(root: &std::path::Path, files: i64) -> LocalStore {
    let mut log = Log::new(root.join("bucket"));
    let store = LocalStore { root: root.join("bucket") };
    compactor::start_empty(&store, "current/", 0, 4).unwrap();
    for i in 1..=files {
        log.append(&[page(&format!("https://news.example/a-{i}"), "2026-10-08T10:00:00+00:00", "t1", &format!("text {i}"))]);
    }
    store
}

#[test]
fn change_files_that_expired_unread_are_passed_over_and_every_file_left_is_read() {
    let root = scratch("expired");
    let store = log_of(&root, 400);
    for seq in 1..=300u64 {
        store.delete(&CHANGES.seq_key(seq)).unwrap();
    }
    // Indexes that outlived their files, and a number never written among the files left.
    for seq in 295..=304 {
        store.delete(&format!("changes/dt=2026-10-08/{seq}.parquet")).unwrap();
    }
    store.delete(&CHANGES.seq_key(320)).unwrap();

    let settings = settings(root.join("work"));
    let now = now_s() + 2.0 * DAY_S;
    let passed = compactor::cycle(&store, &settings, now).unwrap();
    assert_eq!((passed.through, passed.expired.clone(), passed.waiting), (300, vec![(1, 300)], false));
    let read = compactor::cycle(&store, &settings, now).unwrap();
    assert_eq!((read.through, read.expired.clone(), read.skipped.clone(), read.rows), (400, vec![(301, 304)], vec![320], 95));
    assert_eq!(read.lag, Lag::CaughtUp);

    assert_eq!(text_of(&store, "https://news.example/a-304"), None);
    for i in [305, 319, 321, 400] {
        assert_eq!(text_of(&store, &format!("https://news.example/a-{i}")), Some(format!("text {i}")));
    }
}

#[test]
fn a_long_gap_is_waited_on_while_the_file_after_it_is_new() {
    let root = scratch("new-gap");
    let store = log_of(&root, 200);
    for seq in 2..=199u64 {
        store.delete(&CHANGES.seq_key(seq)).unwrap();
    }
    let report = compactor::cycle(&store, &settings(root.join("work")), now_s()).unwrap();
    assert_eq!((report.through, report.expired.clone(), report.waiting), (1, vec![], true));
}

#[test]
fn a_new_file_missing_behind_its_number_still_fails_the_cycle() {
    let root = scratch("lost-file");
    let store = log_of(&root, 3);
    store.delete("changes/dt=2026-10-08/2.parquet").unwrap();
    let error = compactor::cycle(&store, &settings(root.join("work")), now_s()).unwrap_err();
    assert!(format!("{error:#}").contains("change file 2"), "{error:#}");
    assert_eq!(compactor::load_manifests(&store, "current/", 4).unwrap()[0].through_seq, 0);
}

#[test]
fn a_log_expired_whole_leaves_the_state_as_it_is_and_new_files_are_read_after_it() {
    let root = scratch("expired-whole");
    let store = log_of(&root, 3);
    let settings = settings(root.join("work"));
    compactor::cycle(&store, &settings, now_s()).unwrap();
    std::fs::remove_dir_all(root.join("bucket/changes")).unwrap();
    let idle = compactor::cycle(&store, &settings, now_s()).unwrap();
    assert_eq!((idle.through, idle.rows, idle.lag), (3, 0, Lag::CaughtUp));
    assert_eq!(text_of(&store, "https://news.example/a-3").as_deref(), Some("text 3"));

    let mut log = Log { store: LocalStore { root: root.join("bucket") }, next: 500 };
    log.append(&[page("https://news.example/later", "2026-10-09T10:00:00+00:00", "t2", "later")]);
    let later = now_s() + DAY_S;
    compactor::cycle(&store, &settings, later).unwrap();
    compactor::cycle(&store, &settings, later).unwrap();
    assert_eq!(text_of(&store, "https://news.example/later").as_deref(), Some("later"));
}

#[test]
fn a_removal_between_two_versions_holds_whichever_cycles_the_rows_land_in() {
    let root = scratch("removal-between");
    let mut log = Log::new(root.join("bucket"));
    let store = LocalStore { root: root.join("bucket") };
    compactor::start_empty(&store, "current/", 0, 4).unwrap();
    let url = "https://news.example/refetched";
    let mut settings = settings(root.join("work"));
    log.append(&[page(url, "2026-10-08T10:00:00+00:00", "t1", "removed version")]);
    compactor::cycle(&store, &settings, 1_000.0).unwrap();
    log.append(&[removed(url)]);
    log.append(&[page(url, "2026-10-08T09:00:00+00:00", "t2", "fetched earlier, logged after")]);
    settings.merge_ratio = 100.0;
    settings.fanout = 100;
    let report = compactor::cycle(&store, &settings, 2_000.0).unwrap();
    assert_eq!(report.merged, 0, "read from the base and a delta");
    assert_eq!(text_of(&store, url).as_deref(), Some("fetched earlier, logged after"));
    settings.merge_ratio = 0.0;
    log.append(&[page("https://news.example/other", "2026-10-08T13:00:00+00:00", "t3", "x")]);
    compactor::cycle(&store, &settings, 3_000.0).unwrap();
    assert_eq!(text_of(&store, url).as_deref(), Some("fetched earlier, logged after"), "and once merged");
}

#[test]
fn small_deltas_combine_without_rewriting_the_base_and_a_removal_in_them_still_hides_the_base() {
    let root = scratch("combine");
    let mut log = Log::new(root.join("bucket"));
    let store = LocalStore { root: root.join("bucket") };
    compactor::start_empty(&store, "current/", 0, 4).unwrap();
    let urls: Vec<String> = (0..40).map(|i| format!("https://news.example/base-{i}")).collect();
    log.append(&urls.iter().map(|u| page(u, "2026-10-08T10:00:00+00:00", "t1", "first")).collect::<Vec<_>>());
    let mut settings = settings(root.join("work"));
    settings.fanout = 3;
    compactor::cycle(&store, &settings, 1_000.0).unwrap();
    let based: Vec<_> = compactor::load_manifests(&store, "current/", 4).unwrap().into_iter().map(|m| m.base.map(|b| b.key)).collect();

    let (changed, gone) = (&urls[0], &urls[1]);
    let shard = shard_of(&page_key(changed).unwrap()).unwrap();
    log.append(&[page(changed, "2026-10-08T11:00:00+00:00", "t2", "second")]);
    compactor::cycle(&store, &settings, 2_000.0).unwrap();
    log.append(&[removed(gone)]);
    compactor::cycle(&store, &settings, 3_000.0).unwrap();
    for i in 0..3 {
        log.append(&[page(changed, &format!("2026-10-08T0{i}:00:00+00:00"), "t3", "older fetch")]);
        compactor::cycle(&store, &settings, 4_000.0 + f64::from(i)).unwrap();
    }
    let manifests = compactor::load_manifests(&store, "current/", 4).unwrap();
    assert_eq!(manifests.iter().map(|m| m.base.clone().map(|b| b.key)).collect::<Vec<_>>(), based, "no base rewritten");
    assert!(manifests[shard].deltas.iter().any(|d| d.level == 1), "the shard's small deltas were combined");
    assert!(manifests.iter().all(|m| m.deltas.iter().filter(|d| d.level == 0).count() < 3));
    assert_eq!(text_of(&store, changed).as_deref(), Some("second"));
    assert_eq!(text_of(&store, gone), None);
    assert_eq!(text_of(&store, &urls[2]).as_deref(), Some("first"));
}

#[test]
fn a_withdrawn_task_s_row_logged_after_its_take_back_stays_out_until_the_base_is_rewritten_past_it() {
    let root = scratch("late-row");
    let mut log = Log::new(root.join("bucket"));
    let store = LocalStore { root: root.join("bucket") };
    compactor::start_empty(&store, "current/", 0, 4).unwrap();
    let (first, late, kept) = ("https://news.example/first", "https://news.example/late", "https://news.example/kept");
    let based: Vec<Change> = [first, late, kept].iter().map(|u| page(u, "2026-10-08T09:00:00+00:00", "t0", "older")).collect();
    log.append(&based);
    let mut settings = settings(root.join("work"));
    compactor::cycle(&store, &settings, 500.0).unwrap();
    log.append(&[page(first, "2026-10-08T10:00:00+00:00", "t5", "t5's"), page(kept, "2026-10-08T10:00:00+00:00", "t1", "kept")]);
    log.append(&[Change::task_withdrawn("t5", "2026-10-08T11:00:00+00:00")]);
    let late_seq = log.append(&[page(late, "2026-10-08T10:30:00+00:00", "t5", "t5's, published late")]);
    compactor::cycle(&store, &settings, 1_000.0).unwrap();
    assert_eq!((text_of(&store, first), text_of(&store, late).as_deref()), (None, Some("older")), "the late row never happened");
    let listed = compactor::load_withdrawn(&store, "current/").unwrap().tasks["t5"];
    assert_eq!((listed.seq, listed.last), (late_seq - 1, late_seq));

    settings.merge_ratio = 100.0;
    log.append(&[page("https://news.example/other", "2026-10-08T12:00:00+00:00", "t6", "x")]);
    compactor::cycle(&store, &settings, 2_000.0).unwrap();
    assert!(compactor::load_withdrawn(&store, "current/").unwrap().tasks.contains_key("t5"), "kept while a base may still hold its rows");

    settings.merge_ratio = 0.0;
    log.append(&[first, late, kept].iter().map(|u| page(u, "2026-10-08T13:00:00+00:00", "t7", "t7's")).collect::<Vec<_>>());
    compactor::cycle(&store, &settings, 3_000.0).unwrap();
    assert!(!compactor::load_withdrawn(&store, "current/").unwrap().tasks.contains_key("t5"), "every base rewritten past its last row");
    assert_eq!(text_of(&store, late).as_deref(), Some("t7's"));
}

#[test]
fn the_compacted_state_matches_a_plain_fold_of_the_log_through_combines_rewrites_and_take_backs() {
    let root = scratch("fold");
    let mut log = Log::new(root.join("bucket"));
    let store = LocalStore { root: root.join("bucket") };
    compactor::start_empty(&store, "current/", 0, 4).unwrap();
    let mut settings = settings(root.join("work"));
    (settings.fanout, settings.merge_ratio) = (2, 3.0);
    let url = |i: usize| format!("https://news.example/fold-{i}");
    for round in 0..8usize {
        let task = format!("t{round}");
        let mut changes: Vec<Change> = (0..30)
            .map(|i| page(&url((i * 7 + round * 3) % 60), &format!("2026-10-08T{:02}:00:00+00:00", 10 + (round + i) % 9), &task, &format!("{task}-{i}")))
            .collect();
        changes.push(removed(&url(round * 5)));
        if round == 5 {
            changes.push(Change::task_withdrawn("t3", "2026-10-08T15:00:00+00:00"));
            changes.push(page(&url(59), "2026-10-08T23:00:00+00:00", "t3", "late"));
        }
        log.append(&changes);
        compactor::cycle(&store, &settings, 1_000.0 * round as f64).unwrap();
    }
    let compared = compactor::compare_log(&store, "current/", &(0..SHARDS), 4).unwrap();
    assert!(compared.log_pages > 20);
    assert_eq!((compared.missing, compared.extra, compared.other_version), (vec![], vec![], vec![]));
}

#[test]
fn a_take_back_takes_down_only_the_version_that_stands() {
    let row = |task: &str, seq: i64, fetched_at: &str| {
        let record = record("https://news.example/one", fetched_at, task, task);
        PageRow { key: page_key(&record.url).unwrap(), removed: false, change_seq: seq, version: record_version(&record), published_at: String::new(), record }
    };
    let rows = vec![row("t1", 2, "2026-10-08T17:00:00+00:00"), row("t2", 3, "2026-10-08T18:00:00+00:00"), row("t3", 4, "2026-10-08T10:00:00+00:00")];
    let withdrawn: Withdrawals = [("t3".to_string(), 6)].into();
    let standing = current::merge(rows.clone(), &withdrawn, false);
    assert_eq!(standing.iter().map(|r| r.record.task_id.as_str()).collect::<Vec<_>>(), ["t2"], "t3 never stood, so its take-back hides nothing");
    let withdrawn: Withdrawals = [("t2".to_string(), 6)].into();
    assert!(current::merge(rows.clone(), &withdrawn, false).is_empty(), "t2 stood: the page is down until fetched again");
    let mut later = rows;
    later.push(row("t4", 7, "2026-10-08T09:00:00+00:00"));
    assert_eq!(current::merge(later, &withdrawn, false)[0].record.task_id, "t4", "a fetch logged after the take-back stands again");
}

fn record_of(store: &dyn Store, url: &str) -> Option<Record> {
    compactor::lookup(store, "current/", &page_key(url).unwrap()).unwrap().map(|row| row.record)
}

/// A file as written before the v2 columns existed.
fn without_v2_columns(file: Vec<u8>) -> Vec<u8> {
    let batches: Vec<RecordBatch> = ParquetRecordBatchReaderBuilder::try_new(Bytes::from(file)).unwrap().build().unwrap().map(Result::unwrap).collect();
    let schema = batches[0].schema();
    let kept: Vec<usize> = (0..schema.fields().len()).filter(|&i| !ROW_COLUMNS_V2.contains(&schema.field(i).name().as_str())).collect();
    assert_eq!(kept.len(), schema.fields().len() - ROW_COLUMNS_V2.len());
    let mut out = Vec::new();
    let mut writer = ArrowWriter::try_new(&mut out, Arc::new(schema.project(&kept).unwrap()), None).unwrap();
    for batch in batches {
        writer.write(&batch.project(&kept).unwrap()).unwrap();
    }
    writer.close().unwrap();
    out
}

#[test]
fn a_log_of_v1_and_v2_pages_folds_by_fetch_time_and_the_compactor_keeps_every_v2_field() {
    let root = scratch("mixed");
    let mut log = Log::new(root.join("bucket"));
    let store = LocalStore { root: root.join("bucket") };
    compactor::start_empty(&store, "current/", 0, 4).unwrap();
    let (a, b, c, d) = ("https://news.example/a", "https://news.example/b", "https://news.example/c", "https://news.example/d");
    let at = |hour: u32| format!("2026-10-23T{hour:02}:00:00+00:00");
    log.append(&[page(a, &at(10), "t1", "v1 a"), v2_page(b, &at(10), "t1", "# v2 b"), page(c, &at(12), "t1", "v1 c")]);
    log.append(&[v2_page(a, &at(11), "t2", "# v2 a"), page(b, &at(9), "t2", "older v1 b"), v2_page(c, &at(11), "t2", "# older v2 c")]);
    let settings = settings(root.join("work"));
    compactor::cycle(&store, &settings, 1_000.0).unwrap();
    let manifests = compactor::load_manifests(&store, "current/", 4).unwrap();
    assert!(manifests.iter().all(|m| m.deltas.is_empty()) && manifests.iter().any(|m| m.base.is_some()), "the first cycle writes bases only");
    assert_eq!(record_of(&store, a), Some(v2_record(a, &at(11), "t2", "# v2 a")), "a later v2 fetch wins, with every v2 field");
    assert_eq!(record_of(&store, b), Some(v2_record(b, &at(10), "t1", "# v2 b")), "an older v1 fetch logged later does not win");
    assert_eq!(record_of(&store, c), Some(record(c, &at(12), "t1", "v1 c")), "a later v1 fetch wins over a v2 one");

    log.append(&[v2_page(d, &at(13), "t3", "# v2 d"), page(a, &at(14), "t3", "v1 a again")]);
    compactor::cycle(&store, &settings, 2_000.0).unwrap();
    let manifests = compactor::load_manifests(&store, "current/", 4).unwrap();
    assert!(manifests.iter().any(|m| !m.deltas.is_empty()), "the second cycle writes deltas");
    assert_eq!(record_of(&store, d), Some(v2_record(d, &at(13), "t3", "# v2 d")), "a delta keeps every v2 field");
    assert_eq!(record_of(&store, a), Some(record(a, &at(14), "t3", "v1 a again")), "a v1 page is v1 again, nothing of the v2 one left");
    let compared = compactor::compare_log(&store, "current/", &(0..SHARDS), 4).unwrap();
    assert_eq!((compared.log_pages, compared.missing, compared.extra, compared.other_version), (4, vec![], vec![], vec![]));
}

#[test]
fn files_written_before_the_v2_columns_read_as_v1_and_merge_with_v2_rows() {
    let v1 = page("https://news.example/old", "2026-10-08T10:00:00+00:00", "t1", "old");
    let old_log = without_v2_columns(changes::encode(std::slice::from_ref(&v1)).unwrap());
    let rows = current::decode_changes(Bytes::from(old_log), 4).unwrap();
    let ChangeRow::Page(old) = &rows[0] else { panic!("a page") };
    let Body::Page { record, version } = &v1.body else { panic!("a page") };
    assert_eq!((&old.record, &old.version), (record.as_ref(), version), "an old change file reads as the v1 record it held");

    let written = changes::encode(&[v1.clone(), v2_page("https://news.example/new", "2026-10-23T12:00:00+00:00", "t2", "# new")]).unwrap();
    let batch = ParquetRecordBatchReaderBuilder::try_new(Bytes::from(written)).unwrap().build().unwrap().next().unwrap().unwrap();
    for name in ROW_COLUMNS_V2 {
        assert_eq!(batch.column_by_name(name).unwrap().null_count(), 1, "{name}: null for the v1 page only");
    }

    let base = without_v2_columns(current::encode(&[*old.clone()]).unwrap());
    let ChangeRow::Page(new) =
        current::decode_changes(Bytes::from(changes::encode(&[v2_page("https://news.example/new", "2026-10-23T12:00:00+00:00", "t2", "# new")]).unwrap()), 5)
            .unwrap()
            .remove(0)
    else {
        panic!("a page")
    };
    let delta = current::encode(&[*new.clone()]).unwrap();
    let (merged, count) = current::merge_files(vec![Bytes::from(base), Bytes::from(delta)], &Withdrawals::new(), false).unwrap();
    assert_eq!(count, 2);
    let merged = current::decode(Bytes::from(merged)).unwrap();
    let by_url = |url: &str| merged.iter().find(|row| row.record.url == url).unwrap().clone();
    assert_eq!(by_url("https://news.example/old"), *old.clone());
    assert_eq!(by_url("https://news.example/new"), *new);
}

/// `count` page URLs in each of the first `shards` shards that hold that many.
fn urls_by_shard(shards: usize, count: usize) -> Vec<(usize, Vec<String>)> {
    let mut by_shard: std::collections::BTreeMap<usize, Vec<String>> = std::collections::BTreeMap::new();
    for i in 0..20_000 {
        let url = format!("https://news.example/spread-{i}");
        by_shard.entry(shard_of(&page_key(&url).unwrap()).unwrap()).or_default().push(url);
    }
    by_shard.into_iter().filter(|(_, urls)| urls.len() >= count).take(shards).map(|(shard, urls)| (shard, urls[..count].to_vec())).collect()
}

fn delta(level: u32, rows: u64) -> current::FileRef {
    current::FileRef { key: format!("d{level}-{rows}"), rows, bytes: rows, through_seq: 1, level }
}

#[test]
fn combinings_and_base_rewrites_each_have_their_own_budget_and_combinings_run_first() {
    let budget = |merges_per_cycle: usize, combines_per_cycle: usize| Settings {
        merge_ratio: 1.0,
        fanout: 3,
        merges_per_cycle,
        combines_per_cycle,
        ..Settings::default()
    };
    let shard = |shard: usize, base_rows: u64, deltas: Vec<current::FileRef>| current::Manifest {
        shard,
        base: Some(current::FileRef { key: format!("base-{shard}"), rows: base_rows, ..current::FileRef::default() }),
        deltas,
        ..current::Manifest::default()
    };
    let manifests = vec![
        shard(0, 100, vec![delta(0, 60), delta(0, 50)]),
        shard(1, 100, vec![delta(0, 1); 3]),
        shard(2, 100, vec![delta(0, 1); 9]),
        shard(3, 100, vec![delta(0, 1); 5]),
        shard(4, 100, vec![delta(0, 120)]),
        shard(5, 100, vec![delta(1, 1), delta(1, 1), delta(1, 1), delta(0, 1)]),
        shard(6, 100, vec![]),
        shard(7, 100, vec![delta(0, 40), delta(0, 40), delta(0, 40)]),
    ];
    let due =
        |settings: &Settings| -> Vec<(usize, Option<u32>)> { compactor::due_rewrites(&manifests, settings).into_iter().map(|r| (r.shard, r.level)).collect() };
    assert_eq!(due(&budget(2, 2)), [(2, Some(0)), (3, Some(0)), (4, None), (7, None)], "most files to combine first, then most delta rows");
    assert_eq!(due(&budget(100, 100)), [(2, Some(0)), (3, Some(0)), (1, Some(0)), (5, Some(1)), (4, None), (7, None), (0, None)]);
    assert_eq!(due(&budget(3, 0)), [(4, None), (7, None), (0, None)], "with no combine budget, base rewrites take the slots first");
    assert_eq!(due(&budget(5, 0)), [(4, None), (7, None), (0, None), (2, Some(0)), (3, Some(0))], "and combinings the rest, most delta rows first");
}

#[test]
fn deltas_are_combined_in_a_cycle_whose_base_rewrites_are_capped() {
    let root = scratch("budgets");
    let mut log = Log::new(root.join("bucket"));
    let store = LocalStore { root: root.join("bucket") };
    compactor::start_empty(&store, "current/", 0, 4).unwrap();
    let spread = urls_by_shard(4, 12);
    let (rewritten, combined) = spread.split_at(2);
    let first = |urls: &[String]| urls[..6].iter().map(|u| page(u, "2026-10-08T10:00:00+00:00", "t1", "first")).collect::<Vec<_>>();
    log.append(&spread.iter().flat_map(|(_, urls)| first(urls)).collect::<Vec<_>>());
    let mut settings = settings(root.join("work"));
    (settings.merge_ratio, settings.merges_per_cycle) = (1.0, 64);
    assert_eq!(compactor::cycle(&store, &settings, 1_000.0).unwrap().merged, 4, "every shard starts from a base");

    (settings.fanout, settings.merges_per_cycle, settings.combines_per_cycle) = (2, 1, 100);
    for round in 0..2 {
        let mut changes: Vec<Change> = Vec::new();
        for (_, urls) in rewritten {
            changes.extend(urls[6..].iter().map(|u| page(u, &format!("2026-10-08T11:0{round}:00+00:00"), "t2", &format!("new {round}"))));
        }
        for (_, urls) in combined {
            changes.push(page(&urls[0], &format!("2026-10-08T1{}:00:00+00:00", 2 + round), "t3", &format!("update {round}")));
        }
        log.append(&changes);
        let report = compactor::cycle(&store, &settings, 2_000.0 + round as f64).unwrap();
        assert_eq!(report.merged, 1, "round {round}: one base rewrite a cycle");
        assert_eq!(report.combined, round * 2, "round {round}: both shards with two small deltas are combined");
    }
    let manifests = compactor::load_manifests(&store, "current/", 4).unwrap();
    for (shard, urls) in combined {
        assert_eq!(manifests[*shard].deltas.iter().map(|d| d.level).collect::<Vec<_>>(), [1]);
        assert_eq!(text_of(&store, &urls[0]).as_deref(), Some("update 1"));
        assert_eq!(text_of(&store, &urls[1]).as_deref(), Some("first"));
    }
    for (_, urls) in rewritten {
        assert_eq!(text_of(&store, &urls[11]).as_deref(), Some("new 1"));
    }
}

#[test]
fn a_cycle_reports_how_old_the_oldest_change_file_it_has_not_read_is() {
    let root = scratch("lag");
    let mut log = Log::new(root.join("bucket"));
    let store = LocalStore { root: root.join("bucket") };
    compactor::start_empty(&store, "current/", 0, 4).unwrap();
    for i in 0..3 {
        log.append(&[page(&format!("https://news.example/lag-{i}"), "2026-10-08T10:00:00+00:00", "t1", "x")]);
    }
    let written = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs_f64();
    let mut settings = settings(root.join("work"));
    settings.files_per_cycle = 1;
    let later = written + 6.0 * 86_400.0;
    let Lag::Behind(lag) = compactor::cycle(&store, &settings, later).unwrap().lag else { panic!("two files unread") };
    assert!((lag - 6.0 * 86_400.0).abs() < 600.0, "{lag}");
    assert!(lag > settings.lag_warn_s);
    settings.files_per_cycle = 10;
    assert_eq!(compactor::cycle(&store, &settings, later).unwrap().lag, Lag::CaughtUp, "every file read");

    log.store.put(&CHANGES.latest_key(), Bytes::from("{\"seq\": 200}")).unwrap();
    let report = compactor::cycle(&store, &settings, later).unwrap();
    assert!(report.waiting);
    assert!(matches!(report.lag, Lag::Unknown(_)), "behind, with no later file to date it: {:?}", report.lag);
}

#[test]
fn a_failed_rewrite_leaves_its_shard_as_it_was_and_the_cycle_goes_on() {
    let root = scratch("failed-rewrite");
    let mut log = Log::new(root.join("bucket"));
    let store = LocalStore { root: root.join("bucket") };
    compactor::start_empty(&store, "current/", 0, 4).unwrap();
    let spread = urls_by_shard(2, 8);
    log.append(&spread.iter().flat_map(|(_, urls)| urls.iter().map(|u| page(u, "2026-10-08T10:00:00+00:00", "t1", "first"))).collect::<Vec<_>>());
    let mut settings = settings(root.join("work"));
    (settings.merge_ratio, settings.merges_per_cycle) = (1.0, 64);
    compactor::cycle(&store, &settings, 1_000.0).unwrap();
    (settings.fanout, settings.combines_per_cycle) = (2, 100);
    let ((broken, broken_urls), (fine, fine_urls)) = (&spread[0], &spread[1]);
    log.append(&[page(&broken_urls[0], "2026-10-08T11:00:00+00:00", "t2", "second"), page(&fine_urls[0], "2026-10-08T11:00:00+00:00", "t2", "second")]);
    compactor::cycle(&store, &settings, 2_000.0).unwrap();
    let lost = compactor::load_manifests(&store, "current/", 4).unwrap()[*broken].deltas[0].key.clone();
    store.delete(&lost).unwrap();

    let seq = log.append(&[page(&broken_urls[1], "2026-10-08T12:00:00+00:00", "t3", "third"), page(&fine_urls[1], "2026-10-08T12:00:00+00:00", "t3", "third")]);
    let report = compactor::cycle(&store, &settings, 3_000.0).unwrap();
    assert_eq!((report.through, report.combined, report.failed.len()), (seq, 1, 1));
    assert!(report.failed[0].starts_with(&format!("shard {broken} ")), "{:?}", report.failed);
    let manifests = compactor::load_manifests(&store, "current/", 4).unwrap();
    assert_eq!(manifests[*broken].deltas.iter().map(|d| d.level).collect::<Vec<_>>(), [0, 0], "its deltas as they were, plus the cycle's");
    assert_eq!(manifests[*fine].deltas.iter().map(|d| d.level).collect::<Vec<_>>(), [1]);
    assert!(manifests.iter().all(|m| m.through_seq == seq), "every shard moved past the cycle's files");
    assert_eq!(text_of(&store, &fine_urls[1]).as_deref(), Some("third"));
}

#[test]
fn a_retired_file_that_cannot_be_deleted_stays_listed_and_goes_on_a_later_cycle() {
    let root = scratch("failed-delete");
    let mut log = Log::new(root.join("bucket"));
    let store = LocalStore { root: root.join("bucket") };
    compactor::start_empty(&store, "current/", 0, 4).unwrap();
    let url = "https://news.example/one";
    let shard = shard_of(&page_key(url).unwrap()).unwrap();
    let mut settings = settings(root.join("work"));
    settings.merge_ratio = 1.0;
    log.append(&[page(url, "2026-10-08T10:00:00+00:00", "t1", "v1")]);
    compactor::cycle(&store, &settings, 1_000.0).unwrap();
    let retired = compactor::load_manifests(&store, "current/", 4).unwrap()[shard].retired[0].key.clone();
    let path = root.join("bucket").join(&retired);
    std::fs::remove_file(&path).unwrap();
    std::fs::create_dir_all(path.join("blocking")).unwrap();

    log.append(&[page(url, "2026-10-08T11:00:00+00:00", "t2", "v2")]);
    let report = compactor::cycle(&store, &settings, 1_000.0 + 3_600.0).unwrap();
    assert_eq!(report.delete_failed, 1);
    assert!(compactor::load_manifests(&store, "current/", 4).unwrap()[shard].retired.iter().any(|r| r.key == retired), "kept to try again");
    assert_eq!(text_of(&store, url).as_deref(), Some("v2"));

    std::fs::remove_dir_all(&path).unwrap();
    log.append(&[page("https://news.example/two", "2026-10-08T12:00:00+00:00", "t3", "x")]);
    let report = compactor::cycle(&store, &settings, 1_000.0 + 7_200.0).unwrap();
    assert_eq!(report.delete_failed, 0);
    assert!(!compactor::load_manifests(&store, "current/", 4).unwrap()[shard].retired.iter().any(|r| r.key == retired));
}

#[test]
fn a_wall_fetched_after_a_page_leaves_the_page_standing_and_a_later_page_replaces_both() {
    let row = |task: &str, seq: i64, fetched_at: &str, title: &str, text: &str| {
        let mut record = record("https://docs.example/api", fetched_at, task, text);
        record.title = title.to_string();
        PageRow { key: page_key(&record.url).unwrap(), removed: false, change_seq: seq, version: record_version(&record), published_at: String::new(), record }
    };
    let good = row("t1", 2, "2026-12-01T00:00:00+00:00", "API", &"The API lists every call with its arguments and return values. ".repeat(10));
    let wall = row("t2", 3, "2026-12-07T00:00:00+00:00", "Making sure you're not a bot!", "Making sure you're not a bot!\nProtected by Anubis From Techaro.");
    let gone = row("t3", 4, "2026-12-08T00:00:00+00:00", "404 Not Found", "Page not found.");
    let none = Withdrawals::new();
    assert_eq!(current::merge(vec![good.clone(), wall.clone()], &none, false)[0].record.task_id, "t1", "the wall leaves the page");
    assert_eq!(current::merge(vec![wall.clone()], &none, false)[0].record.task_id, "t2", "a wall with nothing before it stands");
    let both = current::merge(vec![good.clone(), wall.clone()], &none, false);
    let mut later = both;
    later.push(gone.clone());
    assert_eq!(current::merge(later, &none, false)[0].record.task_id, "t3", "a page saying it is gone still replaces it");
    let withdrawn: Withdrawals = [("t1".to_string(), 5)].into();
    assert!(current::merge(vec![good, wall], &withdrawn, false).is_empty(), "the standing page's take-back takes it down, as before");
}

#[test]
fn the_compacted_state_matches_a_plain_fold_of_a_log_with_walls() {
    let root = scratch("fold-walls");
    let mut log = Log::new(root.join("bucket"));
    let store = LocalStore { root: root.join("bucket") };
    compactor::start_empty(&store, "current/", 0, 4).unwrap();
    let mut settings = settings(root.join("work"));
    (settings.fanout, settings.merge_ratio) = (2, 3.0);
    let url = |i: usize| format!("https://docs.example/fold-{i}");
    for round in 0..8usize {
        let task = format!("t{round}");
        let mut changes: Vec<Change> = (0..30)
            .map(|i| {
                let text = if (i + round) % 3 == 0 { "Making sure you're not a bot!\nProtected by Anubis From Techaro.".to_string() } else { format!("{task}-{i}") };
                page(&url((i * 7 + round * 3) % 40), &format!("2026-10-08T{:02}:00:00+00:00", 10 + (round + i) % 9), &task, &text)
            })
            .collect();
        changes.push(removed(&url(round * 5)));
        if round == 5 {
            changes.push(Change::task_withdrawn("t3", "2026-10-08T15:00:00+00:00"));
        }
        log.append(&changes);
        compactor::cycle(&store, &settings, 1_000.0 * round as f64).unwrap();
    }
    let compared = compactor::compare_log(&store, "current/", &(0..SHARDS), 4).unwrap();
    assert!(compared.log_pages > 20);
    assert_eq!((compared.missing, compared.extra, compared.other_version), (vec![], vec![], vec![]));
}
