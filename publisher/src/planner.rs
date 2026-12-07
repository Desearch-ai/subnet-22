//! The planner: follows the change log and turns published pages that need a vector into embed inputs for the task API, within an hourly embed task budget and the room the API gives.

use std::collections::{btree_map, BTreeMap, HashMap, HashSet, VecDeque};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex, RwLock};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use arrow_array::{ArrayRef, Int32Array, LargeStringArray, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use bytes::Bytes;
use desearch::feeds::{Feed, BULK, CHANGES};
use desearch::hotkey::{auth_headers, Hotkey};
use desearch::r2::{self, Bucket, PARQUET};
use desearch::time::utc_day;
use futures::{stream, FutureExt, StreamExt, TryStreamExt};
use parquet::arrow::ArrowWriter;
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::properties::WriterProperties;
use redis::aio::ConnectionManager;
use redis::{AsyncCommands, Script};
use rocksdb::{BlockBasedOptions, DBCompressionType, DBIteratorWithThreadMode, IteratorMode, Options, ReadOptions, WriteBatch, DB};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use tokio::runtime::Handle;
use tokio::sync::{mpsc, watch};
use tokio::task::JoinHandle;

use crate::backfill::{ShardReader, READ_BYTES_AT_ONCE};
use crate::clean::{self, Levels, Tables};
use crate::current::{decode_changes, ChangeRow, PageRow, BULK_ORDER, SHARDS};
use crate::lang;
use crate::records::{iso, parse_iso, Record, EXTRACTION_V2};
use crate::service::now_us;
use crate::set::{iso_date, url_date, Admitted, Class, Refusal, Set};

/// How a page becomes texts; any change to what a recipe's texts hold is a new recipe, so every page is embedded again.
pub const RECIPE_V1: &str = "page-v1";
/// For v2 texts, which are markdown.
pub const RECIPE_V2: &str = "page-v2";
pub const RECIPES: [&str; 2] = [RECIPE_V1, RECIPE_V2];
/// The recipes planned; pages of any other keep the vectors they have.
pub const PLANNED_RECIPES: [&str; 1] = [RECIPE_V2];
pub const PAGE: &str = "page";
pub const PASSAGE: &str = "passage";
/// Enough for the model's 2,048 tokens; the model server cuts the rest.
const PAGE_CHARS: usize = 10_000;
/// A planned page whose template lines in its page text changed by this share of it since is planned again.
const RESTRIP_SHARE: f64 = 0.1;
/// A page longer than this also gets passages, when its type is one that has them.
const PASSAGES_FROM_CHARS: usize = 2_000;
/// The page types that get passages; None for every type.
const PASSAGE_TYPES_V1: Option<&[&str]> = Some(&["article"]);
const PASSAGE_TYPES_V2: Option<&[&str]> = None;
const PASSAGE_MIN_CHARS: usize = 600;
const PASSAGE_MAX_CHARS: usize = 1_500;
const MAX_PASSAGES_V1: usize = 16;
const MAX_PASSAGES_V2: usize = 32;
/// Passages a page of a reference site gets at most while the passage lane is on, so a long article is covered to its end.
const MAX_PASSAGES_REFERENCE: usize = 1_024;
/// Passages a page the passage lane plans has, for its hand-over pace: fewer than the ~14 a Wikipedia article has, so the pace never holds the lane back.
const PASSAGES_A_PAGE: f64 = 8.0;
/// Failed reads of one bulk file in a row after which the passage lane goes on to the next.
const PASSAGE_FILE_TRIES: u32 = 3;
/// The page type the bulk lane gives papers, whose parts stop at `MAX_PASSAGES_PAPER`.
pub const PAPER: &str = "paper";
const MAX_PASSAGES_PAPER: usize = 4;
const FENCE: &str = "```";
/// The task API's list of inputs waiting for a round.
pub const EMBED_INPUTS: &str = "embed:inputs";
/// Inputs whose task the API dropped after its last attempt.
pub const EMBED_DROPPED: &str = "embed:dropped";
const CURSOR: &[u8] = b"cursor";
/// The last bulk file whose pages are all saved; a restart reads the bulk feed after it.
const BULK_CURSOR: &[u8] = b"bulk-cursor";
const PASSAGE_CURSOR: &[u8] = b"passage-cursor";
/// A bulk file number the lane found not indexed, and the Unix time it first did, `<number>\t<time>`.
const BULK_HOLE: &[u8] = b"bulk-hole";
const BULK_REPLAN: &str = "bulk-replan/";
/// Bulk-feed versions the lane read again and left unplanned, by page key: their file's number, for the backfill to plan.
const BULK_LEFT: &str = "bulk-left/";
/// Bulk files read in one pass at most.
const BULK_FILES_PER_PASS: usize = 4;
/// How many pages wait, kept with every change to them.
const WAITING_COUNT: &[u8] = b"waiting-count";
/// The backfill's shard and the last key of it planned or passed by, `<shard>\t<key>`.
const BACKFILL: &[u8] = b"backfill";
/// Pages a backfill slice reads at most, for each it may plan.
const READS_PER_PLANNED: usize = 4;
/// `current/` shards in a row that one index shard holds.
const CURRENT_SHARDS_PER_INDEX_SHARD: usize = 64;
/// Pages read ahead from `current/` waiting for budget and room.
const BACKFILL_AHEAD: usize = 49_152;
/// How long a pass waits for the backfill's reader before going on.
const BACKFILL_WAIT: Duration = Duration::from_millis(500);
/// Failed reads of one shard in a row after which the backfill goes on to the next.
const SHARD_TRIES: u32 = 3;
const RANGES_AT_ONCE: usize = 128;
/// Kept past any input's wait for room, so a push tried again after a crash is not pushed twice.
const PUSHED_TTL_S: u64 = 2 * 86_400;

/// Pushes an input once, however often it is tried.
static PUSH: LazyLock<Script> =
    LazyLock::new(|| Script::new("if redis.call('SET', KEYS[2], '1', 'NX', 'EX', ARGV[2]) then redis.call('RPUSH', KEYS[1], ARGV[1]) return 1 end return 0"));
/// Set once every domain's count of planned pages has been built from the planned keys.
const SITES_COUNTED: &[u8] = b"sites-counted";
/// The crawl list's caps are crawl caps, three pages crawled for each one the index keeps.
const CRAWL_PER_INDEX: u64 = 3;
const ROOM_TIMEOUT: Duration = Duration::from_secs(20);
/// After an answer that left inputs waiting, a slow one or none, inputs are held this long before the API is asked again mid-pass.
const ROOM_RETRY: Duration = Duration::from_secs(30);
const ROOM_SLOW: Duration = Duration::from_secs(2);
/// Waits before asking again after a failed room question, before it is left for `ROOM_RETRY`.
const ROOM_TRIES: [Duration; 2] = [Duration::from_secs(1), Duration::from_secs(2)];
const FILES_PER_PASS: usize = 64;
/// Change files this large or larger are fetched in ranges of `RANGE_BYTES`, `RANGES_PER_FILE` at once.
const RANGED_FROM_BYTES: u64 = 16 << 20;
const RANGE_BYTES: u64 = 8 << 20;
const RANGES_PER_FILE: usize = 8;
/// Ranges of change files fetched at once across every file, so each keeps the pace its read timeout needs.
const RANGES_IN_FLIGHT: usize = 32;
static RANGES: LazyLock<tokio::sync::Semaphore> = LazyLock::new(|| tokio::sync::Semaphore::new(RANGES_IN_FLIGHT));
/// Set when no page waits without a change file to plan it from.
const WAITING_NUMBERED: &[u8] = b"waiting-numbered";
const UNWAIT_BATCH: i64 = 100_000;
/// A set older than this is warned about, as its pull may have stopped.
const SET_STALE: Duration = Duration::from_secs(2 * 86_400);
const SET_WARN_EVERY: Duration = Duration::from_secs(3600);
/// Change files of waiting pages read a pass, so a backlog of them cannot hold up the log.
const REPLAN_FILES_PER_PASS: usize = 64;
const CLASSES: usize = Class::ALL.len();
/// The budgets' banked pages and when they were kept, `<unix time>\t<budget>\t<bulk>\t<hand-over>`, so a restart goes on at the pace it left.
const BUDGETS: &[u8] = b"budgets";
/// The backfill's class: it reads `current/` for the pages of sites of this class and better.
const BACKFILL_CLASS: &[u8] = b"backfill-class";
/// Class keys a search for a page to let go of reads past at most, each one a page no longer waiting.
const EVICT_SCAN: usize = 10_000;
/// How long a starting planner waits for the one it replaces to let go of the state; a deploy may start it first.
const LOCK_WAIT: Duration = Duration::from_secs(180);
/// Each failed open starts a new RocksDB info log, so tries are kept few.
const LOCK_RETRY: Duration = Duration::from_secs(5);
/// Budget left unspent, while the log brought too little or the API had no room, is kept up to this much, so a planner held back never plans or hands over a backlog at once.
const BUDGET_BANKED: Duration = Duration::from_secs(120);
/// A page budget set to this is no ceiling under the task budget.
pub const NO_CEILING: f64 = 1e12;
/// The task budget's banked tasks and when they were kept, `<unix time>\t<crawl>\t<bulk>`.
const TASK_BUDGETS: &[u8] = b"task-budgets";

pub static INPUT_SCHEMA: LazyLock<SchemaRef> = LazyLock::new(|| {
    let text = |name: &str| Field::new(name, DataType::Utf8, false);
    Arc::new(Schema::new(vec![
        text("text_id"),
        text("page_key"),
        text("url"),
        text("content_sha1"),
        text("kind"),
        Field::new("index", DataType::Int32, false),
        Field::new("text", DataType::LargeUtf8, false),
        text("recipe"),
    ]))
});

/// One text to embed and where it sits in its page.
#[derive(Clone, Debug, PartialEq)]
pub struct Text {
    pub text_id: String,
    pub kind: &'static str,
    pub index: i32,
    pub text: String,
}

/// The recipe that reads a page's text, by the extraction that wrote it; None for an extraction no recipe reads.
pub fn recipe_of(record: &Record) -> Option<&'static str> {
    match record.extraction.as_deref() {
        None => Some(RECIPE_V1),
        Some(EXTRACTION_V2) => Some(RECIPE_V2),
        Some(_) => None,
    }
}

/// The texts of one page by its recipe: its page text, and the passages of a long page of a type that has them, each led by the title and its section's heading.
pub fn texts(key: &str, record: &Record) -> Vec<Text> {
    texts_of(key, record, &Cleaned::of(record, None), MAX_PASSAGES_V2)
}

/// A v2 page's text without its site's template lines, and how much of its page text they were.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Cleaned {
    pub body: String,
    /// Characters of the page text, as the model reads it, before stripping.
    pub window: usize,
    /// Characters of template lines within that page text.
    pub stripped: usize,
    /// Whether the page's site had a table.
    pub tabled: bool,
}

impl Cleaned {
    pub fn of(record: &Record, table: Option<&dyn Levels>) -> Cleaned {
        let body = body_v2(record);
        let drop = clean::template_lines(table, body, record.title.trim());
        let head = joined(record, "").chars().count();
        let (mut at, mut stripped, mut kept) = (head, 0, Vec::new());
        for (line, dropped) in body.split('\n').zip(drop) {
            let chars = line.chars().count() + 1;
            if dropped {
                stripped += chars.min(PAGE_CHARS.saturating_sub(at));
            } else {
                kept.push(line);
            }
            at += chars;
        }
        Cleaned { body: kept.join("\n"), window: at.min(PAGE_CHARS), stripped, tabled: table.is_some() }
    }

    /// Whether the page text changed enough since it was planned with `stripped` characters of template lines, none when planned without its site's table.
    pub fn changed_since(&self, stripped: Option<usize>) -> bool {
        let stripped = stripped.unwrap_or(0);
        self.stripped != stripped && self.stripped.abs_diff(stripped) as f64 >= RESTRIP_SHARE * self.window as f64
    }

    /// The `stripped` a version planned from this text keeps.
    pub fn kept(&self) -> Option<usize> {
        self.tabled.then_some(self.stripped)
    }
}

fn texts_of(key: &str, record: &Record, cleaned: &Cleaned, max_passages: usize) -> Vec<Text> {
    let v2 = match recipe_of(record) {
        Some(RECIPE_V1) => false,
        Some(RECIPE_V2) => true,
        _ => return Vec::new(),
    };
    let page = if v2 { joined(record, &cleaned.body) } else { page_text(record) };
    let mut texts = vec![Text { text_id: format!("{key}#page"), kind: PAGE, index: 0, text: page }];
    let types = if v2 { PASSAGE_TYPES_V2 } else { PASSAGE_TYPES_V1 };
    let typed = types.is_none_or(|types| record.page_type.as_deref().is_some_and(|t| types.contains(&t)));
    if !typed || record.text.chars().count() <= PASSAGES_FROM_CHARS {
        return texts;
    }
    let mut sections = if v2 { passages_v2_up_to(&cleaned.body, max_passages) } else { passages(&record.text, &record.headings) };
    if record.page_type.as_deref() == Some(PAPER) {
        sections.truncate(MAX_PASSAGES_PAPER);
    }
    let title = record.title.trim();
    for (i, passage) in sections.into_iter().enumerate() {
        let lead = [Some(title).filter(|t| !t.is_empty()), passage.heading.as_deref()].into_iter().flatten().collect::<Vec<_>>().join(" › ");
        let text = if lead.is_empty() { passage.body } else { format!("{lead}\n{}", passage.body) };
        texts.push(Text { text_id: format!("{key}#p{}", i + 1), kind: PASSAGE, index: i as i32 + 1, text });
    }
    texts
}

/// Title, description unless the text opens with it, then the text, one per line, cut to what the model reads.
pub fn page_text(record: &Record) -> String {
    joined(record, record.text.trim())
}

/// `page_text` over the markdown without the title line a v2 text opens with.
pub fn page_text_v2(record: &Record) -> String {
    joined(record, body_v2(record))
}

fn joined(record: &Record, text: &str) -> String {
    let mut parts = Vec::new();
    if !record.title.trim().is_empty() {
        parts.push(record.title.trim());
    }
    if let Some(description) = record.description.as_deref().map(str::trim).filter(|d| !d.is_empty() && !text.starts_with(d)) {
        parts.push(description);
    }
    parts.push(text);
    cut(&parts.join("\n"), PAGE_CHARS)
}

/// A v2 text after its first line when that line is the title, as a heading or not and in any case, as v2 extraction compares them.
fn body_v2(record: &Record) -> &str {
    let (text, title) = (record.text.trim(), record.title.trim());
    let (first, rest) = text.split_once('\n').unwrap_or((text, ""));
    let first = first.trim_start_matches('#').trim();
    if !title.is_empty() && first.to_lowercase() == title.to_lowercase() {
        rest.trim_start()
    } else {
        text
    }
}

/// The text of a markdown heading line: one to six `#`, a space, then the heading.
fn markdown_heading(line: &str) -> Option<&str> {
    let level = line.bytes().take_while(|&b| b == b'#').count();
    let heading = line[level..].strip_prefix([' ', '\t'])?.trim();
    ((1..=6).contains(&level) && !heading.is_empty()).then_some(heading)
}

/// A passage of a page and the heading of the section it is in.
#[derive(Clone, Debug, PartialEq)]
pub struct Passage {
    pub heading: Option<String>,
    pub body: String,
}

/// A piece of a page's text as the splitter places it.
enum Block<'a> {
    /// Starts a new section.
    Heading(&'a str),
    /// A line split at its sentences when it is too long.
    Prose(&'a str),
    /// A table row, a list item with its sub-items, or a fenced code block, in pieces cut only between lines; a table row carries its table's header for a passage that continues the table.
    Whole { pieces: Vec<String>, header: Option<String> },
}

/// Consecutive lines grouped into passages of about `PASSAGE_MIN_CHARS` to `PASSAGE_MAX_CHARS` characters; a line that is one of the page's headings starts a new section, and a long line is split at its sentences.
pub fn passages(text: &str, headings: &[Option<String>]) -> Vec<Passage> {
    let headings: HashSet<&str> = headings.iter().flatten().map(|h| h.trim()).filter(|h| !h.is_empty()).collect();
    let blocks =
        text.lines().map(str::trim).filter(|line| !line.is_empty()).map(|line| if headings.contains(line) { Block::Heading(line) } else { Block::Prose(line) });
    sections(blocks, MAX_PASSAGES_V1)
}

/// `passages` for markdown, up to `MAX_PASSAGES_V2`: each heading line starts a section, and table rows, list items and fenced code blocks are cut only between lines.
pub fn passages_v2(text: &str) -> Vec<Passage> {
    passages_v2_up_to(text, MAX_PASSAGES_V2)
}

pub fn passages_v2_up_to(text: &str, cap: usize) -> Vec<Passage> {
    sections(markdown_blocks(text).into_iter(), cap)
}

fn markdown_blocks(text: &str) -> Vec<Block<'_>> {
    let lines: Vec<&str> = text.lines().map(str::trim_end).filter(|line| !line.is_empty()).collect();
    let indent = |line: &str| line.len() - line.trim_start().len();
    let mut blocks = Vec::new();
    let mut at = 0;
    while at < lines.len() {
        let (raw, line) = (lines[at], lines[at].trim_start());
        at += 1;
        if line.starts_with(FENCE) {
            if let Some(close) = lines[at..].iter().position(|l| l.trim_start().starts_with(FENCE)) {
                blocks.push(Block::Whole { pieces: cut_between_lines(raw, &lines[at..at + close], Some(lines[at + close])), header: None });
                at += close + 1;
                continue;
            }
        } else if let Some(heading) = markdown_heading(line) {
            blocks.push(Block::Heading(heading));
            continue;
        } else if line.starts_with('|') {
            let end = at + lines[at..].iter().take_while(|l| l.trim_start().starts_with('|')).count();
            // Only a row of header cells is followed by a separator; without one the first row is data.
            let header = (at < end && table_separator(lines[at].trim_start())).then(|| format!("{line}\n{}", lines[at].trim_start()));
            at += usize::from(header.is_some());
            blocks.push(Block::Whole { pieces: vec![header.clone().unwrap_or_else(|| line.to_string())], header: None });
            blocks.extend(lines[at..end].iter().map(|row| Block::Whole { pieces: vec![row.trim_start().to_string()], header: header.clone() }));
            at = end;
            continue;
        } else if list_item(line) {
            let end = at + lines[at..].iter().take_while(|l| indent(l) > indent(raw)).count();
            blocks.push(Block::Whole { pieces: cut_between_lines(line, &lines[at..end], None), header: None });
            at = end;
            continue;
        }
        blocks.push(Block::Prose(line));
    }
    blocks
}

/// `lead`, `lines` and `close` as one piece when it fits a passage, else in pieces of whole lines that each open with `lead` and end with `close`.
fn cut_between_lines(lead: &str, lines: &[&str], close: Option<&str>) -> Vec<String> {
    let size = |line: &str| line.chars().count() + 1;
    let ending = close.map(|close| format!("\n{close}")).unwrap_or_default();
    let fits = |held: usize| held + ending.chars().count() <= PASSAGE_MAX_CHARS;
    let whole = lead.chars().count() + lines.iter().map(|line| size(line)).sum::<usize>();
    let mut pieces = Vec::new();
    let (mut piece, mut held, mut placed) = (lead.to_string(), lead.chars().count(), 0);
    for line in lines {
        if !fits(whole) && placed > 0 && !fits(held + size(line)) {
            pieces.push(std::mem::replace(&mut piece, lead.to_string()) + &ending);
            (held, placed) = (lead.chars().count(), 0);
        }
        piece.push('\n');
        piece.push_str(line);
        held += size(line);
        placed += 1;
    }
    pieces.push(piece + &ending);
    pieces
}

/// A table's `|---|` line, between its header row and its body.
fn table_separator(line: &str) -> bool {
    line.starts_with('|') && line.contains('-') && line.chars().all(|c| matches!(c, '|' | '-' | ':' | ' '))
}

/// `- item` or `N. item`.
fn list_item(line: &str) -> bool {
    let digits = line.bytes().take_while(u8::is_ascii_digit).count();
    line.starts_with("- ") || (digits > 0 && line[digits..].starts_with(". "))
}

fn sections<'a>(blocks: impl Iterator<Item = Block<'a>>, cap: usize) -> Vec<Passage> {
    let mut passages: Vec<Passage> = Vec::new();
    let mut heading: Option<String> = None;
    let (mut current, mut held) = (String::new(), 0);
    // A tail continuing a table or a cut block is never merged back, so its repeated lead never lands mid-passage.
    let mut continued = false;
    for block in blocks {
        let (pieces, header) = match block {
            Block::Heading(line) => {
                // A section's short tail stays with the next one rather than standing alone.
                if held >= PASSAGE_MIN_CHARS / 3 {
                    passages.push(Passage { heading: heading.clone(), body: std::mem::take(&mut current) });
                    held = 0;
                    if passages.len() >= cap {
                        return passages;
                    }
                }
                heading = Some(line.to_string());
                continue;
            }
            Block::Prose(line) => (sentences_within(line, PASSAGE_MAX_CHARS), None),
            Block::Whole { pieces, header } => (pieces, header),
        };
        for (at, piece) in pieces.into_iter().enumerate() {
            let size = piece.chars().count();
            if held > 0 && held + 1 + size > PASSAGE_MAX_CHARS {
                passages.push(Passage { heading: heading.clone(), body: std::mem::take(&mut current) });
                held = 0;
                if passages.len() >= cap {
                    return passages;
                }
            }
            if held == 0 {
                continued = at > 0 || header.is_some();
                if let Some(header) = &header {
                    current.push_str(header);
                    held = header.chars().count();
                }
            }
            if held > 0 {
                current.push('\n');
                held += 1;
            }
            current.push_str(&piece);
            held += size;
            if held >= PASSAGE_MIN_CHARS {
                passages.push(Passage { heading: heading.clone(), body: std::mem::take(&mut current) });
                held = 0;
            }
            if passages.len() >= cap {
                return passages;
            }
        }
    }
    let room = passages.len() < cap;
    match passages.last_mut() {
        Some(last) if held > 0 && held < PASSAGE_MIN_CHARS / 2 && last.heading == heading && !continued => {
            last.body.push('\n');
            last.body.push_str(&current);
        }
        _ if held > 0 && room => passages.push(Passage { heading, body: current }),
        _ => {}
    }
    passages
}

/// A line in pieces of at most `max` characters, split after sentence ends where it can be.
fn sentences_within(line: &str, max: usize) -> Vec<String> {
    if line.chars().count() <= max {
        return vec![line.to_string()];
    }
    let mut pieces = Vec::new();
    let (mut piece, mut held) = (String::new(), 0);
    for sentence in line.split_inclusive(['.', '?', '!']) {
        let size = sentence.chars().count();
        if held > 0 && held + size > max {
            pieces.push(std::mem::take(&mut piece).trim().to_string());
            held = 0;
        }
        if size > max {
            pieces.extend(sentence.chars().collect::<Vec<_>>().chunks(max).map(|chunk| chunk.iter().collect::<String>().trim().to_string()));
            continue;
        }
        piece.push_str(sentence);
        held += size;
    }
    if held > 0 {
        pieces.push(piece.trim().to_string());
    }
    pieces.retain(|piece| !piece.is_empty());
    pieces
}

fn cut(text: &str, max: usize) -> String {
    match text.char_indices().nth(max) {
        Some((at, _)) => text[..at].to_string(),
        None => text.to_string(),
    }
}

pub struct Settings {
    pub dir: PathBuf,
    /// Embed tasks an hour, one an input, for every lane; 0 budgets in pages alone.
    pub embed_tasks_per_hour: f64,
    /// The bulk feed's share of `embed_tasks_per_hour`; what a lane leaves goes to the other.
    pub bulk_task_share: f64,
    /// Pages planned an hour at most; the rest of the log's pages are left for a later backfill.
    pub pages_per_hour: f64,
    /// Bulk feed pages planned an hour at most, a whole file at a time, beside `pages_per_hour`; 0 leaves the bulk feed unread.
    pub bulk_pages_per_hour: f64,
    /// Passage texts an hour at most for the passage lane, which plans the passages of reference pages of the bulk feed planned with their page text alone, first file first; 0 leaves the lane off and reference pages at `MAX_PASSAGES_V2`.
    pub passage_texts_per_hour: f64,
    pub pages_per_input: usize,
    /// Texts in one input at most; 0 for no cap but `chars_per_input`.
    pub texts_per_input: usize,
    /// An input is written once its texts reach this many characters, so a task of long articles stays one a miner finishes in its claim time.
    pub chars_per_input: usize,
    /// A part-filled input is written once its first page waited this long.
    pub flush_after: Duration,
    /// Inputs of one lane cut but not yet handed over; past this, new pages of the lane wait.
    pub max_pending: usize,
    /// Pages kept waiting at most, so the state stays bounded while the log brings more than the budget.
    pub max_waiting: i64,
    /// New pages dated within this long before now go in the fresh lane, which is handed over first and spends no budget; None for no fresh lane.
    pub fresh: Option<Duration>,
    /// Pages the fresh lane takes an hour at most; the rest go with the other pages.
    pub fresh_per_hour: f64,
    /// How much of its budget and hand-over pace a starting planner holds; none in service, so a restart plans and hands over at the hourly pace from the start.
    pub budget_at_start: Duration,
    /// Pages of one site the fresh lane takes an hour at most, so a site dating every page today cannot fill it.
    pub fresh_per_site: u32,
    /// A part-filled fresh input is written once its first page waited this long.
    pub fresh_flush_after: Duration,
    /// The temporary bucket keeps an input a day; one waiting longer than this is dropped, so no miner is sent a file already gone.
    pub pending_max_age: Duration,
    pub min_chars: usize,
    pub langs: Vec<String>,
    pub excluded: HashSet<String>,
    /// The bot's crawl list; when set, only its sites are planned, each up to its index cap. Read again when it changes.
    pub list_file: Option<PathBuf>,
    /// The v1 set; when set, only pages its rules take are planned, and the crawl list is not read. Read again when it changes.
    pub set_file: Option<PathBuf>,
    /// The change file to start after when nothing was planned before; the newest one when None.
    pub start_after: Option<i64>,
    /// Change files fetched and decoded at once, ahead of the one being planned.
    pub reads: usize,
    /// Inputs written to the temporary bucket at once; each is saved, in the order cut, once it and those before it are written.
    pub writes: usize,
    /// Pages outside the fresh lane are planned with their page text alone; their passages wait until this is off.
    pub page_first: bool,
    /// Read `current/` for pages to embed, with what budget and room the log leaves.
    pub backfill: bool,
    /// The shards the backfill reads, in order.
    pub backfill_shards: Range<usize>,
    /// How long after reading its last shard the backfill sweeps `current/` again.
    pub backfill_every: Duration,
    /// How long after a failed read the backfill reads the shard again.
    pub backfill_retry: Duration,
    pub current_prefix: String,
    /// Where the site template tables are; a missing file strips nothing.
    pub templates_dir: PathBuf,
    pub poll: Duration,
    /// How long a change file number not indexed yet is looked for again before it is given up.
    pub hole_wait: Duration,
}

impl Settings {
    pub fn from_env() -> Result<Settings> {
        let text = |name: &str, default: &str| std::env::var(name).ok().filter(|v| !v.is_empty()).unwrap_or_else(|| default.to_string());
        let excluded = match std::env::var("PLANNER_EXCLUDE_FILE").ok().filter(|v| !v.is_empty()) {
            Some(path) => std::fs::read_to_string(&path)
                .with_context(|| format!("reading PLANNER_EXCLUDE_FILE {path}"))?
                .lines()
                .map(|line| line.trim().to_lowercase())
                .filter(|line| !line.is_empty() && !line.starts_with('#'))
                .collect(),
            None => HashSet::new(),
        };
        let embed_tasks_per_hour: f64 = number("PLANNER_EMBED_TASKS_PER_HOUR", 2_500.0)?;
        let bulk_task_share: f64 = number("PLANNER_BULK_TASK_SHARE", 0.25)?;
        if !(0.0..=1.0).contains(&bulk_task_share) || embed_tasks_per_hour < 0.0 {
            bail!("PLANNER_BULK_TASK_SHARE={bulk_task_share} is not a share from 0 to 1, or PLANNER_EMBED_TASKS_PER_HOUR={embed_tasks_per_hour} is below 0");
        }
        // With a task budget, the page budgets are ceilings, none unless set.
        let tasks = embed_tasks_per_hour > 0.0;
        Ok(Settings {
            dir: PathBuf::from(text("PLANNER_DIR", "/home/publisher/planner")),
            embed_tasks_per_hour,
            bulk_task_share,
            pages_per_hour: number("PLANNER_PAGES_PER_HOUR", if tasks { NO_CEILING } else { 100_000.0 })?,
            bulk_pages_per_hour: number("PLANNER_BULK_PAGES_PER_HOUR", if tasks && bulk_task_share > 0.0 { NO_CEILING } else { 0.0 })?,
            passage_texts_per_hour: number("PLANNER_PASSAGE_TEXTS_PER_HOUR", 0.0)?,
            pages_per_input: number("PLANNER_PAGES_PER_INPUT", 1_000)?,
            texts_per_input: number("PLANNER_TEXTS_PER_INPUT", 0)?,
            chars_per_input: number("PLANNER_CHARS_PER_INPUT", 3_000_000)?,
            flush_after: Duration::from_secs_f64(number("PLANNER_FLUSH_S", 600.0)?),
            max_pending: number::<usize>("PLANNER_MAX_PENDING", 100)?.max(1),
            max_waiting: number("PLANNER_MAX_WAITING", 30_000_000)?,
            fresh: Some(Duration::from_secs_f64(number("PLANNER_FRESH_S", 48.0 * 3600.0)?)).filter(|window| !window.is_zero()),
            fresh_per_hour: number("PLANNER_FRESH_PER_HOUR", 300_000.0)?,
            budget_at_start: Duration::ZERO,
            fresh_per_site: number("PLANNER_FRESH_PER_SITE", 2_000)?,
            fresh_flush_after: Duration::from_secs_f64(number("PLANNER_FRESH_FLUSH_S", 60.0)?),
            pending_max_age: Duration::from_secs_f64(number("PLANNER_PENDING_MAX_AGE_S", 12.0 * 3600.0)?),
            min_chars: number("PLANNER_MIN_CHARS", 300)?,
            langs: text("PLANNER_LANGS", "en").split(',').map(|lang| lang.trim().to_lowercase()).filter(|lang| !lang.is_empty()).collect(),
            excluded,
            list_file: std::env::var("PLANNER_LIST_FILE").ok().filter(|v| !v.is_empty()).map(PathBuf::from),
            set_file: std::env::var("PLANNER_SET_FILE").ok().filter(|v| !v.is_empty()).map(PathBuf::from),
            start_after: std::env::var("PLANNER_START_AFTER").ok().filter(|v| !v.is_empty()).map(|v| v.parse()).transpose()?,
            reads: number("PLANNER_READS", 16)?,
            writes: number("PLANNER_WRITES", 8)?,
            page_first: text("PLANNER_PAGE_FIRST", "0") == "1",
            backfill: text("PLANNER_BACKFILL", "0") == "1",
            backfill_shards: match std::env::var("PLANNER_BACKFILL_SHARDS").ok().filter(|v| !v.is_empty()) {
                Some(range) => {
                    let (start, end) = range.split_once("..").ok_or_else(|| anyhow!("PLANNER_BACKFILL_SHARDS={range:?} is not a range a..b"))?;
                    start.trim().parse()?..end.trim().parse::<usize>()?.min(SHARDS)
                }
                None => 0..SHARDS,
            },
            backfill_every: Duration::from_secs_f64(number("PLANNER_BACKFILL_EVERY_S", 86_400.0)?),
            backfill_retry: Duration::from_secs_f64(number("PLANNER_BACKFILL_RETRY_S", 600.0)?),
            current_prefix: text("PLANNER_CURRENT_PREFIX", "current/"),
            templates_dir: PathBuf::from(text("PLANNER_TEMPLATES_DIR", "/home/publisher/templates")),
            poll: Duration::from_secs_f64(number("PLANNER_POLL_S", 10.0)?),
            hole_wait: Duration::from_secs_f64(number("PLANNER_HOLE_WAIT_S", 600.0)?),
        })
    }
}

/// The sites of the bot's crawl list and how many pages of each the index keeps.
#[derive(Debug, Default)]
pub struct Listed {
    caps: HashMap<String, u64>,
}

impl Listed {
    /// The crawl list as the bot reads it: entries of `host` with a `send_cap`, three times the index cap, or the `backlog` of a news set.
    pub fn parse(raw: &[u8]) -> Result<Listed> {
        let entries: Vec<Value> = serde_json::from_slice(raw)?;
        let mut caps = HashMap::new();
        for entry in entries {
            let Some(host) = entry["host"].as_str() else { continue };
            // A news set rolls to its newest articles, so a cap on what the index holds would shut out fresh news.
            let cap = entry["send_cap"].as_u64().map_or(u64::MAX, |crawl| crawl / CRAWL_PER_INDEX);
            caps.insert(site_of(host), cap);
        }
        Ok(Listed { caps })
    }

    /// The index cap of the listed site a page's domain is, or is under.
    pub fn cap(&self, domain: &str) -> Option<u64> {
        let site = site_of(domain);
        let mut rest = site.as_str();
        loop {
            if let Some(&cap) = self.caps.get(rest) {
                return Some(cap);
            }
            rest = rest.split_once('.')?.1;
        }
    }

    pub fn len(&self) -> usize {
        self.caps.len()
    }

    pub fn is_empty(&self) -> bool {
        self.caps.is_empty()
    }
}

/// A host as page keys name it: lowercase, without `www.`.
fn site_of(host: &str) -> String {
    let host = host.trim().to_lowercase();
    host.strip_prefix("www.").map(str::to_string).unwrap_or(host)
}

fn from_bulk(record: &Record) -> bool {
    record.task_id.starts_with(crate::bulk::TASK_PREFIX)
}

/// The domain a page key names, `pages/<domain>/<sha1>`.
fn domain_of_key(key: &str) -> &str {
    key.split('/').nth(1).unwrap_or("")
}

fn number<T: std::str::FromStr>(name: &str, default: T) -> Result<T> {
    match std::env::var(name).ok().filter(|v| !v.is_empty()) {
        Some(value) => value.trim().parse().map_err(|_| anyhow!("{name}={value:?} is not a number")),
        None => Ok(default),
    }
}

/// Where the planner learns how many inputs the task API takes now.
pub enum Room {
    Api { url: String, path: String, key: Box<Hotkey>, http: reqwest::Client },
    Fixed(i64),
}

impl Room {
    pub fn api(task_api: &str, key: Hotkey) -> Result<Room> {
        let http = reqwest::Client::builder().timeout(ROOM_TIMEOUT).user_agent("desearch-planner").build()?;
        let url = format!("{}/v1/room?kind=embed", task_api.trim_end_matches('/'));
        let path = reqwest::Url::parse(&url).with_context(|| format!("{url} is not a URL"))?.path().to_string();
        Ok(Room::Api { url, path, key: Box::new(key), http })
    }

    async fn tasks(&self) -> Result<i64> {
        match self {
            Room::Fixed(room) => Ok(*room),
            Room::Api { url, path, key, http } => {
                let nonce = uuid::Uuid::new_v4().simple().to_string();
                let mut request = http.get(url);
                for (name, value) in auth_headers(key, "GET", path, b"", desearch::time::now() as i64, &nonce) {
                    request = request.header(name, value);
                }
                let answer: Value = serde_json::from_slice(&request.send().await?.error_for_status()?.bytes().await?)?;
                answer["room_tasks"].as_i64().ok_or_else(|| anyhow!("{url} answered without room_tasks"))
            }
        }
    }
}

/// A version of a page: its text, when it was fetched, and the change file that holds its row.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Version {
    pub content_sha1: String,
    pub fetched_at: String,
    /// Only its page text was planned.
    pub page_only: bool,
    pub seq: Option<i64>,
    /// The crawl task that published it; empty for versions planned before it was kept.
    pub task_id: String,
    /// Characters of template lines left out of its page text when planned with its site's table.
    pub stripped: Option<usize>,
}

impl Version {
    fn parse(raw: &[u8]) -> Version {
        let value = String::from_utf8_lossy(raw);
        let mut fields = value.split('\t');
        let (content_sha1, fetched_at) = (fields.next().unwrap_or_default().to_string(), fields.next().unwrap_or_default().to_string());
        let page_only = fields.next() == Some(PAGE);
        let seq = fields.next().and_then(|seq| match seq.strip_prefix('b') {
            Some(file) => file.parse::<i64>().ok().map(|file| BULK_ORDER + file),
            None => seq.parse().ok(),
        });
        let task_id = fields.next().unwrap_or_default().to_string();
        Version { content_sha1, fetched_at, page_only, seq, task_id, stripped: fields.nth(1).and_then(|n| n.parse().ok()) }
    }

    fn value(&self) -> String {
        let page_only = if self.page_only { PAGE } else { "" };
        // A bulk version keeps its file as `b<file>`, which a planner without the bulk lane reads as no change file.
        let seq = match self.seq {
            Some(seq) if seq < 0 => format!("b{}", seq - BULK_ORDER),
            Some(seq) => seq.to_string(),
            None => String::new(),
        };
        let base = format!("{}\t{}\t{page_only}\t{seq}\t{}", self.content_sha1, self.fetched_at, self.task_id);
        // The sixth field is a waiting page's class, so `stripped` is the seventh.
        match self.stripped {
            Some(stripped) => format!("{base}\t\t{stripped}"),
            None => base,
        }
    }
}

/// Writes to the state and the change they make to the count of waiting pages, counted once written.
#[derive(Default)]
struct Batch {
    writes: WriteBatch,
    waiting: i64,
    /// By class, the change it makes to the count of pages waiting with a change file.
    classes: [i64; CLASSES],
}

impl Batch {
    fn put(&mut self, key: impl AsRef<[u8]>, value: impl AsRef<[u8]>) {
        self.writes.put(key, value);
    }

    fn delete(&mut self, key: impl AsRef<[u8]>) {
        self.writes.delete(key);
    }
}

/// What the planner has planned, its place in the log and the inputs not yet handed over, kept on local disk.
pub struct State {
    db: DB,
    waiting: AtomicI64,
    /// Nanoseconds spent in `write`.
    writing: AtomicU64,
    /// The set a page starts waiting under the class of.
    set: RwLock<Option<Arc<Set>>>,
    /// By class, pages waiting with a change file, counted once `class_waiting` has read them all.
    classes: [AtomicI64; CLASSES],
    /// By class, the class key a page last let go of to make room was under, so the next search starts past it.
    evict_from: Mutex<[Option<Vec<u8>>; CLASSES]>,
}

/// What became of a page refused a place.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Waited {
    Kept,
    /// Kept in place of a waiting page of a worse class, which was let go.
    InPlaceOf(Class),
    Full,
}

impl State {
    /// Opens the state, waiting up to `wait` while another planner, still stopping, holds its lock.
    pub async fn open_when_free(dir: &Path, wait: Duration) -> Result<State> {
        let (started, mut told) = (Instant::now(), false);
        loop {
            match State::open(dir) {
                Err(error) if started.elapsed() < wait && error.downcast_ref::<rocksdb::Error>().is_some_and(locked) => {
                    if !told {
                        eprintln!("{error:#}; trying again for up to {wait:?}");
                        told = true;
                    }
                    tokio::time::sleep(LOCK_RETRY.min(wait.saturating_sub(started.elapsed()))).await;
                }
                opened => return opened,
            }
        }
    }

    pub fn open(dir: &Path) -> Result<State> {
        let mut options = Options::default();
        options.create_if_missing(true);
        options.set_compression_type(DBCompressionType::Zstd);
        // Most reads ask for keys that are not there, which a filter answers without reading a block; tables written before it get one as they are compacted.
        let mut tables = BlockBasedOptions::default();
        tables.set_bloom_filter(10.0, false);
        options.set_block_based_table_factory(&tables);
        // Every open, failed ones too, starts a new info log; older ones past this are deleted once open.
        options.set_keep_log_file_num(10);
        // Pages let go of oldest first leave runs of deleted keys that reads would step over until compacted.
        options.add_compact_on_deletion_collector_factory(10_000, 5_000, 0.5);
        let db = DB::open(&options, dir).with_context(|| format!("opening the planner state at {}", dir.display()))?;
        let waiting = match db.get(WAITING_COUNT)? {
            Some(raw) => String::from_utf8_lossy(&raw).parse()?,
            None => db.prefix_iterator(b"waiting/").take_while(|item| item.as_ref().is_ok_and(|(key, _)| key.starts_with(b"waiting/"))).count() as i64,
        };
        Ok(State {
            db,
            waiting: AtomicI64::new(waiting),
            writing: AtomicU64::new(0),
            set: RwLock::new(None),
            classes: Default::default(),
            evict_from: Mutex::default(),
        })
    }

    /// How many pages wait.
    pub fn waiting_count(&self) -> i64 {
        self.waiting.load(Ordering::Relaxed)
    }

    /// Writes `batch`, counting the pages it starts or stops waiting only once it is written.
    fn write(&self, mut batch: Batch) -> Result<()> {
        if batch.waiting != 0 {
            batch.put(WAITING_COUNT, (self.waiting_count() + batch.waiting).max(0).to_string());
        }
        let started = Instant::now();
        self.db.write(batch.writes)?;
        self.writing.fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
        self.waiting.fetch_add(batch.waiting, Ordering::Relaxed);
        for (count, change) in self.classes.iter().zip(batch.classes) {
            count.fetch_add(change, Ordering::Relaxed);
        }
        Ok(())
    }

    /// Pages waiting under `class` with a change file.
    pub fn class_count(&self, class: Class) -> i64 {
        self.classes[class as usize].load(Ordering::Relaxed)
    }

    /// The keys from `from` on that start with `prefix`, read no further than its end.
    fn prefixed(&self, from: &[u8], prefix: &[u8]) -> DBIteratorWithThreadMode<'_, DB> {
        let mut end = prefix.to_vec();
        if let Some(last) = end.last_mut() {
            *last += 1;
        }
        let mut options = ReadOptions::default();
        options.set_iterate_upper_bound(end);
        self.db.iterator_opt(IteratorMode::From(from, rocksdb::Direction::Forward), options)
    }

    /// Time spent saving inputs and changing which pages wait.
    pub fn writing(&self) -> Duration {
        Duration::from_nanos(self.writing.load(Ordering::Relaxed))
    }

    /// The last bulk file read whose pages are all saved; 0 before the first.
    pub fn bulk_cursor(&self) -> Result<i64> {
        Ok(self.db.get(BULK_CURSOR)?.map(|raw| String::from_utf8_lossy(&raw).parse()).transpose()?.unwrap_or(0))
    }

    fn keep_bulk_cursor(&self, seq: i64) -> Result<()> {
        Ok(self.db.put(BULK_CURSOR, seq.to_string())?)
    }

    /// The last bulk file the passage lane read through with every page it took saved.
    pub fn passage_cursor(&self) -> Result<i64> {
        Ok(self.db.get(PASSAGE_CURSOR)?.map(|raw| String::from_utf8_lossy(&raw).parse()).transpose()?.unwrap_or(0))
    }

    fn keep_passage_cursor(&self, seq: i64) -> Result<()> {
        Ok(self.db.put(PASSAGE_CURSOR, seq.to_string())?)
    }

    /// The bulk file number the lane found not indexed, and the Unix time it first did.
    pub fn bulk_hole(&self) -> Result<Option<(i64, f64)>> {
        let Some(raw) = self.db.get(BULK_HOLE)? else { return Ok(None) };
        let raw = String::from_utf8_lossy(&raw).into_owned();
        let (seq, since) = raw.split_once('\t').ok_or_else(|| anyhow!("bulk-hole holds {raw:?}"))?;
        Ok(Some((seq.parse()?, since.parse()?)))
    }

    fn keep_bulk_hole(&self, seq: i64, since: f64) -> Result<()> {
        Ok(self.db.put(BULK_HOLE, format!("{seq}\t{since}"))?)
    }

    /// The first bulk file after `after` that holds pages inputs gave back, and their keys.
    pub fn bulk_replan_group(&self, after: i64) -> Result<Option<(i64, HashSet<String>)>> {
        let start = format!("{BULK_REPLAN}{:020}/", after + 1);
        let mut group: Option<(i64, HashSet<String>)> = None;
        for item in self.prefixed(start.as_bytes(), BULK_REPLAN.as_bytes()) {
            let (raw, _) = item?;
            let Some(rest) = raw.strip_prefix(BULK_REPLAN.as_bytes()) else { break };
            let rest = String::from_utf8_lossy(rest);
            let Some((file, key)) = rest.split_once('/') else { continue };
            let file: i64 = file.parse()?;
            match &mut group {
                Some((held, keys)) if *held == file => {
                    keys.insert(key.to_string());
                }
                Some(_) => break,
                None => group = Some((file, HashSet::from([key.to_string()]))),
            }
        }
        Ok(group)
    }

    fn note_bulk(&self, file: i64, key: &str) -> Result<()> {
        Ok(self.db.put(bulk_replan_key(file, key), "")?)
    }

    /// Lets go of the note on `key` in bulk file `file`, leaving that version to the backfill.
    fn leave_bulk(&self, file: i64, key: &str) -> Result<()> {
        let mut batch = Batch::default();
        batch.delete(bulk_replan_key(file, key));
        batch.put(bulk_left_key(key), file.to_string());
        self.write(batch)
    }

    /// The file of the bulk-feed version of `key` the lane left to the backfill.
    pub fn bulk_left(&self, key: &str) -> Result<Option<i64>> {
        Ok(self.db.get(bulk_left_key(key))?.map(|raw| String::from_utf8_lossy(&raw).parse()).transpose()?)
    }

    pub fn cursor(&self) -> Result<Option<i64>> {
        Ok(self.db.get(CURSOR)?.map(|raw| String::from_utf8_lossy(&raw).parse()).transpose()?)
    }

    /// The content hash of the version of `key` last planned with `recipe`.
    pub fn planned(&self, recipe: &str, key: &str) -> Result<Option<String>> {
        Ok(self.planned_version(recipe, key)?.map(|version| version.content_sha1))
    }

    /// The version of `key` last planned with `recipe`; its time is empty for versions planned before it was kept.
    pub fn planned_version(&self, recipe: &str, key: &str) -> Result<Option<Version>> {
        Ok(self.db.get(planned_key(recipe, key))?.map(|raw| Version::parse(&raw)))
    }

    /// The newest version of `key` seen but not planned, waiting for budget or room or forgotten after it was planned.
    pub fn waiting(&self, key: &str) -> Result<Option<Version>> {
        Ok(self.db.get(waiting_key(key))?.map(|raw| Version::parse(&raw)))
    }

    /// Keeps `version` waiting unless a newer one of the page already is; once `most` pages wait, only in place of a page of a worse class that `skip` does not hold.
    fn wait(&self, key: &str, version: &Version, most: i64, skip: impl Fn(&str) -> bool) -> Result<Waited> {
        let mut batch = Batch::default();
        let mut waited = Waited::Kept;
        if self.waiting_count() >= most && self.db.get_pinned(waiting_key(key))?.is_none() {
            let Some((class, victim)) = self.worse_waiting(self.class_of_key(key), skip)? else { return Ok(Waited::Full) };
            self.unwait_into(&mut batch, &victim, None)?;
            waited = Waited::InPlaceOf(class);
        }
        self.waiting_into(&mut batch, key, version)?;
        self.write(batch)?;
        Ok(waited)
    }

    /// The page waiting longest of the worst class worse than `class`, and that class; class keys of pages no longer waiting are dropped on the way.
    fn worse_waiting(&self, class: Class, skip: impl Fn(&str) -> bool) -> Result<Option<(Class, String)>> {
        let mut from = self.evict_from.lock().expect("the eviction places");
        let (mut gone, mut read, mut found) = (WriteBatch::default(), 0, None);
        'classes: for worse in Class::ALL.into_iter().rev().take_while(|worse| *worse > class) {
            if self.class_count(worse) <= 0 {
                continue;
            }
            let prefix = format!("class/{}/", worse.digit()).into_bytes();
            // Past the page last let go of first, then from the start for pages that began waiting with an older change file.
            let starts = match from[worse as usize].take() {
                Some(place) => vec![place, prefix.clone()],
                None => vec![prefix.clone()],
            };
            for start in starts {
                for item in self.prefixed(&start, &prefix) {
                    let (raw, _) = item?;
                    read += 1;
                    if read > EVICT_SCAN {
                        from[worse as usize] = Some(raw.to_vec());
                        break 'classes;
                    }
                    let Some((seq, key)) =
                        String::from_utf8_lossy(&raw[prefix.len()..]).split_once('/').map(|(seq, key)| (seq.parse::<i64>().ok(), key.to_string()))
                    else {
                        continue;
                    };
                    if self.waiting(&key)?.is_none_or(|held| held.seq != seq) {
                        gone.delete(&raw);
                        continue;
                    }
                    if skip(&key) {
                        continue;
                    }
                    from[worse as usize] = Some(raw.to_vec());
                    found = Some((worse, key));
                    break 'classes;
                }
            }
        }
        self.db.write(gone)?;
        Ok(found)
    }

    fn waiting_into(&self, batch: &mut Batch, key: &str, version: &Version) -> Result<()> {
        let held = self.waiting_held(key)?;
        if held.as_ref().is_some_and(|(held, _)| (held.fetched_at.as_str(), held.seq) >= (version.fetched_at.as_str(), version.seq)) {
            return Ok(());
        }
        match held {
            Some((held, class)) => {
                if let Some(seq) = held.seq {
                    batch.delete(replan_key(seq, key));
                    batch.delete(class_key(class, seq, key));
                    batch.classes[class as usize] -= 1;
                }
            }
            None => batch.waiting += 1,
        }
        let class = self.class_of_key(key);
        batch.put(waiting_key(key), waiting_value(version, class));
        if let Some(seq) = version.seq {
            batch.put(replan_key(seq, key), "");
            batch.put(class_key(class, seq, key), "");
            batch.classes[class as usize] += 1;
        }
        Ok(())
    }

    /// The version of `key` waiting and the class it waits under.
    fn waiting_held(&self, key: &str) -> Result<Option<(Version, Class)>> {
        let Some(raw) = self.db.get(waiting_key(key))? else { return Ok(None) };
        let class = waiting_class(&raw).unwrap_or_else(|| self.class_of_key(key));
        Ok(Some((Version::parse(&raw), class)))
    }

    /// Stops `key` waiting, once a version as new is planned or its change file is gone.
    fn unwait_into(&self, batch: &mut Batch, key: &str, planned_at: Option<&str>) -> Result<()> {
        let Some((held, class)) = self.waiting_held(key)? else { return Ok(()) };
        if planned_at.is_some_and(|planned_at| held.fetched_at.as_str() > planned_at) {
            return Ok(());
        }
        batch.delete(waiting_key(key));
        if let Some(seq) = held.seq {
            batch.delete(replan_key(seq, key));
            batch.delete(class_key(class, seq, key));
            batch.classes[class as usize] -= 1;
        }
        batch.waiting -= 1;
        Ok(())
    }

    /// Stops `key` waiting when the version waiting is the one in change file `seq`; otherwise only drops its class key there.
    fn unwait_from(&self, class: Class, seq: i64, key: &str) -> Result<()> {
        if self.waiting(key)?.is_some_and(|held| held.seq == Some(seq)) {
            return self.unwait(key);
        }
        Ok(self.db.delete(class_key(class, seq, key))?)
    }

    /// The set whose classes pages start waiting under.
    pub fn use_set(&self, set: Arc<Set>) {
        *self.set.write().expect("the state's set") = Some(set);
    }

    fn class_of_key(&self, key: &str) -> Class {
        self.set.read().expect("the state's set").as_ref().map_or(Class::Other, |set| set.class(domain_of_key(key)))
    }

    /// Gives every waiting page that has none a class and a class key, as those that began waiting under a planner without classes do, and counts the pages of each class; how many it gave one.
    pub fn class_waiting(&self) -> Result<i64> {
        let had_class_keys = self.prefixed(b"class/", b"class/").next().transpose()?.is_some();
        let (mut batch, mut classed, mut held, mut counts) = (Batch::default(), 0, 0, [0; CLASSES]);
        for item in self.prefixed(b"waiting/", b"waiting/") {
            let (raw, value) = item?;
            let key = String::from_utf8_lossy(&raw[b"waiting/".len()..]).into_owned();
            let version = Version::parse(&value);
            let class = match waiting_class(&value) {
                Some(class) => class,
                None => {
                    let class = self.class_of_key(&key);
                    batch.put(&raw, waiting_value(&version, class));
                    if let Some(seq) = version.seq {
                        batch.put(class_key(class, seq, &key), "");
                    }
                    (classed, held) = (classed + 1, held + 1);
                    class
                }
            };
            counts[class as usize] += i64::from(version.seq.is_some());
            if held == UNWAIT_BATCH {
                self.write(std::mem::take(&mut batch))?;
                held = 0;
            }
        }
        self.write(batch)?;
        for (count, counted) in self.classes.iter().zip(counts) {
            count.store(counted, Ordering::Relaxed);
        }
        // Pages without a class while class keys stand mean a planner without classes ran, leaving the keys of pages it planned or replaced.
        if classed > 0 && had_class_keys {
            self.drop_left_class_keys()?;
        }
        Ok(classed)
    }

    /// Drops every class key whose page no longer waits with that change file.
    fn drop_left_class_keys(&self) -> Result<()> {
        let mut gone = WriteBatch::default();
        for item in self.prefixed(b"class/", b"class/") {
            let (raw, _) = item?;
            let rest = String::from_utf8_lossy(&raw[b"class/0/".len()..]).into_owned();
            let Some((seq, key)) = rest.split_once('/') else { continue };
            if self.waiting(key)?.is_none_or(|held| held.seq != seq.parse().ok()) {
                gone.delete(&raw);
            }
            if gone.len() >= UNWAIT_BATCH as usize {
                self.db.write(std::mem::take(&mut gone))?;
            }
        }
        Ok(self.db.write(gone)?)
    }

    /// Waiting pages of `class` in its next `files` change files after `after`, up to `most`, and the files they are in.
    pub fn waiting_ahead(&self, class: Class, after: i64, files: usize, most: usize) -> Result<(usize, usize)> {
        if self.class_count(class) <= 0 {
            return Ok((0, 0));
        }
        let prefix = format!("class/{}/", class.digit());
        let (mut pages, mut seen, mut last) = (0, 0, None);
        for item in self.prefixed(format!("{prefix}{:020}/", after + 1).as_bytes(), prefix.as_bytes()) {
            let (raw, _) = item?;
            let Some(rest) = raw.strip_prefix(prefix.as_bytes()) else { break };
            let seq = rest.split(|byte| *byte == b'/').next().map(<[u8]>::to_vec);
            if seq != last {
                if seen == files || pages >= most {
                    break;
                }
                (seen, last) = (seen + 1, seq);
            }
            pages += 1;
        }
        Ok((pages, seen))
    }

    fn unwait(&self, key: &str) -> Result<()> {
        let mut batch = Batch::default();
        self.unwait_into(&mut batch, key, None)?;
        self.write(batch)
    }

    /// Stops every page waiting without a change file, once; nothing re-plans such a page, so it is left to the backfill. How many stopped.
    pub fn drop_unnumbered(&self) -> Result<i64> {
        if self.db.get_pinned(WAITING_NUMBERED)?.is_some() {
            return Ok(0);
        }
        let (mut batch, mut dropped) = (Batch::default(), 0);
        for item in self.db.iterator(IteratorMode::From(b"waiting/", rocksdb::Direction::Forward)) {
            let (key, value) = item?;
            if !key.starts_with(b"waiting/") {
                break;
            }
            if Version::parse(&value).seq.is_none() {
                batch.delete(&key);
                batch.waiting -= 1;
                dropped += 1;
            }
            if -batch.waiting == UNWAIT_BATCH {
                self.write(std::mem::take(&mut batch))?;
            }
        }
        batch.put(WAITING_NUMBERED, "1");
        self.write(batch)?;
        Ok(dropped)
    }

    /// The first change file after `after` that holds pages waiting under `class`, and their keys.
    pub fn replan_group(&self, class: Class, after: i64) -> Result<Option<(i64, HashSet<String>)>> {
        let prefix = format!("class/{}/", class.digit());
        let start = format!("{prefix}{:020}/", after + 1);
        let mut group: Option<(i64, HashSet<String>)> = None;
        for item in self.prefixed(start.as_bytes(), prefix.as_bytes()) {
            let (raw, _) = item?;
            let Some(rest) = raw.strip_prefix(prefix.as_bytes()) else { break };
            let rest = String::from_utf8_lossy(rest);
            let Some((seq, key)) = rest.split_once('/') else { continue };
            let seq: i64 = seq.parse()?;
            match &mut group {
                Some((held, keys)) if *held == seq => {
                    keys.insert(key.to_string());
                }
                Some(_) => break,
                None => group = Some((seq, HashSet::from([key.to_string()]))),
            }
        }
        Ok(group)
    }

    /// Whether no recipe has planned any version of `key`.
    pub fn unplanned(&self, key: &str) -> Result<bool> {
        for recipe in RECIPES {
            if self.db.get_pinned(planned_key(recipe, key))?.is_some() {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// How many pages of `domain` some recipe has planned.
    pub fn site_pages(&self, domain: &str) -> Result<u64> {
        Ok(self.db.get(site_key(domain))?.map(|raw| String::from_utf8_lossy(&raw).parse()).transpose()?.unwrap_or(0))
    }

    /// Builds every domain's count of planned pages from the planned keys, once; later the counts are kept as pages are planned and forgotten.
    pub fn count_sites(&self) -> Result<()> {
        if self.db.get_pinned(SITES_COUNTED)?.is_some() {
            return Ok(());
        }
        let mut batch = WriteBatch::default();
        for (domain, count) in &self.sites_from_planned()? {
            batch.put(site_key(domain), count.to_string());
        }
        batch.put(SITES_COUNTED, "1");
        Ok(self.db.write(batch)?)
    }

    /// Every domain's count of pages some recipe has planned, from the planned keys.
    pub fn sites_from_planned(&self) -> Result<HashMap<String, u64>> {
        let mut counts: HashMap<String, u64> = HashMap::new();
        for (at, recipe) in RECIPES.iter().enumerate() {
            let prefix = format!("planned/{recipe}/");
            for item in self.db.iterator(IteratorMode::From(prefix.as_bytes(), rocksdb::Direction::Forward)) {
                let (raw, _) = item?;
                let Some(key) = raw.strip_prefix(prefix.as_bytes()) else { break };
                let key = String::from_utf8_lossy(key);
                let mut earlier = false;
                for before in &RECIPES[..at] {
                    if self.db.get_pinned(planned_key(before, &key))?.is_some() {
                        earlier = true;
                        break;
                    }
                }
                if !earlier {
                    *counts.entry(domain_of_key(&key).to_string()).or_default() += 1;
                }
            }
        }
        Ok(counts)
    }

    fn change_sites(&self, batch: &mut Batch, changes: &HashMap<String, i64>) -> Result<()> {
        for (domain, change) in changes {
            let count = self.site_pages(domain)?.saturating_add_signed(*change);
            batch.put(site_key(domain), count.to_string());
        }
        Ok(())
    }

    /// Change files skipped because they could not be read yet, with the Unix time each was first missed.
    pub fn missing(&self) -> Result<Vec<(i64, f64)>> {
        let mut found = Vec::new();
        for item in self.db.iterator(IteratorMode::From(b"missing/", rocksdb::Direction::Forward)) {
            let (key, value) = item?;
            let Some(seq) = key.strip_prefix(b"missing/") else { break };
            let (Ok(seq), Ok(since)) = (String::from_utf8_lossy(seq).parse(), String::from_utf8_lossy(&value).parse()) else { continue };
            found.push((seq, since));
        }
        Ok(found)
    }

    fn note_missing(&self, seq: i64, since: f64) -> Result<()> {
        Ok(self.db.put(missing_key(seq), since.to_string())?)
    }

    fn settle_missing(&self, seqs: &[i64]) -> Result<()> {
        let mut batch = WriteBatch::default();
        for seq in seqs {
            batch.delete(missing_key(*seq));
        }
        Ok(self.db.write(batch)?)
    }

    pub fn pending(&self) -> Result<Vec<(String, String)>> {
        let mut found = Vec::new();
        for item in self.db.iterator(IteratorMode::From(b"pending/", rocksdb::Direction::Forward)) {
            let (key, value) = item?;
            let Some(input_key) = key.strip_prefix(b"pending/") else { break };
            found.push((String::from_utf8_lossy(input_key).into_owned(), String::from_utf8_lossy(&value).into_owned()));
        }
        Ok(found)
    }

    fn handed_over(&self, input_key: &str) -> Result<()> {
        Ok(self.db.delete(format!("pending/{input_key}"))?)
    }

    /// Drops an input never handed over; its pages are planned again the next time the log shows them.
    fn expire(&self, input_key: &str, entry: &Value, bulk_lane: bool) -> Result<()> {
        let mut batch = self.forgetting(&entry["pages"], bulk_lane)?;
        batch.delete(format!("pending/{input_key}"));
        self.write(batch)
    }

    /// Forgets every planned version of a page gone from its site, so a page that comes back is planned again whatever its text; rows logged before change file `seq`, read late, are refused.
    fn forget_key(&self, key: &str, seq: i64) -> Result<()> {
        let mut batch = Batch::default();
        batch.put(removed_key(key), seq.to_string());
        let mut planned = false;
        for recipe in RECIPES {
            if self.db.get_pinned(planned_key(recipe, key))?.is_some() {
                batch.delete(planned_key(recipe, key));
                planned = true;
            }
        }
        if planned {
            self.change_sites(&mut batch, &HashMap::from([(domain_of_key(key).to_string(), -1)]))?;
        }
        self.unwait_into(&mut batch, key, None)?;
        self.write(batch)
    }

    /// Every task taken back, with the change file that took it back.
    pub fn withdrawn(&self) -> Result<HashMap<String, i64>> {
        let mut found = HashMap::new();
        for item in self.db.iterator(IteratorMode::From(b"withdrawn/", rocksdb::Direction::Forward)) {
            let (key, value) = item?;
            let Some(task_id) = key.strip_prefix(b"withdrawn/") else { break };
            found.insert(String::from_utf8_lossy(task_id).into_owned(), String::from_utf8_lossy(&value).parse()?);
        }
        Ok(found)
    }

    fn withdraw(&self, task_id: &str, seq: i64) -> Result<()> {
        Ok(self.db.put(format!("withdrawn/{task_id}"), seq.to_string())?)
    }

    /// The change file that removed `key`, while no later row has brought it back.
    pub fn removed(&self, key: &str) -> Result<Option<i64>> {
        Ok(self.db.get(removed_key(key))?.map(|raw| String::from_utf8_lossy(&raw).parse()).transpose()?)
    }

    fn returned(&self, key: &str) -> Result<()> {
        Ok(self.db.delete(removed_key(key))?)
    }

    /// Forgets the versions of an input's pages that never got vectors, so they are planned again: from their change file, or with the bulk lane on, from their bulk file.
    fn forget(&self, pages: &Value, bulk_lane: bool) -> Result<()> {
        self.write(self.forgetting(pages, bulk_lane)?)
    }

    fn forgetting(&self, pages: &Value, bulk_lane: bool) -> Result<Batch> {
        let mut batch = Batch::default();
        let mut gone: HashMap<String, i64> = HashMap::new();
        for page in pages.as_array().into_iter().flatten() {
            let (Some(key), Some(content_sha1)) = (page["page_key"].as_str(), page["content_sha1"].as_str()) else { continue };
            let (mut forgotten, mut kept) = (false, false);
            for recipe in RECIPES {
                match self.planned_version(recipe, key)? {
                    Some(planned) if planned.content_sha1 == content_sha1 => {
                        batch.delete(planned_key(recipe, key));
                        match planned.seq {
                            // A bulk page has no change file: the lane reads it again from its bulk file, or with the lane off the backfill takes it.
                            Some(seq) if seq < 0 => {
                                if bulk_lane {
                                    batch.put(bulk_replan_key(seq - BULK_ORDER, key), "");
                                }
                            }
                            // Planned again from its change file, not left for a re-crawl that may never come; one planned before files were kept is the backfill's.
                            Some(_) => self.waiting_into(&mut batch, key, &Version { page_only: false, ..planned })?,
                            None => {}
                        }
                        forgotten = true;
                    }
                    Some(_) => kept = true,
                    None => {}
                }
            }
            if forgotten && !kept {
                *gone.entry(domain_of_key(key).to_string()).or_default() -= 1;
            }
        }
        self.change_sites(&mut batch, &gone)?;
        Ok(batch)
    }

    /// The shard the backfill reads and the last key of it planned or passed by; None before it starts.
    pub fn backfill(&self) -> Result<Option<(usize, Option<String>)>> {
        let Some(raw) = self.db.get(BACKFILL)? else { return Ok(None) };
        let raw = String::from_utf8_lossy(&raw).into_owned();
        let (shard, after) = raw.split_once('\t').unwrap_or((&raw, ""));
        Ok(Some((shard.parse()?, Some(after.to_string()).filter(|after| !after.is_empty()))))
    }

    fn keep_backfill(&self, shard: usize, after: Option<&str>) -> Result<()> {
        Ok(self.db.put(BACKFILL, backfill_value(shard, after))?)
    }

    /// The worst class the backfill's sweep reads; None before one is kept.
    pub fn backfill_class(&self) -> Result<Option<Class>> {
        Ok(self.db.get(BACKFILL_CLASS)?.and_then(|raw| raw.first().copied()).and_then(Class::from_digit))
    }

    /// The class kept for the backfill's sweep; a sweep begun before classes were kept starts again from shard `start`.
    fn backfill_class_or_restart(&self, start: usize) -> Result<Option<Class>> {
        let kept = self.backfill_class()?;
        if kept.is_none() && self.backfill()?.is_some() {
            self.keep_backfill(start, None)?;
        }
        Ok(kept)
    }

    fn keep_backfill_class(&self, class: Class) -> Result<()> {
        Ok(self.db.put(BACKFILL_CLASS, class.digit().to_string())?)
    }

    /// The banked pages of the budget, the bulk budget, the hand-over pace and the passage budget, and the Unix time they were kept; a passage budget kept before it existed is not a number.
    pub fn budgets(&self) -> Result<Option<(f64, [f64; 4])>> {
        let Some(raw) = self.db.get(BUDGETS)? else { return Ok(None) };
        let fields: Vec<f64> = String::from_utf8_lossy(&raw).split('\t').filter_map(|field| field.parse().ok()).collect();
        Ok(matches!(fields.len(), 4 | 5).then(|| (fields[0], [fields[1], fields[2], fields[3], fields.get(4).copied().unwrap_or(f64::NAN)])))
    }

    /// The task budget's banked tasks, crawl and bulk, and the Unix time they were kept.
    pub fn task_budgets(&self) -> Result<Option<(f64, [f64; 2])>> {
        let Some(raw) = self.db.get(TASK_BUDGETS)? else { return Ok(None) };
        let fields: Vec<f64> = String::from_utf8_lossy(&raw).split('\t').filter_map(|field| field.parse().ok()).collect();
        Ok((fields.len() == 3).then(|| (fields[0], [fields[1], fields[2]])))
    }

    pub fn keep_task_budgets(&self, at: f64, tokens: [f64; 2]) -> Result<()> {
        Ok(self.db.put(TASK_BUDGETS, format!("{at}\t{}\t{}", tokens[0], tokens[1]))?)
    }

    /// Keeps the budgets; with no passage budget, as a planner from before it read them.
    pub fn keep_budgets(&self, at: f64, tokens: [f64; 4]) -> Result<()> {
        let passages = if tokens[3].is_nan() { String::new() } else { format!("\t{}", tokens[3]) };
        Ok(self.db.put(BUDGETS, format!("{at}\t{}\t{}\t{}{passages}", tokens[0], tokens[1], tokens[2]))?)
    }

    fn keep_cursor(&self, seq: i64) -> Result<()> {
        Ok(self.db.put(CURSOR, seq.to_string())?)
    }

    /// One written input: its pages planned, the input pending, the cursor where the log is read up to, the late files read and the backfill's place, together.
    fn commit(
        &self,
        pages: &[Planned],
        input_key: &str,
        entry: &str,
        (cursor, bulk_cursor, passage_cursor): (Option<i64>, Option<i64>, Option<i64>),
        settled: &[i64],
        backfill: Option<(usize, Option<&str>)>,
    ) -> Result<()> {
        let mut batch = Batch::default();
        let mut new: HashMap<String, i64> = HashMap::new();
        for page in pages {
            if self.unplanned(&page.key)? {
                *new.entry(domain_of_key(&page.key).to_string()).or_default() += 1;
            }
            batch.put(planned_key(page.recipe, &page.key), page.version().value());
            self.unwait_into(&mut batch, &page.key, Some(&page.fetched_at))?;
            if page.source == Source::Replan && page.seq < 0 {
                batch.delete(bulk_replan_key(page.seq - BULK_ORDER, &page.key));
            }
            if page.seq < 0 && self.db.get(bulk_left_key(&page.key))?.is_some() {
                batch.delete(bulk_left_key(&page.key));
            }
        }
        self.change_sites(&mut batch, &new)?;
        batch.put(format!("pending/{input_key}"), entry);
        if let Some(seq) = cursor {
            batch.put(CURSOR, seq.to_string());
        }
        if let Some(seq) = bulk_cursor {
            batch.put(BULK_CURSOR, seq.to_string());
        }
        if let Some(seq) = passage_cursor {
            batch.put(PASSAGE_CURSOR, seq.to_string());
        }
        for seq in settled {
            batch.delete(missing_key(*seq));
        }
        if let Some((shard, after)) = backfill {
            batch.put(BACKFILL, backfill_value(shard, after));
        }
        self.write(batch)
    }
}

fn backfill_value(shard: usize, after: Option<&str>) -> String {
    format!("{shard}\t{}", after.unwrap_or(""))
}

fn planned_key(recipe: &str, key: &str) -> String {
    format!("planned/{recipe}/{key}")
}

fn removed_key(key: &str) -> String {
    format!("removed/{key}")
}

fn waiting_key(key: &str) -> String {
    format!("waiting/{key}")
}

fn class_key(class: Class, seq: i64, key: &str) -> String {
    format!("class/{}/{seq:020}/{key}", class.digit())
}

/// A waiting page's version and, after it, the class it waits under.
fn waiting_value(version: &Version, class: Class) -> String {
    format!("{}\t{}", Version { stripped: None, ..version.clone() }.value(), class.digit())
}

fn waiting_class(raw: &[u8]) -> Option<Class> {
    raw.split(|byte| *byte == b'\t').nth(5).filter(|digit| digit.len() == 1).and_then(|digit| Class::from_digit(digit[0]))
}

/// A page an input gave back, noted for the bulk lane to read again from bulk file `file`.
fn bulk_replan_key(file: i64, key: &str) -> String {
    format!("{BULK_REPLAN}{file:020}/{key}")
}

fn bulk_left_key(key: &str) -> String {
    format!("{BULK_LEFT}{key}")
}

fn replan_key(seq: i64, key: &str) -> String {
    format!("replan/{seq:020}/{key}")
}

fn site_key(domain: &str) -> String {
    format!("sites/{domain}")
}

fn missing_key(seq: i64) -> String {
    format!("missing/{seq:020}")
}

/// Why a change file was passed by: its number is not indexed yet, or the file could not be read or decoded.
enum Unread {
    NotNumbered,
    Failed(String),
}

/// Where a buffered page was read, which says what a restart reads again for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    /// A change file read in order: the kept cursor stays before it.
    Log(i64),
    /// A change file read late: it stays on the missing list.
    Late(i64),
    /// `current/`: the backfill's kept place stays before it.
    Backfill,
    /// A waiting page's change file: the page stays waiting.
    Replan,
    /// A bulk file read in order: the kept bulk cursor stays before it.
    Bulk(i64),
    /// A bulk file the passage lane reads: the kept passage cursor stays before it.
    Passages(i64),
}

/// One page waiting in the input being filled.
#[derive(Clone, Debug)]
pub struct Planned {
    pub key: String,
    pub url: String,
    pub host: String,
    pub content_sha1: String,
    pub recipe: &'static str,
    pub fetched_at: String,
    pub texts: Vec<Text>,
    /// Only the page text of a page that has passages; they are planned when the page is next seen with `page_first` off.
    pub page_only: bool,
    /// The change file that holds the version's row.
    pub seq: i64,
    pub task_id: String,
    pub source: Source,
    pub stripped: Option<usize>,
}

impl Planned {
    fn version(&self) -> Version {
        Version {
            content_sha1: self.content_sha1.clone(),
            fetched_at: self.fetched_at.clone(),
            page_only: self.page_only,
            seq: Some(self.seq),
            task_id: self.task_id.clone(),
            stripped: self.stripped,
        }
    }
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Counts {
    pub files: u64,
    pub pages: u64,
    pub planned: u64,
    /// Pages whose text no planned recipe reads; they keep the vectors they have.
    pub other_recipe: u64,
    pub refused: u64,
    /// Pages of sites the crawl list does not hold.
    pub unlisted: u64,
    /// Pages the set has no rule taking: an unlisted or shut host, or off a whole site's paths.
    pub outside_set: u64,
    /// Pages of a news site with no date in `published` or the URL path, left out.
    pub undated: u64,
    /// Such pages typed `article`, taken because the set's `undated` is `article`.
    pub undated_article_in: u64,
    /// Such pages of a news site with `hubs`, taken as its hub pages.
    pub undated_hub_in: u64,
    /// Pages of a news site dated before its `since`.
    pub before_since: u64,
    /// New pages of sites whose index cap is reached.
    pub over_cap: u64,
    pub unchanged: u64,
    /// Versions older than the one already planned, from change files read late.
    pub older: u64,
    /// Pages the log removed, whose planned versions are forgotten.
    pub removed: u64,
    /// Rows of tasks taken back, which every reader drops.
    pub withdrawn: u64,
    /// Change files read after later ones, because they were numbered late.
    pub late: u64,
    pub over_budget: u64,
    pub no_room: u64,
    /// Passes whose log phase stopped before a change file as the rest lane was full.
    pub log_held: u64,
    /// Pages left with too little text of their own once their site's template lines are out.
    pub thin: u64,
    /// Error, challenge and utility pages.
    pub junk: u64,
    /// Pages planned again at a version planned before, as their template lines changed.
    pub restripped: u64,
    /// Pages planned in the fresh lane, of `planned`.
    pub fresh: u64,
    /// Pages planned with their page text alone, of `planned`.
    pub page_only: u64,
    /// Pages planned for their passages alone, their page text planned before, of `planned`.
    pub parts: u64,
    /// Pages the passage lane planned, of `parts`, and their texts.
    pub passages: u64,
    pub passage_texts: u64,
    /// Bulk files the passage lane read through, and pages it read and left: not planned with their page text alone, or not of a reference site.
    pub passage_files: u64,
    pub passage_passed: u64,
    /// Pages left for budget or room, kept waiting to be planned from their change file.
    pub waiting: u64,
    /// Pages left for budget or room while `max_waiting` pages already waited, left to the backfill.
    pub not_kept: u64,
    /// Waiting pages read again from their change file, of `pages`.
    pub replanned: u64,
    /// Pages read from `current/` by the backfill, of `pages`.
    pub backfill: u64,
    /// Bulk files the lane read through in order, their pages counted in `pages`.
    pub bulk_files: u64,
    /// Bulk-feed versions the backfill met while the lane is on, noted for the lane to plan from their files.
    pub bulk_noted: u64,
    pub shards: u64,
    /// Failed reads of a shard, and shards the backfill went past after failing to read them.
    pub shard_failures: u64,
    pub shards_skipped: u64,
    pub inputs: u64,
    pub handed_over: u64,
    pub expired: u64,
    pub dropped: u64,
    /// Waiting pages let go to keep a page of a better class waiting, of `waiting`.
    pub evicted: u64,
    /// By class, best first, pages of the log that asked for a place outside the fresh lane, and pages planned outside it.
    pub asked_by_class: [u64; CLASSES],
    pub planned_by_class: [u64; CLASSES],
}

/// Time spent since the start reading the log and planning waiting pages, and within that waiting on change files and on input writes.
#[derive(Debug, Default, Clone)]
pub struct Spent {
    pub log: Duration,
    pub log_reads: Duration,
    pub replan: Duration,
    pub replan_reads: Duration,
    pub input_writes: Duration,
}

/// What became of a page the planner considered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Considered {
    Taken(Lane),
    /// Refused for budget or room, and kept waiting.
    Waiting,
    /// Not to be planned at this version.
    Passed,
}

/// Pages dated within `Settings::fresh` go ahead of the rest and outside the budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lane {
    Fresh,
    Rest,
}

impl Lane {
    const ALL: [Lane; 2] = [Lane::Fresh, Lane::Rest];

    fn of(entry: &Value) -> Lane {
        if entry["lane"] == "fresh" {
            Lane::Fresh
        } else {
            Lane::Rest
        }
    }
}

/// A shard of `current/` being read for the backfill, its pages arriving as they are read.
struct Reading {
    shard: usize,
    pages: mpsc::Receiver<PageRow>,
    done: JoinHandle<Result<usize>>,
    /// The last key taken from it.
    last: Option<String>,
    /// A page taken from it but left for want of a place its class could take, read first next time.
    held: Option<PageRow>,
}

/// The pages of one lane waiting to be written as an input.
#[derive(Default)]
struct Buffer {
    pages: Vec<Planned>,
    at: HashMap<String, usize>,
    /// Pages no recipe has planned before, by domain, so the buffer counts toward index caps.
    new: HashMap<String, u64>,
    chars: usize,
    since: Option<Instant>,
    /// Pages by the change file read in order, and read late, that they came from.
    log: BTreeMap<i64, usize>,
    late: BTreeMap<i64, usize>,
    bulk: BTreeMap<i64, usize>,
    passages: BTreeMap<i64, usize>,
    backfill: usize,
    texts: usize,
    /// The tasks its pages were charged, crawl and bulk.
    charged: [f64; 2],
}

impl Buffer {
    fn fill(&self, caps: Caps) -> f64 {
        caps.fill(self.pages.len(), self.chars, self.texts)
    }

    fn count(&mut self, source: Source, add: bool) {
        let tally = |counts: &mut BTreeMap<i64, usize>, seq: i64| {
            let count = counts.entry(seq).or_default();
            *count = if add { *count + 1 } else { count.saturating_sub(1) };
            if *count == 0 {
                counts.remove(&seq);
            }
        };
        match source {
            Source::Log(seq) => tally(&mut self.log, seq),
            Source::Late(seq) => tally(&mut self.late, seq),
            Source::Bulk(seq) => tally(&mut self.bulk, seq),
            Source::Passages(seq) => tally(&mut self.passages, seq),
            Source::Backfill if add => self.backfill += 1,
            Source::Backfill => self.backfill = self.backfill.saturating_sub(1),
            Source::Replan => {}
        }
    }

    fn push(&mut self, planned: Planned) {
        self.count(planned.source, true);
        self.at.insert(planned.key.clone(), self.pages.len());
        self.chars += chars_of(&planned);
        self.texts += planned.texts.len();
        self.pages.push(planned);
        self.since.get_or_insert_with(Instant::now);
    }

    /// Takes a page out, as a removal in the log does.
    fn remove(&mut self, key: &str) -> bool {
        let Some(at) = self.at.remove(key) else { return false };
        let gone = self.pages.swap_remove(at);
        if let Some(moved) = self.pages.get(at) {
            self.at.insert(moved.key.clone(), at);
        }
        self.count(gone.source, false);
        self.chars -= chars_of(&gone);
        self.texts -= gone.texts.len();
        if self.pages.is_empty() {
            self.since = None;
        }
        true
    }

    fn replace(&mut self, at: usize, planned: Planned) {
        self.count(self.pages[at].source, false);
        self.count(planned.source, true);
        self.chars = self.chars - chars_of(&self.pages[at]) + chars_of(&planned);
        self.texts = self.texts - self.pages[at].texts.len() + planned.texts.len();
        self.pages[at] = planned;
    }
}

/// An input cut from a lane and being written; it is saved once it and every input cut before it are written.
struct Writing {
    lane: Lane,
    /// Its pages, their texts dropped once encoded.
    buffer: Buffer,
    input_key: String,
    entry: String,
    file: Bytes,
    /// The backfill's place, kept once the input is saved.
    backfill: Option<(usize, Option<String>)>,
    /// The write under way; None once the input is written.
    write: Option<JoinHandle<Result<()>>>,
}

impl Writing {
    /// Waits for the input to be written; a failed write is started again and its error returned.
    async fn written(&mut self, temp: &Bucket) -> Result<()> {
        let Some(write) = self.write.as_mut() else { return Ok(()) };
        let outcome = write.await.map_err(anyhow::Error::from).and_then(|written| written);
        self.write = outcome.is_err().then(|| write_input(temp.clone(), self.input_key.clone(), self.file.clone()));
        outcome
    }
}

pub struct Planner {
    pub settings: Settings,
    pub state: Arc<State>,
    pub pages: Bucket,
    pub temp: Bucket,
    pub redis: ConnectionManager,
    pub room: Room,
    /// Where the backfill reads `current/`.
    pub current: Option<Bucket>,
    pub counts: Counts,
    pub spent: Spent,
    listed: Option<Listed>,
    listed_modified: Option<std::time::SystemTime>,
    set: Option<Arc<Set>>,
    reading: Option<Reading>,
    /// The next shard, read from its first key while this one is taken, so its pick is done by the time it is wanted.
    next_reading: Option<Reading>,
    /// When the backfill reads again: its next sweep once it has read every shard, or a while after a shard failed.
    next_sweep: Option<Instant>,
    /// The shard the backfill last failed to read, and how many times in a row.
    failing: (usize, u32),
    /// By class, the last change file the re-plan read this sweep.
    replan_after: [i64; CLASSES],
    /// The worst class the backfill's sweep reads.
    backfill_class: Class,
    set_modified: Option<std::time::SystemTime>,
    /// The Unix time the held set was built, or its file written when it does not say.
    set_built: Option<f64>,
    set_warned: Option<Instant>,
    /// When the API may be asked for room again mid-pass.
    ask_room_at: Option<Instant>,
    fresh: Buffer,
    rest: Buffer,
    /// Inputs cut and not yet saved, in the order cut.
    writing: VecDeque<Writing>,
    read_through: i64,
    budget: Budget,
    /// By class, the places the log asked for in its last passes; a page leaves as many for the log's better classes.
    demand: [usize; CLASSES],
    /// By class, the places the log asked for so far this pass.
    pass_asked: [usize; CLASSES],
    /// By class, the waiting pages the re-plan reads next; a page from the log leaves as many for better classes.
    wanting: [usize; CLASSES],
    fresh_budget: Budget,
    /// Pages handed over, at no more than both lanes' budgets allow; None when they allow none, so inputs left from before still go.
    handing: Option<Budget>,
    /// Pages and inputs of the rest lane cut, the saved ones counted at the start.
    rest_cut: (usize, usize),
    /// Inputs waiting for room, by lane.
    pending: [usize; 2],
    missing: BTreeMap<i64, Instant>,
    /// Late files read or given up whose pages may still be buffered; forgotten once none are.
    settled: Vec<i64>,
    /// The cursor last kept on disk.
    kept_cursor: i64,
    bulk_read_through: i64,
    kept_bulk_cursor: i64,
    bulk_budget: Budget,
    /// The bulk file being planned and its pages not yet considered.
    bulk_file: Option<(i64, VecDeque<PageRow>)>,
    /// A bulk file number not indexed yet, and the Unix time the lane first found it so, kept on disk.
    bulk_hole: Option<(i64, f64)>,
    /// The last bulk file the lane read again for pages given back, this sweep of them.
    bulk_replan_after: i64,
    /// The last bulk file the passage lane read through, the one kept on disk, its budget in texts, and the file it is reading.
    passage_read_through: i64,
    kept_passage_cursor: i64,
    passage_budget: Budget,
    /// Embed tasks, when the budget is in tasks; the page budgets are then ceilings.
    tasks: Option<Tasks>,
    passage_file: Option<(i64, VecDeque<PageRow>)>,
    /// The bulk file the passage lane last failed to read, and how many times in a row.
    passage_failing: (i64, u32),
    /// Tasks taken back, with the change file that took each back.
    withdrawn: HashMap<String, i64>,
    /// The hour and the pages each site put in the fresh lane in it.
    fresh_sites: (i64, HashMap<String, u32>),
    /// The site template tables, read again when their files change.
    tables: Arc<RwLock<Tables>>,
}

impl Planner {
    pub async fn new(settings: Settings, pages: Bucket, temp: Bucket, redis: ConnectionManager, room: Room) -> Result<Planner> {
        std::fs::create_dir_all(&settings.dir)?;
        let state = Arc::new(State::open_when_free(&settings.dir, LOCK_WAIT).await?);
        let started = Instant::now();
        state.count_sites()?;
        if started.elapsed() > Duration::from_secs(1) {
            println!("planner: counted every domain's planned pages in {:?}", started.elapsed());
        }
        let dropped = state.drop_unnumbered()?;
        if dropped > 0 {
            println!("planner: {dropped} pages waiting without a change file are left to the backfill");
        }
        let read_through = match (state.cursor()?, settings.start_after) {
            (Some(seq), _) | (None, Some(seq)) => seq,
            (None, None) => latest(&pages).await?,
        };
        state.keep_cursor(read_through)?;
        let saved = state.pending()?;
        let pending = pending_by_lane(&saved);
        let rest_cut = saved
            .iter()
            .map(|(_, entry)| serde_json::from_str::<Value>(entry).unwrap_or(Value::Null))
            .filter(|entry| Lane::of(entry) == Lane::Rest)
            .fold((0, 0), |(pages, inputs), entry| (pages + entry["pages"].as_array().map_or(0, Vec::len), inputs + 1));
        let missing = state
            .missing()?
            .into_iter()
            .map(|(seq, since)| {
                (seq, Instant::now().checked_sub(Duration::from_secs_f64((now_us() as f64 / 1e6 - since).max(0.0))).unwrap_or_else(Instant::now))
            })
            .collect();
        let held = settings.budget_at_start;
        // A restart goes on with the pages the budgets had banked, and what they banked while it was down, so an hour's count stays even across it.
        let kept = state.budgets()?;
        let resume = |at: usize, per_hour: f64| Budget::resumed(per_hour, held, kept.map(|(when, tokens)| (when, tokens[at])));
        // Fresh pages read again after a restart stay fresh.
        let (budget, fresh_budget) = (resume(0, settings.pages_per_hour), Budget::new(settings.fresh_per_hour, BUDGET_BANKED));
        // Under a task budget the hand-over goes at its pace, an input a task.
        let pace = if settings.embed_tasks_per_hour > 0.0 {
            settings.embed_tasks_per_hour
        } else {
            settings.pages_per_hour
                + settings.fresh.map_or(0.0, |_| settings.fresh_per_hour)
                + settings.bulk_pages_per_hour
                + settings.passage_texts_per_hour / PASSAGES_A_PAGE
        };
        let kept_tasks = state.task_budgets()?;
        let tasks = (settings.embed_tasks_per_hour > 0.0).then(|| Tasks::new(settings.embed_tasks_per_hour, settings.bulk_task_share, held, kept_tasks));
        if let Some(tasks) = &tasks {
            println!(
                "planner: {} embed tasks an hour, {} of them the bulk feed's, page ceilings {} and {}",
                tasks.per_hour[0] + tasks.per_hour[1],
                tasks.per_hour[1],
                if settings.pages_per_hour < NO_CEILING { settings.pages_per_hour.to_string() } else { "none".into() },
                if settings.bulk_pages_per_hour < NO_CEILING { settings.bulk_pages_per_hour.to_string() } else { "none".into() }
            );
        }
        let (bulk_read_through, bulk_budget, bulk_hole) = (state.bulk_cursor()?, resume(1, settings.bulk_pages_per_hour), state.bulk_hole()?);
        let handing = (pace > 0.0).then(|| resume(2, pace));
        let (passage_read_through, passage_budget) = (state.passage_cursor()?, resume(3, settings.passage_texts_per_hour));
        let withdrawn = state.withdrawn()?;
        let tables = Tables::open(&settings.templates_dir);
        println!("planner: site template tables of {:?} sites (store, recent) in {}", tables.sites(), settings.templates_dir.display());
        let tables = Arc::new(RwLock::new(tables));
        let mut planner = Planner {
            tables,
            settings,
            state,
            pages,
            temp,
            redis,
            room,
            current: None,
            counts: Counts::default(),
            spent: Spent::default(),
            listed: None,
            listed_modified: None,
            set: None,
            reading: None,
            next_reading: None,
            next_sweep: None,
            failing: (usize::MAX, 0),
            replan_after: [0; CLASSES],
            backfill_class: Class::Other,
            set_modified: None,
            set_built: None,
            set_warned: None,
            ask_room_at: None,
            fresh: Buffer::default(),
            rest: Buffer::default(),
            writing: VecDeque::new(),
            read_through,
            budget,
            demand: [0; CLASSES],
            pass_asked: [0; CLASSES],
            wanting: [0; CLASSES],
            fresh_budget,
            handing,
            rest_cut,
            pending,
            missing,
            settled: Vec::new(),
            kept_cursor: read_through,
            bulk_read_through,
            kept_bulk_cursor: bulk_read_through,
            bulk_budget,
            bulk_file: None,
            bulk_hole,
            bulk_replan_after: 0,
            passage_read_through,
            kept_passage_cursor: passage_read_through,
            passage_budget,
            tasks,
            passage_file: None,
            passage_failing: (0, 0),
            withdrawn,
            fresh_sites: (0, HashMap::new()),
        };
        if planner.settings.set_file.is_some() {
            if !planner.reload_set()? {
                return Err(anyhow!("the set in PLANNER_SET_FILE is empty"));
            }
        } else if planner.settings.list_file.is_some() && !planner.reload_list()? {
            return Err(anyhow!("the crawl list in PLANNER_LIST_FILE is empty"));
        }
        let classed = planner.state.class_waiting()?;
        if classed > 0 {
            println!("planner: {classed} waiting pages given the class of their site");
        }
        // A sweep of the shards reads the pages of every class at once; one begun for fewer classes starts again from its first shard.
        let kept = planner.state.backfill_class_or_restart(planner.first_shard())?;
        planner.backfill_class = planner.every_class();
        if kept.is_some_and(|kept| kept != planner.backfill_class) && planner.state.backfill()?.is_some() {
            planner.state.keep_backfill(planner.first_shard(), None)?;
        }
        planner.state.keep_backfill_class(planner.backfill_class)?;
        Ok(planner)
    }

    /// Reads the set again when its file changed; whether a set is held. A set that cannot be read leaves the one held.
    pub fn reload_set(&mut self) -> Result<bool> {
        let Some(path) = self.settings.set_file.clone() else { return Ok(false) };
        let modified = std::fs::metadata(&path).and_then(|meta| meta.modified()).with_context(|| format!("reading {}", path.display()))?;
        if self.set.is_some() && self.set_modified == Some(modified) {
            return Ok(true);
        }
        match std::fs::read(&path).map_err(anyhow::Error::from).and_then(|raw| Set::parse(&raw)) {
            Ok(set) if !set.is_empty() => {
                let written = modified.duration_since(std::time::UNIX_EPOCH).map_or(0.0, |since| since.as_secs_f64());
                let (built, when) = match set.built.as_deref() {
                    Some(raw) => match parse_iso(&raw.replace('Z', "+00:00")) {
                        Some(built) => (built as f64, "built".to_string()),
                        None => (written, format!("with an unparsable build time {raw:?}, its file written")),
                    },
                    None => (written, "with no build time, its file written".to_string()),
                };
                println!("planner: set of {} sites {when} {} read from {}", set.len(), iso((built * 1e6) as i64), path.display());
                let set = Arc::new(set);
                self.state.use_set(set.clone());
                self.set = Some(set);
                self.set_modified = Some(modified);
                // The same build rewritten keeps the hourly warning's timer.
                if self.set_built != Some(built) {
                    self.set_warned = None;
                }
                self.set_built = Some(built);
                if let Some(warning) = self.stale_set_warning(Instant::now()) {
                    eprintln!("{warning}");
                }
            }
            Ok(_) => eprintln!("{} holds no sites; keeping the set held", path.display()),
            Err(error) => eprintln!("reading the set {}: {error:#}; keeping the set held", path.display()),
        }
        Ok(self.set.is_some())
    }

    /// How long ago the held set was built.
    pub fn set_age(&self) -> Option<Duration> {
        self.set_built.map(|built| Duration::from_secs_f64((now_us() as f64 / 1e6 - built).max(0.0)))
    }

    /// The warning due at `now` for a set older than two days: when it is read, then once an hour.
    pub fn stale_set_warning(&mut self, now: Instant) -> Option<String> {
        let age = self.set_age().filter(|age| *age > SET_STALE)?;
        if self.set_warned.is_some_and(|warned| now.saturating_duration_since(warned) < SET_WARN_EVERY) {
            return None;
        }
        self.set_warned = Some(now);
        Some(format!("planner: the set was built {:.1} days ago; check that it is still pulled", age.as_secs_f64() / 86_400.0))
    }

    /// Reads the crawl list again when its file changed; whether a list is held. A list that cannot be read leaves the one held.
    pub fn reload_list(&mut self) -> Result<bool> {
        let Some(path) = self.settings.list_file.clone() else { return Ok(false) };
        let modified = std::fs::metadata(&path).and_then(|meta| meta.modified()).with_context(|| format!("reading {}", path.display()))?;
        if self.listed.is_some() && self.listed_modified == Some(modified) {
            return Ok(true);
        }
        match std::fs::read(&path).map_err(anyhow::Error::from).and_then(|raw| Listed::parse(&raw)) {
            Ok(listed) if !listed.is_empty() => {
                println!("planner: crawl list of {} sites read from {}", listed.len(), path.display());
                self.listed = Some(listed);
                self.listed_modified = Some(modified);
            }
            Ok(_) => eprintln!("{} holds no sites; keeping the list held", path.display()),
            Err(error) => eprintln!("reading the crawl list {}: {error:#}; keeping the list held", path.display()),
        }
        Ok(self.listed.is_some())
    }

    fn keep_budgets(&mut self) -> Result<()> {
        let handing = self.handing.as_mut().map_or(0.0, Budget::banked);
        let passages = if self.settings.passage_texts_per_hour > 0.0 { self.passage_budget.banked() } else { f64::NAN };
        let tokens = [self.budget.banked(), self.bulk_budget.banked(), handing, passages];
        let at = now_us() as f64 / 1e6;
        if let Some(tasks) = self.tasks.as_mut() {
            self.state.keep_task_budgets(at, tasks.banked())?;
        }
        self.state.keep_budgets(at, tokens)
    }

    /// Reads the site template tables again when their files changed.
    pub async fn reload_tables(&mut self) {
        let mut tables = self.tables.read().unwrap_or_else(|poisoned| poisoned.into_inner()).clone();
        let reloaded = tokio::task::spawn_blocking(move || tables.reload().then_some(tables)).await;
        if let Ok(Some(tables)) = reloaded {
            let sites = tables.sites();
            *self.tables.write().unwrap_or_else(|poisoned| poisoned.into_inner()) = tables;
            println!("planner: site template tables of {sites:?} sites read from {}", self.settings.templates_dir.display());
        }
    }

    /// The page's v2 text without its site's template lines.
    fn cleaned(&self, page: &PageRow) -> Cleaned {
        let tables = self.tables.read().unwrap_or_else(|poisoned| poisoned.into_inner());
        let table = tables.get(domain_of_key(&page.key));
        Cleaned::of(&page.record, table.as_ref().map(|table| table as &dyn Levels))
    }

    /// Reads what the log added since the last pass, writes the inputs that are due and hands over what the API has room for; whether it read anything.
    pub async fn pass(&mut self) -> Result<bool> {
        let reloaded = if self.settings.set_file.is_some() { self.reload_set() } else { self.reload_list() };
        if let Err(error) = reloaded {
            eprintln!("{error:#}");
        }
        self.reload_tables().await;
        // Inputs written before a restart go out first, at the budgets' pace.
        self.hand_over_unless_held().await?;
        // A failed write leaves its input and those cut after it unsaved.
        self.save_written(0).await?;
        self.forget_dropped().await?;
        let latest = latest(&self.pages).await?;
        self.pass_asked = [0; CLASSES];
        self.wanting = [0; CLASSES];
        // The re-plan's files a pass go to the best classes first, so only as many are counted.
        let (mut files, most) = (REPLAN_FILES_PER_PASS, self.settings.max_pending * self.settings.pages_per_input);
        for class in Class::ALL {
            if files == 0 {
                break;
            }
            let after = &mut self.replan_after[class as usize];
            let (mut pages, mut read) = self.state.waiting_ahead(class, *after, files, most)?;
            // A class read through to its last file starts again from its first.
            if pages == 0 && *after > 0 {
                *after = 0;
                (pages, read) = self.state.waiting_ahead(class, 0, files, most)?;
            }
            (self.wanting[class as usize], files) = (pages, files - read);
        }
        let mut read = self.read_late().await?;
        let ahead: Vec<i64> = (self.read_through + 1..=latest).take(FILES_PER_PASS.saturating_sub(read)).collect();
        let (pages, started) = (self.pages.clone(), Instant::now());
        let mut fetched =
            stream::iter(ahead).map(|seq| Ahead(tokio::spawn(fetch(pages.clone(), seq))).map(move |rows| (seq, rows))).buffered(self.settings.reads.max(1));
        loop {
            let waited = Instant::now();
            // With the rest lane full, the log waits in its files, read again in order, rather than as waiting pages, each read again from its own file.
            if self.inputs_held(Lane::Rest) >= self.settings.max_pending {
                self.counts.log_held += 1;
                break;
            }
            let Some((seq, rows)) = fetched.next().await else { break };
            self.spent.log_reads += waited.elapsed();
            match rows?? {
                Ok(rows) => {
                    self.take(rows, seq, false).await?;
                    read += 1;
                }
                Err(why) => self.note_missing(seq, &why)?,
            }
            self.advance(seq)?;
        }
        self.spent.log += started.elapsed();
        // A log phase that read no file says nothing of the next; a higher demand counts at once, a lower one over a few.
        if read > 0 {
            for (demand, asked) in self.demand.iter_mut().zip(self.pass_asked) {
                *demand = asked.max((3 * *demand + asked) / 4);
            }
        }
        let started = Instant::now();
        let replanned = self.replan().await;
        self.spent.replan += started.elapsed();
        let (replanned, stopped) = replanned?;
        let bulked = self.bulk().await?;
        // The backfill never takes a place the re-plan stopped short of for its class or a better one; past the re-plan's file cap or sweep, they share it.
        let backfilled = self.backfill(stopped).await?;
        // The passage lane takes what the backfill leaves of the passage budget, so a sweep held on it always goes on.
        let passaged = self.passages().await?;
        for lane in Lane::ALL {
            let after = if lane == Lane::Fresh { self.settings.fresh_flush_after } else { self.settings.flush_after };
            if self.buffer(lane).since.is_some_and(|since| since.elapsed() >= after) {
                self.flush_lane(lane).await?;
            }
        }
        self.save_written(0).await?;
        self.hand_over().await?;
        self.keep_budgets()?;
        Ok(read > 0 || replanned || bulked || passaged || backfilled)
    }

    /// Plans waiting pages from the change files that hold them, best class first and oldest first within it, while the budget and the rest lane's room hold an input's worth beyond what the log last asked for of the class and better; whether it took any, and the class it stopped at while pages still wait. Up to `reads` files are fetched ahead, each only while the budget and room would still hold an input's worth once the waiting pages of the files before it were taken, so a pass stopping for either leaves no fetched file unread.
    async fn replan(&mut self) -> Result<(bool, Option<Class>)> {
        let (mut took, mut listed) = (false, 0);
        for class in Class::ALL {
            if self.state.class_count(class) <= 0 {
                continue;
            }
            let reserve = self.reserve(class, Source::Replan);
            // An input's worth, or the fewer pages counted in reach at the pass's start, which the log left for them.
            let worth = match self.wanting[class as usize] {
                0 => self.settings.pages_per_input,
                wanting => wanting.min(self.settings.pages_per_input),
            };
            let (mut swept, mut after) = (false, self.replan_after[class as usize]);
            let mut ahead: VecDeque<(i64, usize, Ahead<Fetched>)> = VecDeque::new();
            loop {
                if self.inputs_held(Lane::Rest) >= self.settings.max_pending {
                    return Ok((took, None));
                }
                if !self.crawl_holds(reserve, worth) || !self.room_after(reserve) {
                    return Ok((took, (self.state.waiting_count() > 0).then_some(class)));
                }
                while ahead.len() < self.settings.reads.max(1) && listed < REPLAN_FILES_PER_PASS && !swept {
                    let expected: usize = ahead.iter().map(|(_, waiting, _)| waiting).sum();
                    if !self.crawl_holds(expected + reserve, worth) || !self.has_room_after(expected + reserve) {
                        break;
                    }
                    match self.state.replan_group(class, after)? {
                        Some((seq, keys)) => {
                            (after, listed) = (seq, listed + 1);
                            ahead.push_back((seq, keys.len(), Ahead(tokio::spawn(fetch(self.pages.clone(), seq)))));
                        }
                        None => swept = true,
                    }
                }
                let waited = Instant::now();
                let Some((seq, _, fetching)) = ahead.pop_front() else {
                    if !swept {
                        return Ok((took, None));
                    }
                    self.replan_after[class as usize] = 0;
                    break;
                };
                let rows = fetching.await;
                self.spent.replan_reads += waited.elapsed();
                self.replan_after[class as usize] = seq;
                let keys = match self.state.replan_group(class, seq - 1)? {
                    Some((at, keys)) if at == seq => keys,
                    _ => continue,
                };
                let rows = match rows?? {
                    Ok(rows) => rows,
                    // Past the cursor an unnumbered file is one the log expired, index and all.
                    Err(Unread::NotNumbered) if seq <= self.read_through => Vec::new(),
                    Err(_) => continue,
                };
                let mut found = HashSet::new();
                for row in rows {
                    let ChangeRow::Page(page) = row else { continue };
                    let held = if keys.contains(&page.key) { self.state.waiting(&page.key)? } else { None };
                    if held.is_none_or(|held| held.seq != Some(seq) || held.content_sha1 != page.record.content_sha1) {
                        continue;
                    }
                    // The log's share holds within a file too; the file is read again from its start next pass.
                    if !self.has_place(reserve) {
                        self.replan_after[class as usize] = seq - 1;
                        return Ok((took, Some(class)));
                    }
                    let key = page.key.clone();
                    found.insert(key.clone());
                    took = true;
                    self.counts.replanned += 1;
                    // A page taken stops waiting when its input is saved, so a crash before that loses nothing.
                    match self.consider(*page, Source::Replan) {
                        Considered::Taken(lane) => self.write_when_full(lane).await?,
                        Considered::Passed if !self.unsaved_anywhere(&key) => self.state.unwait(&key)?,
                        Considered::Passed | Considered::Waiting => {}
                    }
                }
                // A change file gone from the log leaves its pages to the backfill.
                for key in keys.iter().filter(|key| !found.contains(*key) && !self.unsaved_anywhere(key)) {
                    self.state.unwait_from(class, seq, key)?;
                }
            }
        }
        Ok((took, None))
    }

    /// The places a page of `class` leaves for better ones: from the log, what the log's better classes have yet to ask for this pass and their waiting pages the re-plan reads next; from elsewhere, what the log last asked for of its class and better.
    fn reserve(&self, class: Class, from: Source) -> usize {
        match from {
            // A bulk page has its own budget, and room, with its file; so do the passages of one.
            Source::Bulk(_) | Source::Passages(_) => 0,
            Source::Log(_) | Source::Late(_) => Class::ALL[..class as usize]
                .iter()
                .map(|better| self.demand[*better as usize].saturating_sub(self.pass_asked[*better as usize]) + self.wanting[*better as usize])
                .sum(),
            // The budget at its cap and an empty rest lane always hold an input's worth beyond, so a quiet log holds back nothing for long.
            Source::Replan | Source::Backfill => {
                let most = (Budget::cap(self.settings.pages_per_hour) as usize).min(self.settings.max_pending * self.pages_per_rest_input());
                self.demand[..=class as usize].iter().sum::<usize>().min(most.saturating_sub(self.settings.pages_per_input))
            }
        }
    }

    /// Whether the budget and the rest lane's room hold a page beyond `reserve`.
    fn has_place(&mut self, reserve: usize) -> bool {
        self.crawl_holds(reserve, 1) && self.room_after(reserve)
    }

    /// Whether the crawl's budgets, in pages and in tasks, hold `pages` beyond `reserve`.
    fn crawl_holds(&mut self, reserve: usize, pages: usize) -> bool {
        let per_input = self.pages_per_rest_input() as f64;
        self.budget.holds_after(reserve, pages) && self.tasks.as_mut().is_none_or(|tasks| tasks.holds(Payer::Crawl, (reserve + pages) as f64 / per_input))
    }

    /// Whether the bulk feed's budgets hold a page.
    fn bulk_has(&mut self) -> bool {
        self.bulk_budget.has() && self.tasks.as_mut().is_none_or(|tasks| tasks.holds(Payer::Bulk, 0.0))
    }

    /// Whether the passage lane's budgets hold a text; its tasks are the bulk feed's.
    fn passage_has(&mut self) -> bool {
        self.passage_budget.has() && self.tasks.as_mut().is_none_or(|tasks| tasks.holds(Payer::Bulk, 0.0))
    }

    fn caps(&self) -> Caps {
        Caps { pages: self.settings.pages_per_input, chars: self.settings.chars_per_input, texts: self.settings.texts_per_input }
    }

    /// Whether the rest lane has room for a page beyond `reserve` pages; with none kept, the cap on its inputs alone says.
    fn room_after(&self, reserve: usize) -> bool {
        reserve == 0 || self.has_room_after(reserve)
    }

    /// The worst class the set takes pages of, so a sweep reads every class.
    fn every_class(&self) -> Class {
        Class::ALL.iter().rev().copied().find(|class| self.set.as_ref().is_none_or(|set| set.has(*class))).unwrap_or(Class::Other)
    }

    fn class_of(&self, key: &str) -> Class {
        self.set.as_ref().map_or(Class::Other, |set| set.class(domain_of_key(key)))
    }

    /// Whether the rest lane would still have room for another input once `pages` more were buffered in it.
    fn has_room_after(&self, pages: usize) -> bool {
        let room = self.settings.max_pending.saturating_sub(self.inputs_held(Lane::Rest)) * self.pages_per_rest_input();
        self.rest.pages.len() + pages < room
    }

    /// The pages a rest input holds, as those cut held on average, which their characters may keep under `pages_per_input`.
    fn pages_per_rest_input(&self) -> usize {
        match self.rest_cut {
            (_, 0) => self.settings.pages_per_input,
            (pages, inputs) => (pages / inputs).clamp(1, self.settings.pages_per_input),
        }
    }

    /// Whether a version of `key` is buffered or in an input not yet saved; saving it stops the page waiting.
    fn unsaved_anywhere(&self, key: &str) -> bool {
        self.held(false).any(|buffer| buffer.at.contains_key(key))
    }

    /// Plans bulk files in order, a page at a time, while the lane's own budget holds a page and the rest lane holds under half of `max_pending` inputs, so the log keeps the other half; whether it took any.
    async fn bulk(&mut self) -> Result<bool> {
        if self.settings.bulk_pages_per_hour <= 0.0 {
            return Ok(false);
        }
        let (mut took, mut opened) = (self.bulk_replan().await?, 0);
        loop {
            let open = self.bulk_file.as_ref().map(|(seq, pages)| (*seq, pages.is_empty()));
            // A file read through is done whatever is left; a page, or a new file, needs room and budget.
            if !matches!(open, Some((_, true))) && (self.inputs_held(Lane::Rest) >= self.settings.max_pending / 2 || !self.bulk_has()) {
                break;
            }
            match open {
                Some((seq, true)) => {
                    self.bulk_file = None;
                    self.bulk_read_through = seq;
                    let cursor = self.bulk_cursor_after(false);
                    if cursor > self.kept_bulk_cursor {
                        self.state.keep_bulk_cursor(cursor)?;
                        self.kept_bulk_cursor = cursor;
                    }
                    self.counts.bulk_files += 1;
                }
                Some((seq, false)) => {
                    let page = self.bulk_file.as_mut().and_then(|(_, pages)| pages.pop_front()).expect("a page left");
                    took = true;
                    if let Considered::Taken(lane) = self.consider(page, Source::Bulk(seq)) {
                        self.write_when_full(lane).await?;
                    }
                }
                None => {
                    if opened == BULK_FILES_PER_PASS || !self.open_bulk_file().await? {
                        break;
                    }
                    opened += 1;
                }
            }
        }
        Ok(took)
    }

    /// Plans again, each from its own bulk file, pages inputs gave back, a file at a time while the lane has room and budget, leaving to the backfill those it does not plan; whether it took any.
    async fn bulk_replan(&mut self) -> Result<bool> {
        let mut took = false;
        for _ in 0..BULK_FILES_PER_PASS {
            if self.inputs_held(Lane::Rest) >= self.settings.max_pending / 2 || !self.bulk_has() {
                break;
            }
            let Some((file, keys)) = self.state.bulk_replan_group(self.bulk_replan_after)? else {
                self.bulk_replan_after = 0;
                break;
            };
            self.bulk_replan_after = file;
            // Pages taken again and not yet saved stay noted until their input is saved.
            if keys.iter().all(|key| self.unsaved_anywhere(key)) {
                continue;
            }
            let pages = match self.bulk_rows(file).await? {
                Ok(pages) => pages,
                // A file the lane read before has an index; without one now, it expired, index and all.
                Err(Unread::NotNumbered) if file <= self.bulk_read_through => VecDeque::new(),
                Err(Unread::NotNumbered) => continue,
                Err(Unread::Failed(why)) => {
                    eprintln!("{why}; read again later for its pages given back");
                    continue;
                }
            };
            let (mut found, mut whole) = (HashSet::new(), true);
            for page in pages.into_iter().filter(|page| keys.contains(&page.key)) {
                if self.inputs_held(Lane::Rest) >= self.settings.max_pending / 2 || !self.bulk_has() {
                    whole = false;
                    break;
                }
                let key = page.key.clone();
                found.insert(key.clone());
                took = true;
                match self.consider(page, Source::Replan) {
                    Considered::Taken(lane) => self.write_when_full(lane).await?,
                    Considered::Passed if !self.unsaved_anywhere(&key) => self.state.leave_bulk(file, &key)?,
                    Considered::Passed | Considered::Waiting => {}
                }
            }
            // A page its file no longer holds is the backfill's.
            for key in keys.iter().filter(|key| whole && !found.contains(*key) && !self.unsaved_anywhere(key)) {
                self.state.leave_bulk(file, key)?;
            }
        }
        Ok(took)
    }

    /// Bulk file `seq`'s pages, none for a file gone.
    async fn bulk_rows(&self, seq: i64) -> Result<std::result::Result<VecDeque<PageRow>, Unread>> {
        let key = match feed_index(&self.pages, &BULK, seq).await {
            Ok(Some(key)) => key,
            Ok(None) => return Ok(Err(Unread::NotNumbered)),
            Err(error) => return Ok(Err(Unread::Failed(format!("{error:#}")))),
        };
        let rows = match self.pages.get(&key).await {
            Ok(file) => match tokio::task::spawn_blocking(move || decode_changes(file, BULK_ORDER + seq)).await? {
                Ok(rows) => rows,
                Err(error) => return Ok(Err(Unread::Failed(format!("decoding bulk file {seq} ({key}): {error:#}")))),
            },
            Err(r2::Error::Missing) => {
                eprintln!("bulk file {seq} ({key}) is gone; going on without it");
                Vec::new()
            }
            Err(error) => return Ok(Err(Unread::Failed(format!("reading bulk file {seq} ({key}): {error}")))),
        };
        // The bulk feed carries pages alone; the compactor ignores anything else in it, and so does the planner.
        Ok(Ok(rows
            .into_iter()
            .filter_map(|row| match row {
                ChangeRow::Page(page) => Some(*page),
                _ => None,
            })
            .collect()))
    }

    /// Reads the next bulk file into `bulk_file`, empty for a number not indexed within `hole_wait`; false while there is none to read yet, or it cannot be read.
    async fn open_bulk_file(&mut self) -> Result<bool> {
        let seq = self.bulk_read_through + 1;
        match feed_latest(&self.pages, &BULK).await {
            Ok(latest) if seq > latest => return Ok(false),
            Ok(_) => {}
            Err(error) => {
                eprintln!("{error:#}; the bulk feed is read again next pass");
                return Ok(false);
            }
        }
        match self.bulk_rows(seq).await? {
            Ok(pages) => self.bulk_file = Some((seq, pages)),
            Err(Unread::NotNumbered) => {
                let now = now_us() as f64 / 1e6;
                let since = match self.bulk_hole {
                    Some((hole, since)) if hole == seq => since,
                    _ => {
                        self.state.keep_bulk_hole(seq, now)?;
                        self.bulk_hole = Some((seq, now));
                        now
                    }
                };
                if now - since < self.settings.hole_wait.as_secs_f64() {
                    return Ok(false);
                }
                eprintln!("bulk file {seq} was never numbered; going on without it");
                self.bulk_file = Some((seq, VecDeque::new()));
            }
            Err(Unread::Failed(why)) => {
                eprintln!("{why}; read again next pass");
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Plans the passages of reference pages the bulk lane planned with their page text alone, a bulk file at a time from the first, while the passage budget holds a text and the rest lane holds under half of `max_pending` inputs; whether it took any.
    async fn passages(&mut self) -> Result<bool> {
        if self.settings.passage_texts_per_hour <= 0.0 {
            return Ok(false);
        }
        let (mut took, mut opened) = (false, 0);
        loop {
            let open = self.passage_file.as_ref().map(|(seq, pages)| (*seq, pages.is_empty()));
            if !matches!(open, Some((_, true))) && (self.inputs_held(Lane::Rest) >= self.settings.max_pending / 2 || !self.passage_has()) {
                break;
            }
            match open {
                Some((seq, true)) => {
                    self.passage_file = None;
                    self.passage_read_through = seq;
                    let cursor = self.passage_cursor_after(false);
                    if cursor > self.kept_passage_cursor {
                        self.state.keep_passage_cursor(cursor)?;
                        self.kept_passage_cursor = cursor;
                    }
                    self.counts.passage_files += 1;
                }
                Some((seq, false)) => {
                    let page = self.passage_file.as_mut().and_then(|(_, pages)| pages.pop_front()).expect("a page left");
                    if let Considered::Taken(lane) = self.consider(page, Source::Passages(seq)) {
                        took = true;
                        self.write_when_full(lane).await?;
                    }
                }
                None => {
                    if opened == BULK_FILES_PER_PASS || !self.open_passage_file().await? {
                        break;
                    }
                    opened += 1;
                }
            }
        }
        Ok(took)
    }

    /// Reads into `passage_file` the next bulk file whose pages the bulk lane planned and saved, empty for one no longer numbered or failing to be read `PASSAGE_FILE_TRIES` times in a row; false while there is none, or it cannot be read yet.
    async fn open_passage_file(&mut self) -> Result<bool> {
        let seq = self.passage_read_through + 1;
        if seq > self.kept_bulk_cursor {
            return Ok(false);
        }
        match self.bulk_rows(seq).await? {
            Ok(pages) => self.passage_file = Some((seq, pages)),
            Err(Unread::NotNumbered) => self.passage_file = Some((seq, VecDeque::new())),
            Err(Unread::Failed(why)) => {
                let failures = if self.passage_failing.0 == seq { self.passage_failing.1 + 1 } else { 1 };
                self.passage_failing = (seq, failures);
                if failures < PASSAGE_FILE_TRIES {
                    eprintln!("{why}; the passage lane reads it again next pass");
                    return Ok(false);
                }
                eprintln!("THE PASSAGE LANE SKIPS BULK FILE {seq} after {failures} failed reads in a row: {why}");
                self.passage_file = Some((seq, VecDeque::new()));
            }
        }
        Ok(true)
    }

    /// Whether the backfill plans the page's passages alone on the passage budget: a reference site's page planned with its page text alone at this version, while the passage lane is on.
    fn backfill_passages(&self, page: &PageRow) -> bool {
        self.settings.passage_texts_per_hour > 0.0
            && self.set.as_ref().is_some_and(|set| set.reference(&page.record.domain))
            && matches!(self.state.planned_version(RECIPE_V2, &page.key), Ok(Some(planned)) if planned.page_only && planned.content_sha1 == page.record.content_sha1)
    }

    /// Whether the page is planned with its page text alone, its passages left for later: never for a paper, which no lane comes back to and which keeps only its first parts, nor, while the passage lane is on, for a bulk-feed version the bulk lane plans out of order, since the passage lane reads bulk files in order only.
    fn page_first(&self, lane: Lane, page: &PageRow, from: Source) -> bool {
        let out_of_order = page.change_seq < 0 && !matches!(from, Source::Bulk(_)) && self.settings.passage_texts_per_hour > 0.0;
        self.settings.page_first && lane == Lane::Rest && page.record.page_type.as_deref() != Some(PAPER) && !out_of_order
    }

    /// Passages a page gets at most: more for a reference site's while the passage lane is on.
    fn max_passages(&self, record: &Record) -> usize {
        let reference = self.settings.passage_texts_per_hour > 0.0 && self.set.as_ref().is_some_and(|set| set.reference(&record.domain));
        if reference {
            MAX_PASSAGES_REFERENCE
        } else {
            MAX_PASSAGES_V2
        }
    }

    /// Plans pages of `current/` while the budget and the rest lane's room last, starting only once the budget holds an input's worth and reading at most `max_pending` inputs' worth a pass for at most the fresh lane's flush wait, so the log is read between; whether it read any.
    async fn backfill(&mut self, stopped: Option<Class>) -> Result<bool> {
        let reserve = self.reserve(Class::ALL[0], Source::Backfill);
        if !self.settings.backfill || self.current.is_none() || !self.crawl_holds(reserve, self.settings.pages_per_input) || !self.room_after(reserve) {
            return Ok(false);
        }
        let (most, mut read, started, planned) = (self.settings.max_pending * self.settings.pages_per_input, 0, Instant::now(), self.counts.planned);
        loop {
            let slice_over = read > 0 && started.elapsed() >= self.settings.fresh_flush_after;
            let full = self.counts.planned - planned >= most as u64 || read >= READS_PER_PLANNED * most;
            if full || slice_over || self.inputs_held(Lane::Rest) >= self.settings.max_pending || !self.has_place(reserve) {
                return Ok(read > 0);
            }
            if self.reading.is_none() && !self.start_reading()? {
                return Ok(read > 0);
            }
            let reading = self.reading.as_mut().expect("a shard being read");
            let next = match reading.held.take() {
                Some(page) => Ok(Some(page)),
                None => tokio::time::timeout(BACKFILL_WAIT, reading.pages.recv()).await,
            };
            match next {
                Err(_) => return Ok(read > 0),
                Ok(Some(page)) => {
                    // A page goes only with a place beyond what its class leaves to the log and better classes; else the sweep waits on it, as it is the log's spare budget.
                    let class = self.class_of(&page.key);
                    let passage_waits = self.backfill_passages(&page) && !self.passage_has();
                    if passage_waits || stopped.is_some_and(|stopped| stopped <= class) || !self.has_place(self.reserve(class, Source::Backfill)) {
                        self.reading.as_mut().expect("a shard being read").held = Some(page);
                        return Ok(read > 0);
                    }
                    let reading = self.reading.as_mut().expect("a shard being read");
                    reading.last = Some(page.key.clone());
                    read += 1;
                    self.counts.backfill += 1;
                    // While the bulk lane is on, it plans a bulk-feed version from its file, unless the planner refuses the page or the lane left it.
                    if page.change_seq < 0 && self.settings.bulk_pages_per_hour > 0.0 {
                        let file = page.change_seq - BULK_ORDER;
                        let readable = !self.excluded(&page.record.domain.to_lowercase()) && self.admitted(&page.record);
                        if readable && self.state.bulk_left(&page.key)? != Some(file) {
                            self.state.note_bulk(file, &page.key)?;
                            self.counts.bulk_noted += 1;
                            continue;
                        }
                    }
                    if let Considered::Taken(lane) = self.consider(page, Source::Backfill) {
                        self.write_when_full(lane).await?;
                    }
                }
                Ok(None) => {
                    let reading = self.reading.take().expect("a shard being read");
                    let shard = reading.shard;
                    // A shard that failed is read again from the last place kept, after a wait, and the pass goes on.
                    let done = reading.done.await.map_err(anyhow::Error::from).and_then(|read| read);
                    if let Err(error) = &done {
                        self.counts.shard_failures += 1;
                        let failures = if self.failing.0 == shard { self.failing.1 + 1 } else { 1 };
                        if failures < SHARD_TRIES {
                            eprintln!(
                                "reading shard {shard} of {}: {error:#}; the backfill tries again in {:?}",
                                self.settings.current_prefix, self.settings.backfill_retry
                            );
                            self.failing = (shard, failures);
                            self.next_sweep = Some(Instant::now() + self.settings.backfill_retry);
                            return Ok(read > 0);
                        }
                        eprintln!(
                            "THE BACKFILL SKIPS SHARD {shard} of {} after {failures} failed reads in a row, until its next sweep: {error:#}",
                            self.settings.current_prefix
                        );
                        self.counts.shards_skipped += 1;
                    }
                    self.failing = (usize::MAX, 0);
                    // Inputs holding the shard's pages are saved first, as each moves the backfill's place to its own.
                    self.flush().await?;
                    self.counts.shards += u64::from(done.is_ok());
                    if let Some(next) = self.shard_after(shard) {
                        self.state.keep_backfill(next, None)?;
                        continue;
                    }
                    self.state.keep_backfill(self.first_shard(), None)?;
                    // Pages the log passed by, or that came in since, are planned on the next sweep.
                    self.next_sweep = Some(Instant::now() + self.settings.backfill_every);
                    println!("planner: the backfill read its last shard, {shard}; it sweeps again in {:?}", self.settings.backfill_every);
                    self.backfill_class = self.every_class();
                    self.state.keep_backfill_class(self.backfill_class)?;
                    return Ok(read > 0);
                }
            }
        }
    }

    /// Starts reading the backfill's next shard from where it was left, and the one after it from its start; false while a finished sweep waits for the next.
    fn start_reading(&mut self) -> Result<bool> {
        if self.next_sweep.is_some_and(|next| Instant::now() < next) {
            return Ok(false);
        }
        let first = self.first_shard();
        let (shard, after) = self.state.backfill()?.unwrap_or((first, None));
        let (shard, after) = if self.settings.backfill_shards.contains(&shard) { (shard, after) } else { (first, None) };
        let following = self.shard_after(shard);
        let ready = match self.next_reading.take() {
            Some(next) if next.shard == shard && after.is_none() => Some(next),
            // A shard read again after a failure keeps the one after it as read so far.
            Some(next) if Some(next.shard) == following => {
                self.next_reading = Some(next);
                None
            }
            _ => None,
        };
        self.reading = Some(match ready {
            Some(next) => next,
            None => self.spawn_reading(shard, after),
        });
        if let Some(following) = following.filter(|_| self.next_reading.is_none()) {
            self.next_reading = Some(self.spawn_reading(following, None));
        }
        Ok(true)
    }

    /// The first shard of a sweep.
    fn first_shard(&self) -> usize {
        sweep_order(&self.settings.backfill_shards).next().unwrap_or(self.settings.backfill_shards.start)
    }

    /// The shard a sweep reads after `shard`, none after its last.
    fn shard_after(&self, shard: usize) -> Option<usize> {
        sweep_order(&self.settings.backfill_shards).skip_while(|&read| read != shard).nth(1)
    }

    fn spawn_reading(&self, shard: usize, after: Option<String>) -> Reading {
        let reader = ShardReader {
            bucket: self.current.clone().expect("a current/ bucket"),
            prefix: self.settings.current_prefix.clone(),
            handle: Handle::current(),
            ranges_at_once: RANGES_AT_ONCE,
            bytes_at_once: READ_BYTES_AT_ONCE,
        };
        let (send, pages) = mpsc::channel(BACKFILL_AHEAD);
        let (set, langs, from, class) = (self.set.clone(), self.settings.langs.clone(), after.clone(), self.backfill_class);
        let (state, page_first, withdrawn, tables) = (self.state.clone(), self.settings.page_first, self.withdrawn.clone(), self.tables.clone());
        let bulk_through = (self.settings.bulk_pages_per_hour > 0.0).then_some(self.bulk_read_through);
        let passages = self.settings.passage_texts_per_hour > 0.0;
        let done = tokio::task::spawn_blocking(move || {
            let keep = |row: &PageRow| {
                let record = &row.record;
                // While the bulk lane is on, versions from bulk files it has yet to read are its own.
                bulk_through.is_none_or(|through| row.change_seq >= 0 || row.change_seq - BULK_ORDER <= through)
                    && recipe_of(record).is_some_and(|recipe| PLANNED_RECIPES.contains(&recipe))
                    // A page naming no language is read whole, and its text tells.
                    && (lang_wanted(&langs, &record.lang) || record.lang.trim().is_empty() || set.as_ref().is_some_and(|set| set.listed(&record.url)))
                    && set.as_ref().is_none_or(|set| {
                        set.class(domain_of_key(&row.key)) <= class && set.admit_from(&record.url, &record.published, record.page_type.as_deref(), from_bulk(record)).is_ok()
                    })
                    // A version planned before is read whole only when its template lines may have changed.
                    && match state.planned_version(RECIPE_V2, &row.key) {
                        Ok(Some(planned)) if planned.content_sha1 == record.content_sha1 => {
                            planned.page_only && (!page_first || passages && set.as_ref().is_some_and(|set| set.reference(&record.domain)))
                                || planned.stripped.is_none() && tables.read().unwrap_or_else(|poisoned| poisoned.into_inner()).get(domain_of_key(&row.key)).is_some()
                        }
                        _ => true,
                    }
                    // A version as new waits in the log, which is read for it instead.
                    && state.waiting(&row.key).ok().flatten().is_none_or(|held| held.fetched_at <= record.fetched_at)
            };
            reader.read(shard, from.as_deref(), withdrawn, keep, |page| send.blocking_send(page).is_ok())
        });
        Reading { shard, pages, done, last: after, held: None }
    }

    /// Change files missed on the way past: read once they can be; a number never indexed is given up after `hole_wait`, a file that cannot be read is tried until it can.
    async fn read_late(&mut self) -> Result<usize> {
        let mut read = 0;
        for (seq, since) in self.missing.clone() {
            match self.read(seq).await? {
                Ok(()) => {
                    self.counts.late += 1;
                    read += 1;
                }
                Err(Unread::NotNumbered) if since.elapsed() >= self.settings.hole_wait => {
                    eprintln!("change file {seq} was never numbered; going on without it")
                }
                Err(_) => continue,
            }
            self.missing.remove(&seq);
            self.settled.push(seq);
        }
        let settled = self.late_settled(false);
        self.state.settle_missing(&settled)?;
        self.settled.retain(|seq| !settled.contains(seq));
        Ok(read)
    }

    /// Considers every page of change file `seq`; the inner error says why the file cannot be read yet, the outer one fails the pass.
    async fn read(&mut self, seq: i64) -> Result<std::result::Result<(), Unread>> {
        match fetch(self.pages.clone(), seq).await? {
            Ok(rows) => self.take(rows, seq, true).await.map(Ok),
            Err(why) => Ok(Err(why)),
        }
    }

    /// Considers every page of one change file, in file order.
    async fn take(&mut self, rows: Vec<ChangeRow>, seq: i64, late: bool) -> Result<()> {
        for row in rows {
            match row {
                ChangeRow::Page(page) => {
                    let from = if late { Source::Late(page.change_seq) } else { Source::Log(page.change_seq) };
                    if let Considered::Taken(lane) = self.consider(*page, from) {
                        self.write_when_full(lane).await?;
                    }
                }
                ChangeRow::Removed(key) => {
                    // It forgets the version an unsaved input planned, so that input is saved first.
                    if self.unsaved(&key).is_some() {
                        self.save_written(0).await?;
                    }
                    for lane in Lane::ALL {
                        self.buffer_mut(lane).remove(&key);
                    }
                    self.state.forget_key(&key, seq)?;
                    self.counts.removed += 1;
                }
                ChangeRow::TaskWithdrawn(task_id) => {
                    for lane in Lane::ALL {
                        let buffer = self.buffer_mut(lane);
                        let taken: Vec<String> = buffer.pages.iter().filter(|page| page.task_id == task_id).map(|page| page.key.clone()).collect();
                        for key in taken {
                            buffer.remove(&key);
                        }
                    }
                    self.state.withdraw(&task_id, seq)?;
                    self.withdrawn.insert(task_id, seq);
                }
            }
        }
        self.counts.files += 1;
        Ok(())
    }

    fn note_missing(&mut self, seq: i64, why: &Unread) -> Result<()> {
        if let Unread::Failed(why) = why {
            eprintln!("change file {seq} skipped for now: {why}");
        }
        if let btree_map::Entry::Vacant(slot) = self.missing.entry(seq) {
            slot.insert(Instant::now());
            self.state.note_missing(seq, now_us() as f64 / 1e6)?;
        }
        Ok(())
    }

    /// Whole seconds spent since the start.
    fn spent_report(&self) -> String {
        let Spent { log, log_reads, replan, replan_reads, input_writes } = &self.spent;
        let [log, log_reads, replan, replan_reads, input_writes, state_writes] =
            [*log, *log_reads, *replan, *replan_reads, *input_writes, self.state.writing()].map(|spent| spent.as_secs());
        format!(
            "Spent {{ log: {log}s, log_reads: {log_reads}s, replan: {replan}s, replan_reads: {replan_reads}s, input_writes: {input_writes}s, state_writes: {state_writes}s }}"
        )
    }

    /// Takes back the pages of inputs the task API dropped; they are trimmed from its list only once forgotten, so a crash loses none.
    pub async fn forget_dropped(&mut self) -> Result<usize> {
        let dropped: Vec<String> = self.redis.lrange(EMBED_DROPPED, 0, (FILES_PER_PASS * 10) as isize - 1).await?;
        for raw in &dropped {
            let entry: Value = serde_json::from_str(raw).unwrap_or(Value::Null);
            self.state.forget(&entry["pages"], self.settings.bulk_pages_per_hour > 0.0)?;
        }
        if !dropped.is_empty() {
            let () = self.redis.ltrim(EMBED_DROPPED, dropped.len() as isize, -1).await?;
        }
        self.counts.dropped += dropped.len() as u64;
        Ok(dropped.len())
    }

    /// Plans until `stop` turns true, writing what is buffered first.
    pub async fn run(&mut self, mut stop: watch::Receiver<bool>) -> Result<()> {
        let mut reported = Instant::now();
        while !*stop.borrow() {
            let busy = match self.pass().await {
                Ok(busy) => busy,
                Err(error) => {
                    eprintln!("planner pass failed: {error:#}");
                    false
                }
            };
            if reported.elapsed() >= Duration::from_secs(60) {
                println!("planner: through change file {}, {:?}, {}", self.read_through, self.counts, self.spent_report());
                reported = Instant::now();
            }
            if let Some(warning) = self.stale_set_warning(Instant::now()) {
                eprintln!("{warning}");
            }
            if !busy {
                let _ = tokio::time::timeout(self.settings.poll, stop.changed()).await;
            }
        }
        self.flush().await?;
        Ok(())
    }

    /// Marks change file `seq` read and keeps the cursor just before the first change file a buffered page was read from, so a restart reads only those again.
    fn advance(&mut self, seq: i64) -> Result<()> {
        self.read_through = seq;
        let cursor = self.cursor_after(false);
        if cursor > self.kept_cursor {
            self.state.keep_cursor(cursor)?;
            self.kept_cursor = cursor;
        }
        Ok(())
    }

    /// The lanes' buffers and those of inputs cut but not yet saved, past the first in line while it is being saved.
    fn held(&self, saving: bool) -> impl Iterator<Item = &Buffer> {
        [&self.fresh, &self.rest].into_iter().chain(self.writing.iter().skip(usize::from(saving)).map(|writing| &writing.buffer))
    }

    /// Where a restart may start reading the log, given the pages buffered or in inputs not yet saved.
    fn cursor_after(&self, saving: bool) -> i64 {
        self.held(saving).filter_map(|buffer| buffer.log.keys().next().copied()).min().map_or(self.read_through, |first| first - 1)
    }

    /// Where a restart may start reading the bulk feed, given the bulk pages buffered or in inputs not yet saved.
    fn bulk_cursor_after(&self, saving: bool) -> i64 {
        self.held(saving).filter_map(|buffer| buffer.bulk.keys().next().copied()).min().map_or(self.bulk_read_through, |first| (first - 1).min(self.bulk_read_through))
    }

    /// Where a restart may start the passage lane, given the pages it took buffered or in inputs not yet saved.
    fn passage_cursor_after(&self, saving: bool) -> i64 {
        self.held(saving).filter_map(|buffer| buffer.passages.keys().next().copied()).min().map_or(self.passage_read_through, |first| (first - 1).min(self.passage_read_through))
    }

    /// The late files read whose pages are neither buffered nor in inputs not yet saved.
    fn late_settled(&self, saving: bool) -> Vec<i64> {
        let held: HashSet<i64> = self.held(saving).flat_map(|buffer| buffer.late.keys().copied()).collect();
        self.settled.iter().copied().filter(|seq| !held.contains(seq)).collect()
    }

    /// Takes the page into its lane's buffer if a planned recipe reads it, it is wanted, changed, and the budget and the API's room allow it; the lane it went in.
    pub fn consider(&mut self, page: PageRow, from: Source) -> Considered {
        self.counts.pages += 1;
        let record = &page.record;
        let excluded = self.excluded(&record.domain.to_lowercase());
        let admission = self.set.as_ref().map(|set| set.admit_from(&record.url, &record.published, record.page_type.as_deref(), from_bulk(record)));
        let (recipe, readable) = (recipe_of(record).filter(|recipe| PLANNED_RECIPES.contains(recipe)), !excluded && self.admitted(record));
        let listed = self.set.as_ref().is_some_and(|set| set.listed(&record.url));
        let junk = readable && clean::junk_for(&record.url, &record.title, &record.text, listed);
        let readable = readable && !junk;
        let Some(recipe) = recipe.filter(|_| readable && !matches!(admission, Some(Err(_)))) else {
            if self.withdrawn.contains_key(&record.task_id) {
                self.counts.withdrawn += 1;
                return Considered::Passed;
            }
            // A page waits again only after a row that clears its removal, so a refused row need not read that, and leaves the removal standing.
            self.still_waiting(&page);
            match admission {
                _ if excluded => self.counts.refused += 1,
                Some(Err(Refusal::Unlisted | Refusal::OffPaths | Refusal::Crawled)) => self.counts.outside_set += 1,
                _ if recipe.is_none() => self.counts.other_recipe += 1,
                _ if junk => {
                    self.counts.junk += 1;
                    if from == Source::Backfill {
                        self.settle(&page, RECIPE_V2, Some(0));
                    }
                }
                _ if !readable => self.counts.refused += 1,
                Some(Err(Refusal::Undated)) => self.counts.undated += 1,
                _ => self.counts.before_since += 1,
            }
            return Considered::Passed;
        };
        match self.state.removed(&page.key).ok().flatten() {
            Some(removed) if page.change_seq < removed => {
                self.counts.older += 1;
                return Considered::Passed;
            }
            Some(_) => {
                if let Err(error) = self.state.returned(&page.key) {
                    eprintln!("noting {} back: {error:#}", page.key);
                }
            }
            None => {}
        }
        if self.withdrawn.contains_key(&record.task_id) {
            self.counts.withdrawn += 1;
            return Considered::Passed;
        }
        let waiting = self.still_waiting(&page);
        match admission {
            Some(Ok(Admitted::UndatedArticle)) => self.counts.undated_article_in += 1,
            Some(Ok(Admitted::UndatedHub)) => self.counts.undated_hub_in += 1,
            _ => {}
        }
        let cap = match self.listed.as_ref().filter(|_| self.set.is_none()) {
            None => None,
            Some(listed) => match listed.cap(&record.domain) {
                Some(cap) => Some(cap),
                None => {
                    self.counts.unlisted += 1;
                    return Considered::Passed;
                }
            },
        };
        let buffered = Lane::ALL.into_iter().find_map(|lane| self.buffer(lane).at.get(&page.key).map(|&at| (lane, at)));
        let already = match buffered {
            Some((lane, at)) => Some(self.buffer(lane).pages[at].version()),
            // A version from a task taken back was taken down, so the same text crawled again is planned again.
            None => match self.unsaved(&page.key).filter(|held| held.recipe == recipe) {
                Some(held) => Some(held.version()),
                None => self.state.planned_version(recipe, &page.key).ok().flatten(),
            }
            .filter(|planned| !self.withdrawn.contains_key(&planned.task_id)),
        };
        if waiting.as_ref().is_some_and(|held| record.fetched_at < held.fetched_at) {
            self.counts.older += 1;
            return Considered::Passed;
        }
        // The passage lane takes only reference pages planned with their page text alone at this version, and held nowhere yet; so does the backfill, unless it plans the page again for its template lines.
        let passage = matches!(from, Source::Passages(_));
        // A noted bulk-feed version from a file the passage lane read past gets its passages here, as the lane never reads that file again.
        let passed_by_lane = from == Source::Replan && page.change_seq < 0 && page.change_seq - BULK_ORDER <= self.passage_read_through;
        let backfill_passage = (from == Source::Backfill || passed_by_lane)
            && buffered.is_none()
            && self.settings.passage_texts_per_hour > 0.0
            && self.set.as_ref().is_some_and(|set| set.reference(&record.domain))
            && already.as_ref().is_some_and(|planned| planned.page_only && planned.content_sha1 == record.content_sha1);
        if passage {
            let reference = self.set.as_ref().is_some_and(|set| set.reference(&record.domain));
            let page_only = already.as_ref().is_some_and(|planned| planned.page_only && planned.content_sha1 == record.content_sha1);
            if !reference || !page_only || buffered.is_some() {
                self.counts.passage_passed += 1;
                return Considered::Passed;
            }
        }
        let (mut parts_only, mut restripped, mut cleaned) = (false, false, None);
        if let Some(Version { content_sha1, fetched_at, page_only, stripped, .. }) = &already {
            if *content_sha1 == record.content_sha1 {
                // Only the backfill plans a version again for its template lines, so it never takes budget from the log's pages.
                if from == Source::Backfill && buffered.is_none() {
                    let page_cleaned = self.cleaned(&page);
                    restripped = page_cleaned.changed_since(*stripped);
                    if !restripped {
                        self.settle(&page, recipe, page_cleaned.kept());
                    }
                    cleaned = Some(page_cleaned);
                }
                if !restripped && !passage && !backfill_passage && (!page_only || self.settings.page_first || buffered.is_some()) {
                    self.counts.unchanged += 1;
                    return Considered::Passed;
                }
                parts_only = !restripped;
            }
            // Times are `iso` text of one width, so they order as text; a late file can hold an older version than the one planned.
            if record.fetched_at < *fetched_at {
                self.counts.older += 1;
                return Considered::Passed;
            }
        }
        let passage = passage || backfill_passage && !restripped;
        let cleaned = cleaned.unwrap_or_else(|| self.cleaned(&page));
        if clean::thin(&cleaned.body, record.page_type.as_deref()) {
            self.counts.thin += 1;
            if from == Source::Backfill {
                self.settle(&page, recipe, cleaned.kept());
            }
            return Considered::Passed;
        }
        let max_passages = self.max_passages(record);
        if let Some((lane, at)) = buffered {
            let planned = planned_of(&page, &cleaned, recipe, (self.page_first(lane, &page, from), false), max_passages, from);
            self.buffer_mut(lane).replace(at, planned);
            return Considered::Taken(lane);
        }
        let new_in = match cap {
            Some(cap) if self.unplanned(&page.key) => {
                let domain = domain_of_key(&page.key).to_string();
                let buffered: u64 = self.held(false).map(|buffer| buffer.new.get(&domain).copied().unwrap_or(0)).sum();
                let held = self.state.site_pages(&domain).unwrap_or(0) + buffered;
                if held >= cap {
                    self.counts.over_cap += 1;
                    return Considered::Passed;
                }
                Some(domain)
            }
            _ => None,
        };
        // The bulk lane gives the pages it reads, in order or for notes, room itself; while it is on, any bulk-feed version is paid from its budget once planned.
        let lane_read = passage || matches!(from, Source::Bulk(_)) || (from == Source::Replan && page.change_seq < 0);
        let bulk_paid = !passage && page.change_seq < 0 && self.settings.bulk_pages_per_hour > 0.0;
        // Only a page never planned before is fresh, within its lane's own budget, so pages re-dated by their site cannot flood it.
        let mut fresh =
            !bulk_paid && self.is_fresh(record) && waiting.is_none() && self.inputs_held(Lane::Fresh) < self.settings.max_pending && self.unplanned(&page.key);
        if fresh {
            let site = self.set.as_ref().and_then(|set| set.site(&record.domain).map(|(host, _)| host.to_string()));
            let site = site.unwrap_or_else(|| domain_of_key(&page.key).to_string());
            fresh = self.fresh_site_room(&site) && self.fresh_budget.take();
            if fresh {
                *self.fresh_sites.1.entry(site).or_default() += 1;
            }
        }
        let lane = if fresh { Lane::Fresh } else { Lane::Rest };
        let class = self.class_of(&page.key);
        let reserve = if lane == Lane::Rest { self.reserve(class, from) } else { 0 };
        if lane == Lane::Rest && matches!(from, Source::Log(_) | Source::Late(_)) {
            self.pass_asked[class as usize] += 1;
            self.counts.asked_by_class[class as usize] += 1;
        }
        if !lane_read && (self.inputs_held(lane) >= self.settings.max_pending || (lane == Lane::Rest && !self.room_after(reserve))) {
            self.counts.no_room += 1;
            self.keep_waiting(&page);
            return Considered::Waiting;
        }
        if lane == Lane::Rest
            && !lane_read
            && !(if bulk_paid { self.bulk_has() } else { self.crawl_holds(reserve, 1) && self.budget.take() })
        {
            self.counts.over_budget += 1;
            self.keep_waiting(&page);
            return Considered::Waiting;
        }
        // A page planned again for its template lines gets all its texts, as the vector it replaces may hold passages.
        let planned = planned_of(&page, &cleaned, recipe, (self.page_first(lane, &page, from) && !restripped, parts_only), max_passages, from);
        if planned.texts.is_empty() {
            self.counts.unchanged += 1;
            return Considered::Passed;
        }
        // The lane stops once its budget is spent, so a page's texts may take it below none, paid back as it refills.
        if passage {
            self.passage_budget.spend(planned.texts.len());
            self.counts.passages += 1;
            self.counts.passage_texts += planned.texts.len() as u64;
        }
        self.counts.page_only += u64::from(planned.page_only);
        self.counts.restripped += u64::from(restripped);
        self.counts.parts += u64::from(parts_only);
        if bulk_paid {
            self.bulk_budget.spend(1);
        }
        // A page is charged what it adds to its input, so an input costs a task whatever its pages are like.
        let (payer, caps) = (if bulk_paid || passage { Payer::Bulk } else { Payer::Crawl }, self.caps());
        let buffer = self.buffer_mut(lane);
        if let Some(domain) = new_in {
            *buffer.new.entry(domain).or_default() += 1;
        }
        let before = buffer.fill(caps);
        buffer.push(planned);
        let cost = buffer.fill(caps) - before;
        buffer.charged[payer as usize] += cost;
        if let Some(tasks) = self.tasks.as_mut() {
            tasks.spend(payer, cost);
        }
        self.counts.planned += 1;
        self.counts.fresh += u64::from(lane == Lane::Fresh);
        if lane == Lane::Rest && !bulk_paid && !passage {
            self.counts.planned_by_class[class as usize] += 1;
        }
        Considered::Taken(lane)
    }

    /// The version of the page still waiting: a newer row lets go of an older one, whatever becomes of the row.
    fn still_waiting(&self, page: &PageRow) -> Option<Version> {
        let held = self.state.waiting(&page.key).ok().flatten().filter(|held| !self.withdrawn.contains_key(&held.task_id))?;
        if held.fetched_at < page.record.fetched_at {
            if let Err(error) = self.state.unwait(&page.key) {
                eprintln!("letting {} stop waiting: {error:#}", page.key);
            }
            return None;
        }
        Some(held)
    }

    /// Notes on the planned version of the backfill's page, when it is the page's text, that its site's tables were read for it, so later sweeps do not read the page whole again.
    fn settle(&self, page: &PageRow, recipe: &str, stripped: Option<usize>) {
        if stripped.is_none() || self.unsaved_anywhere(&page.key) {
            return;
        }
        if let Ok(Some(planned)) = self.state.planned_version(recipe, &page.key) {
            if planned.stripped.is_none() && planned.content_sha1 == page.record.content_sha1 {
                if let Err(error) = self.state.db.put(planned_key(recipe, &page.key), Version { stripped, ..planned }.value()) {
                    eprintln!("noting {} as read for its template lines: {error:#}", page.key);
                }
            }
        }
    }

    fn keep_waiting(&mut self, page: &PageRow) {
        // A bulk page has no change file to wait on: the bulk lane plans it from its file, or the backfill takes it.
        if page.change_seq < 0 {
            return;
        }
        let record = &page.record;
        let version = Version {
            content_sha1: record.content_sha1.clone(),
            fetched_at: record.fetched_at.clone(),
            page_only: false,
            seq: Some(page.change_seq),
            task_id: record.task_id.clone(),
            stripped: None,
        };
        // A page buffered or in an input not yet saved stops waiting once saved, so it is never the one let go.
        let waited = self.state.clone().wait(&page.key, &version, self.settings.max_waiting, |key| self.unsaved_anywhere(key));
        match waited {
            Ok(Waited::Kept) => self.counts.waiting += 1,
            Ok(Waited::InPlaceOf(_)) => (self.counts.waiting, self.counts.evicted) = (self.counts.waiting + 1, self.counts.evicted + 1),
            Ok(Waited::Full) => self.counts.not_kept += 1,
            Err(error) => eprintln!("keeping {} waiting: {error:#}", page.key),
        }
    }

    /// Whether the page is dated within the fresh window and not past tomorrow, by the older of `published` and a date in its URL.
    fn is_fresh(&self, record: &Record) -> bool {
        let Some(window) = self.settings.fresh else { return false };
        let now = now_us() as f64 / 1e6;
        let date = match (iso_date(&record.published), url_date(&record.url)) {
            (Some(published), Some(path)) => Some(published.min(path)),
            (published, path) => published.or(path),
        };
        date.is_some_and(|date| date >= utc_day(now - window.as_secs_f64()) && date <= utc_day(now + 86_400.0))
    }

    /// Whether `site` has room in the fresh lane this hour.
    fn fresh_site_room(&mut self, site: &str) -> bool {
        let hour = now_us() / 3_600_000_000;
        if self.fresh_sites.0 != hour {
            self.fresh_sites = (hour, HashMap::new());
        }
        self.fresh_sites.1.get(site).copied().unwrap_or(0) < self.settings.fresh_per_site
    }

    fn buffer(&self, lane: Lane) -> &Buffer {
        match lane {
            Lane::Fresh => &self.fresh,
            Lane::Rest => &self.rest,
        }
    }

    fn buffer_mut(&mut self, lane: Lane) -> &mut Buffer {
        match lane {
            Lane::Fresh => &mut self.fresh,
            Lane::Rest => &mut self.rest,
        }
    }

    fn admitted(&self, record: &Record) -> bool {
        let listed = self.set.as_ref().is_some_and(|set| set.listed(&record.url));
        let chars = record.text.chars().count();
        let long_enough = chars >= self.settings.min_chars || (listed && chars >= clean::LISTED_MIN_CHARS && clean::short_page_reads(&record.title, &record.text));
        (listed || lang_wanted(&self.settings.langs, lang::page_lang(&record.lang, &record.text))) && long_enough
    }

    /// Whether the host or a domain it is under is on the exclusion list.
    fn excluded(&self, host: &str) -> bool {
        let mut rest = host;
        loop {
            if self.settings.excluded.contains(rest) {
                return true;
            }
            match rest.split_once('.') {
                Some((_, parent)) => rest = parent,
                None => return false,
            }
        }
    }

    /// Writes every lane's buffer and saves every input cut.
    pub async fn flush(&mut self) -> Result<()> {
        for lane in Lane::ALL {
            self.flush_lane(lane).await?;
        }
        self.save_written(0).await
    }

    /// Cuts a lane's full buffer into an input and hands over the inputs saved, so the API's queue is fed while a pass goes on.
    async fn write_when_full(&mut self, lane: Lane) -> Result<()> {
        let buffer = self.buffer(lane);
        let texts_full = self.settings.texts_per_input > 0 && buffer.texts >= self.settings.texts_per_input;
        if buffer.pages.len() >= self.settings.pages_per_input || buffer.chars >= self.settings.chars_per_input || texts_full {
            self.flush_lane(lane).await?;
            // A lane at its cap saves its inputs, so those the API takes make room.
            if self.inputs_held(lane) >= self.settings.max_pending {
                self.save_written(0).await?;
            }
            self.hand_over_unless_held().await?;
        }
        Ok(())
    }

    /// Hands over unless the API's last answer, under `ROOM_RETRY` ago, left inputs waiting, was slow or never came.
    async fn hand_over_unless_held(&mut self) -> Result<()> {
        if self.ask_room_at.is_none_or(|at| Instant::now() >= at) {
            self.hand_over().await?;
        }
        Ok(())
    }

    /// Cuts a lane's buffer into one input and starts writing it to the temp bucket; it is saved, and pending until the API has room, once it and every input cut before it are written.
    async fn flush_lane(&mut self, lane: Lane) -> Result<()> {
        if self.buffer(lane).pages.is_empty() {
            return Ok(());
        }
        self.save_written(self.settings.writes.max(1) - 1).await?;
        let buffer = self.buffer(lane);
        let rows: Vec<(&Planned, &Text)> = buffer.pages.iter().flat_map(|page| page.texts.iter().map(move |text| (page, text))).collect();
        let file = Bytes::from(encode_input(&rows)?);
        let input_key = format!("embed/inputs/{}.parquet", uuid::Uuid::new_v4().simple());
        let mut entry = json!({
            "input_key": input_key,
            "input_sha256": hex(&Sha256::digest(&file)),
            "written_at": now_us() as f64 / 1e6,
            "texts": rows.len(),
            "chars": rows.iter().map(|(_, text)| text.text.chars().count()).sum::<usize>(),
            "pages": buffer.pages.iter().map(|p| json!({"page_key": p.key, "content_sha1": p.content_sha1, "url": p.url, "host": p.host})).collect::<Vec<_>>(),
        });
        if lane == Lane::Fresh {
            entry["lane"] = "fresh".into();
        }
        // The backfill's place moves only past what the other lane still holds.
        let other = if lane == Lane::Fresh { Lane::Rest } else { Lane::Fresh };
        let backfill = self.reading.as_ref().filter(|_| self.buffer(other).backfill == 0).map(|reading| (reading.shard, reading.last.clone()));
        let charged = self.buffer(lane).charged;
        if let Some(tasks) = self.tasks.as_mut() {
            tasks.settle(charged);
        }
        let mut buffer = std::mem::take(self.buffer_mut(lane));
        if lane == Lane::Rest {
            self.rest_cut = (self.rest_cut.0 + buffer.pages.len(), self.rest_cut.1 + 1);
        }
        buffer.pages.iter_mut().for_each(|page| page.texts = Vec::new());
        let write = Some(write_input(self.temp.clone(), input_key.clone(), file.clone()));
        self.writing.push_back(Writing { lane, buffer, input_key, entry: entry.to_string(), file, backfill, write });
        Ok(())
    }

    /// Saves inputs in the order cut, each once written, until at most `left` are unsaved; a failed write or save fails the pass, the input staying first in line.
    async fn save_written(&mut self, left: usize) -> Result<()> {
        let temp = self.temp.clone();
        while self.writing.len() > left {
            let waited = Instant::now();
            let written = self.writing.front_mut().expect("an input cut").written(&temp).await;
            self.spent.input_writes += waited.elapsed();
            if let Err(error) = written {
                // Writes that failed together are tried again together.
                for writing in self.writing.iter_mut().filter(|writing| writing.write.as_ref().is_some_and(JoinHandle::is_finished)) {
                    let _ = writing.written(&temp).await;
                }
                return Err(error);
            }
            self.save_first()?;
        }
        Ok(())
    }

    /// Saves the written input first in line, with the cursor, late files and the backfill's place moved only past what is still buffered or unsaved, and only then takes it out of the line.
    fn save_first(&mut self) -> Result<()> {
        let cursor = Some(self.cursor_after(true)).filter(|&cursor| cursor > self.kept_cursor);
        let bulk_cursor = Some(self.bulk_cursor_after(true)).filter(|&cursor| cursor > self.kept_bulk_cursor);
        let passage_cursor = Some(self.passage_cursor_after(true)).filter(|&cursor| cursor > self.kept_passage_cursor);
        let settled = self.late_settled(true);
        let writing = self.writing.front().expect("an input cut");
        let backfill = writing.backfill.as_ref().map(|(shard, last)| (*shard, last.as_deref()));
        self.state
            .commit(&writing.buffer.pages, &writing.input_key, &writing.entry, (cursor, bulk_cursor, passage_cursor), &settled, backfill)
            .with_context(|| format!("saving {}", writing.input_key))?;
        self.kept_cursor = cursor.unwrap_or(self.kept_cursor);
        self.kept_bulk_cursor = bulk_cursor.unwrap_or(self.kept_bulk_cursor);
        self.kept_passage_cursor = passage_cursor.unwrap_or(self.kept_passage_cursor);
        self.settled.retain(|seq| !settled.contains(seq));
        let lane = self.writing.pop_front().expect("an input cut").lane;
        self.pending[lane as usize] += 1;
        self.counts.inputs += 1;
        Ok(())
    }

    /// The newest version of `key` in an input cut but not yet saved.
    fn unsaved(&self, key: &str) -> Option<&Planned> {
        self.writing.iter().rev().find_map(|writing| writing.buffer.at.get(key).map(|&at| &writing.buffer.pages[at]))
    }

    /// Whether no recipe has planned any version of `key`, saved or not.
    fn unplanned(&self, key: &str) -> bool {
        self.unsaved(key).is_none() && self.state.unplanned(key).unwrap_or(false)
    }

    /// Inputs of `lane` cut and not yet handed over.
    fn inputs_held(&self, lane: Lane) -> usize {
        self.pending[lane as usize] + self.writing.iter().filter(|writing| writing.lane == lane).count()
    }

    /// Hands pending inputs to the task API, the fresh lane's first, then oldest first, as many as it has room for and the budgets' pace allows.
    pub async fn hand_over(&mut self) -> Result<usize> {
        let pending = self.state.pending()?;
        self.pending = pending_by_lane(&pending);
        if pending.is_empty() {
            return Ok(0);
        }
        let (mut asked, mut tries) = (Instant::now(), ROOM_TRIES.iter());
        let room = loop {
            match self.room.tasks().await {
                Ok(room) => break room.max(0) as usize,
                // A question that timed out or answered slowly is not asked again at once.
                Err(error) => match tries.next().filter(|_| asked.elapsed() < ROOM_SLOW && !timed_out(&error)) {
                    Some(wait) => {
                        tokio::time::sleep(*wait).await;
                        asked = Instant::now();
                    }
                    None => {
                        eprintln!("the task API's embed room is unavailable: {error:#}");
                        self.ask_room_at = Some(Instant::now() + ROOM_RETRY);
                        return Ok(0);
                    }
                },
            }
        };
        let slow = asked.elapsed() >= ROOM_SLOW;
        let now = now_us() as f64 / 1e6;
        let mut pending: Vec<(String, String, Value)> = pending
            .into_iter()
            .map(|(input_key, entry)| {
                let parsed = serde_json::from_str::<Value>(&entry).unwrap_or(Value::Null);
                (input_key, entry, parsed)
            })
            .collect();
        let written = |entry: &Value| entry["written_at"].as_f64().unwrap_or(now);
        pending.sort_by(|a, b| (Lane::of(&a.2) as usize).cmp(&(Lane::of(&b.2) as usize)).then(written(&a.2).total_cmp(&written(&b.2))));
        let (mut handed, mut expired, mut paced) = (0, 0, false);
        for (input_key, entry, parsed) in pending {
            let lane = Lane::of(&parsed) as usize;
            if now - parsed["written_at"].as_f64().unwrap_or(now) > self.settings.pending_max_age.as_secs_f64() {
                eprintln!("{input_key} waited longer than {:?} for room; dropped", self.settings.pending_max_age);
                self.state.expire(&input_key, &parsed, self.settings.bulk_pages_per_hour > 0.0)?;
                self.pending[lane] -= 1;
                expired += 1;
                continue;
            }
            if handed == room {
                break;
            }
            let pages = if self.tasks.is_some() { 1 } else { parsed["pages"].as_array().map_or(0, Vec::len) };
            if self.handing.as_mut().is_some_and(|handing| !handing.holds(pages)) {
                paced = true;
                break;
            }
            push_input(&mut self.redis, &input_key, &entry).await?;
            self.state.handed_over(&input_key)?;
            if let Some(handing) = self.handing.as_mut() {
                handing.spend(pages);
            }
            self.pending[lane] -= 1;
            handed += 1;
        }
        self.counts.handed_over += handed as u64;
        self.counts.expired += expired as u64;
        // Inputs held back only by the pace go at the next input cut, not after `ROOM_RETRY`.
        let held = slow || (!paced && self.pending.iter().sum::<usize>() > 0);
        self.ask_room_at = held.then(|| Instant::now() + ROOM_RETRY);
        Ok(handed)
    }

    pub fn read_through(&self) -> i64 {
        self.read_through
    }
}

/// The page as the buffer holds it, its texts made only once it is taken: all of them, its page text alone, or its passages alone.
fn planned_of(page: &PageRow, cleaned: &Cleaned, recipe: &'static str, (page_first, parts_only): (bool, bool), max_passages: usize, source: Source) -> Planned {
    let record = &page.record;
    let mut texts = texts_of(&page.key, record, cleaned, max_passages);
    let page_only = page_first && !parts_only && texts.len() > 1;
    if page_only {
        texts.truncate(1);
    } else if parts_only {
        texts.remove(0);
    }
    Planned {
        key: page.key.clone(),
        url: record.url.clone(),
        host: record.domain.clone(),
        content_sha1: record.content_sha1.clone(),
        recipe,
        fetched_at: record.fetched_at.clone(),
        texts,
        page_only,
        seq: page.change_seq,
        task_id: record.task_id.clone(),
        source,
        stripped: cleaned.kept(),
    }
}

/// The shards of a sweep in the order read: one of each index shard's run in turn, so the pages planned spread over every index shard.
fn sweep_order(shards: &Range<usize>) -> impl Iterator<Item = usize> {
    let (span, shards) = (CURRENT_SHARDS_PER_INDEX_SHARD, shards.clone());
    (0..span).flat_map(move |offset| shards.clone().filter(move |shard| shard % span == offset))
}

/// Whether a request failed for want of an answer in time.
fn timed_out(error: &anyhow::Error) -> bool {
    error.chain().any(|cause| cause.downcast_ref::<reqwest::Error>().is_some_and(reqwest::Error::is_timeout))
}

/// Whether opening the state failed because another process holds its lock.
fn locked(error: &rocksdb::Error) -> bool {
    error.kind() == rocksdb::ErrorKind::IOError && error.as_ref().contains("While lock file")
}

/// A task reading ahead, stopped once its result is no longer wanted.
struct Ahead<T>(JoinHandle<T>);

impl<T> Drop for Ahead<T> {
    fn drop(&mut self) {
        self.0.abort();
    }
}

impl<T> std::future::Future for Ahead<T> {
    type Output = std::result::Result<T, tokio::task::JoinError>;

    fn poll(mut self: std::pin::Pin<&mut Self>, cx: &mut std::task::Context<'_>) -> std::task::Poll<Self::Output> {
        std::pin::Pin::new(&mut self.0).poll(cx)
    }
}

/// A change file's rows; the inner error says why the file cannot be read yet.
type Fetched = Result<std::result::Result<Vec<ChangeRow>, Unread>>;

/// A change file, a large one as ranges of the version its HEAD names, at most `RANGES_IN_FLIGHT` of them across every file at once.
async fn get_whole(pages: &Bucket, key: &str) -> Result<Bytes, r2::Error> {
    let Some(head) = pages.head(key).await? else { return Err(r2::Error::Missing) };
    if head.size < RANGED_FROM_BYTES {
        return pages.get(key).await;
    }
    let etag = Some(head.etag.as_str()).filter(|etag| !etag.is_empty());
    let ranges = (0..head.size).step_by(RANGE_BYTES as usize).map(|start| start..(start + RANGE_BYTES).min(head.size));
    let parts = stream::iter(ranges)
        .map(|range| async move {
            let _range = RANGES.acquire().await.map_err(|error| r2::Error::Transport(format!("{error}")))?;
            pages.get_range(key, range, etag).await
        })
        .buffered(RANGES_PER_FILE);
    let whole = parts
        .try_fold(bytes::BytesMut::with_capacity(head.size as usize), |mut whole, part| async move {
            whole.extend_from_slice(&part);
            Ok(whole)
        })
        .await?;
    Ok(whole.freeze())
}

/// Change file `seq`'s rows, fetched and decoded.
async fn fetch(pages: Bucket, seq: i64) -> Fetched {
    let key = match change_key(&pages, seq).await {
        Ok(Some(key)) => key,
        Ok(None) => return Ok(Err(Unread::NotNumbered)),
        Err(error) => return Ok(Err(Unread::Failed(format!("{error:#}")))),
    };
    match get_whole(&pages, &key).await {
        Ok(file) => match tokio::task::spawn_blocking(move || decode_changes(file, seq)).await? {
            Ok(rows) => Ok(Ok(rows)),
            Err(error) => Ok(Err(Unread::Failed(format!("decoding {key}: {error:#}")))),
        },
        Err(r2::Error::Missing) => {
            eprintln!("change file {seq} ({key}) is gone; going on without it");
            Ok(Ok(Vec::new()))
        }
        Err(error) => Ok(Err(Unread::Failed(format!("reading {key}: {error}")))),
    }
}

fn write_input(temp: Bucket, input_key: String, file: Bytes) -> JoinHandle<Result<()>> {
    tokio::spawn(async move { temp.put(&input_key, file, PARQUET, None).await.map_err(|error| anyhow!("writing {input_key}: {error}")) })
}

/// Pushes an input for the task API once: a push tried again after a crash, before its pending entry was cleared, does nothing; whether it pushed.
pub async fn push_input(redis: &mut ConnectionManager, input_key: &str, entry: &str) -> Result<bool> {
    let pushed: i64 = PUSH.key(EMBED_INPUTS).key(format!("embed:pushed:{input_key}")).arg(entry).arg(PUSHED_TTL_S).invoke_async(redis).await?;
    Ok(pushed == 1)
}

fn lang_wanted(langs: &[String], lang: &str) -> bool {
    let lang = lang.to_lowercase();
    langs.iter().any(|want| lang == *want || lang.starts_with(&format!("{want}-")) || lang.starts_with(&format!("{want}_")))
}

fn pending_by_lane(pending: &[(String, String)]) -> [usize; 2] {
    let mut counts = [0; 2];
    for (_, entry) in pending {
        counts[Lane::of(&serde_json::from_str(entry).unwrap_or(Value::Null)) as usize] += 1;
    }
    counts
}

fn chars_of(page: &Planned) -> usize {
    page.texts.iter().map(|text| text.text.chars().count()).sum()
}

/// Pages an hour, of which `BUDGET_BANKED`'s worth can be spent at once.
struct Budget {
    per_hour: f64,
    tokens: f64,
    refilled: Instant,
}

impl Budget {
    /// A budget going on from `tokens` banked at Unix time `at`, refilled for the time since, or holding `held` of it when that is more.
    fn resumed(per_hour: f64, held: Duration, kept: Option<(f64, f64)>) -> Budget {
        let mut budget = Budget::new(per_hour, held);
        if let Some((at, tokens)) = kept.filter(|(at, tokens)| at.is_finite() && tokens.is_finite()) {
            let since = (now_us() as f64 / 1e6 - at).max(0.0);
            let resumed = (tokens + since * per_hour / 3600.0).min(Budget::cap(per_hour));
            budget.tokens = if held.is_zero() { resumed } else { budget.tokens.max(resumed) };
        }
        budget
    }

    /// The pages banked now.
    fn banked(&mut self) -> f64 {
        self.holds(0);
        self.tokens
    }

    /// A budget holding `held` of it to start with, all it banks for `BUDGET_BANKED` or more.
    fn new(per_hour: f64, held: Duration) -> Budget {
        let share = (held.as_secs_f64() / BUDGET_BANKED.as_secs_f64()).min(1.0);
        Budget { per_hour, tokens: Budget::cap(per_hour) * share, refilled: Instant::now() }
    }

    fn cap(per_hour: f64) -> f64 {
        (per_hour * BUDGET_BANKED.as_secs_f64() / 3600.0).max(1.0)
    }

    fn has(&mut self) -> bool {
        self.holds(1)
    }

    /// Whether `pages` can be spent now, or the most the budget ever holds when that is fewer.
    fn holds(&mut self, pages: usize) -> bool {
        self.holds_after(0, pages)
    }

    /// Whether `pages` could still be spent once `spent` more are.
    fn holds_after(&mut self, spent: usize, pages: usize) -> bool {
        self.tokens = (self.tokens + self.refilled.elapsed().as_secs_f64() * self.per_hour / 3600.0).min(Budget::cap(self.per_hour));
        self.refilled = Instant::now();
        self.tokens - spent as f64 >= (pages as f64).min(Budget::cap(self.per_hour))
    }

    fn take(&mut self) -> bool {
        if !self.has() {
            return false;
        }
        self.tokens -= 1.0;
        true
    }

    fn spend(&mut self, pages: usize) {
        self.tokens -= pages as f64;
    }
}

/// The share of the task budget a page is paid from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Payer {
    Crawl,
    Bulk,
}

/// Embed tasks an hour, split between the crawl and the bulk feed; each banks up to `BUDGET_BANKED` of the whole, and what one cannot bank goes to the other.
struct Tasks {
    per_hour: [f64; 2],
    tokens: [f64; 2],
    refilled: Instant,
}

impl Tasks {
    /// Holding `held` of the budget to start with, or going on from tokens banked at Unix time `at`, refilled for the time since, when that is more.
    fn new(per_hour: f64, bulk_share: f64, held: Duration, kept: Option<(f64, [f64; 2])>) -> Tasks {
        let per_hour = [per_hour * (1.0 - bulk_share), per_hour * bulk_share];
        let share = (held.as_secs_f64() / BUDGET_BANKED.as_secs_f64()).min(1.0);
        let cap = Budget::cap(per_hour[0] + per_hour[1]);
        let mut tasks = Tasks { per_hour, tokens: [cap * share * (1.0 - bulk_share), cap * share * bulk_share], refilled: Instant::now() };
        if let Some((at, kept)) = kept.filter(|(at, kept)| at.is_finite() && kept.iter().all(|tokens| tokens.is_finite())) {
            let mut resumed = Tasks { per_hour, tokens: kept, refilled: Instant::now() };
            resumed.add((now_us() as f64 / 1e6 - at).max(0.0) / 3600.0);
            tasks.tokens = if held.is_zero() { resumed.tokens } else { [0, 1].map(|at| tasks.tokens[at].max(resumed.tokens[at])) };
        }
        tasks
    }

    fn cap(&self) -> f64 {
        Budget::cap(self.per_hour[0] + self.per_hour[1])
    }

    fn add(&mut self, hours: f64) {
        let cap = self.cap();
        let raw = [0, 1].map(|at| self.tokens[at] + self.per_hour[at] * hours);
        let over = raw.map(|tokens| (tokens - cap).max(0.0));
        self.tokens = [0, 1].map(|at| (raw[at].min(cap) + over[1 - at]).min(cap));
    }

    fn refill(&mut self) {
        self.add(self.refilled.elapsed().as_secs_f64() / 3600.0);
        self.refilled = Instant::now();
    }

    fn banked(&mut self) -> [f64; 2] {
        self.refill();
        self.tokens
    }

    /// Whether the payer has tasks left, and `tasks` of them, or the most it ever holds when that is fewer.
    fn holds(&mut self, payer: Payer, tasks: f64) -> bool {
        self.refill();
        let tokens = self.tokens[payer as usize];
        tokens > 0.0 && tokens >= tasks.min(self.cap())
    }

    fn spend(&mut self, payer: Payer, tasks: f64) {
        self.tokens[payer as usize] -= tasks;
    }

    /// Makes an input cost one task in all, paid back or charged by the share each payer was charged for its pages.
    fn settle(&mut self, charged: [f64; 2]) {
        let (total, owed) = (charged[0] + charged[1], 1.0 - charged[0] - charged[1]);
        if total > 0.0 {
            (0..2).for_each(|at| self.tokens[at] -= owed * charged[at] / total);
        } else {
            self.tokens[Payer::Crawl as usize] -= owed;
        }
    }
}

/// The caps that cut an input.
#[derive(Clone, Copy)]
struct Caps {
    pages: usize,
    chars: usize,
    texts: usize,
}

impl Caps {
    /// How much of an input these make, 1 or more once it is cut by the first cap they reach.
    fn fill(&self, pages: usize, chars: usize, texts: usize) -> f64 {
        let texts = if self.texts > 0 { texts as f64 / self.texts as f64 } else { 0.0 };
        (pages as f64 / self.pages.max(1) as f64).max(chars as f64 / self.chars.max(1) as f64).max(texts)
    }
}

async fn latest(pages: &Bucket) -> Result<i64> {
    let raw = pages.get(&CHANGES.latest_key()).await.map_err(|error| anyhow!("reading {}: {error}", CHANGES.latest_key()))?;
    let latest: Value = serde_json::from_slice(&raw)?;
    latest["seq"].as_i64().ok_or_else(|| anyhow!("{} has no seq", CHANGES.latest_key()))
}

/// The newest file number of `feed`; 0 while it has none.
async fn feed_latest(pages: &Bucket, feed: &Feed) -> Result<i64> {
    match pages.get(&feed.latest_key()).await {
        Ok(raw) => serde_json::from_slice::<Value>(&raw)?["seq"].as_i64().ok_or_else(|| anyhow!("{} has no seq", feed.latest_key())),
        Err(r2::Error::Missing) => Ok(0),
        Err(error) => Err(anyhow!("reading {}: {error}", feed.latest_key())),
    }
}

/// File `seq` of `feed`, from its index; None until it is numbered.
async fn feed_index(pages: &Bucket, feed: &Feed, seq: i64) -> Result<Option<String>> {
    match pages.get(&feed.seq_key(seq as u64)).await {
        Ok(raw) => {
            let index: Value = serde_json::from_slice(&raw)?;
            let key = index["key"].as_str().ok_or_else(|| anyhow!("{} has no key", feed.seq_key(seq as u64)))?;
            Ok(Some(key.to_string()))
        }
        Err(r2::Error::Missing) => Ok(None),
        Err(error) => Err(anyhow!("reading the index of {} file {seq}: {error}", feed.name)),
    }
}

async fn change_key(pages: &Bucket, seq: i64) -> Result<Option<String>> {
    match pages.get(&CHANGES.seq_key(seq as u64)).await {
        Ok(raw) => Ok(serde_json::from_slice::<Value>(&raw)?["key"].as_str().map(String::from)),
        Err(r2::Error::Missing) => Ok(None),
        Err(error) => Err(anyhow!("reading the index of change file {seq}: {error}")),
    }
}

pub fn encode_input(rows: &[(&Planned, &Text)]) -> Result<Vec<u8>> {
    let strings = |pick: &dyn Fn(&(&Planned, &Text)) -> String| -> ArrayRef { Arc::new(StringArray::from(rows.iter().map(pick).collect::<Vec<_>>())) };
    let columns = vec![
        strings(&|(_, text)| text.text_id.clone()),
        strings(&|(page, _)| page.key.clone()),
        strings(&|(page, _)| page.url.clone()),
        strings(&|(page, _)| page.content_sha1.clone()),
        strings(&|(_, text)| text.kind.to_string()),
        Arc::new(Int32Array::from(rows.iter().map(|(_, text)| text.index).collect::<Vec<_>>())) as ArrayRef,
        Arc::new(LargeStringArray::from(rows.iter().map(|(_, text)| text.text.as_str()).collect::<Vec<_>>())) as ArrayRef,
        strings(&|(page, _)| page.recipe.to_string()),
    ];
    let batch = RecordBatch::try_new(INPUT_SCHEMA.clone(), columns)?;
    let properties = WriterProperties::builder().set_compression(Compression::ZSTD(ZstdLevel::try_new(3)?)).build();
    let mut out = Vec::new();
    let mut writer = ArrowWriter::try_new(&mut out, INPUT_SCHEMA.clone(), Some(properties))?;
    writer.write(&batch)?;
    writer.close()?;
    Ok(out)
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_bulk_version_reads_as_one_without_a_change_file_to_a_planner_without_the_bulk_lane() {
        let bulk = Version {
            content_sha1: "a1".into(),
            fetched_at: "2026-10-30T00:00:00+00:00".into(),
            page_only: true,
            seq: Some(BULK_ORDER + 7),
            task_id: "bulk-wikipedia-20261030-000001-000004".into(),
            stripped: None,
        };
        let value = bulk.value();
        // b17f0e32 reads the field as a number, and leaves a version without one to the backfill when its input is dropped.
        assert!(value.split('\t').nth(3).unwrap().parse::<i64>().is_err(), "{value}");
        assert_eq!(Version::parse(value.as_bytes()), bulk);
        let crawled = Version { seq: Some(12), task_id: "t1".into(), ..bulk };
        assert_eq!(crawled.value().split('\t').nth(3), Some("12"));
        assert_eq!(Version::parse(crawled.value().as_bytes()), crawled);
    }

    #[test]
    fn a_sweep_takes_one_shard_of_each_index_shard_in_turn_and_every_shard_once() {
        let order: Vec<usize> = sweep_order(&(0..1024)).collect();
        assert_eq!(order[..17], [0, 64, 128, 192, 256, 320, 384, 448, 512, 576, 640, 704, 768, 832, 896, 960, 1]);
        assert!(order.windows(2).all(|pair| pair[0] / CURRENT_SHARDS_PER_INDEX_SHARD != pair[1] / CURRENT_SHARDS_PER_INDEX_SHARD));
        let mut sorted = order.clone();
        sorted.sort();
        assert_eq!(sorted, (0..1024).collect::<Vec<_>>());
        assert_eq!(sweep_order(&(7..9)).collect::<Vec<_>>(), [7, 8]);
        assert_eq!(sweep_order(&(63..66)).collect::<Vec<_>>(), [64, 65, 63]);
    }

    #[test]
    fn budgets_kept_before_the_passage_budget_resume_it_from_nothing_kept() {
        let dir = std::env::temp_dir().join(format!("planner-state-{}", uuid::Uuid::new_v4().simple()));
        let state = State::open(&dir).unwrap();
        state.db.put(BUDGETS, "100\t1\t2\t3").unwrap();
        let (at, tokens) = state.budgets().unwrap().unwrap();
        assert_eq!((at, &tokens[..3]), (100.0, &[1.0, 2.0, 3.0][..]));
        assert!(tokens[3].is_nan());
        assert_eq!(Budget::resumed(3600.0, Duration::ZERO, Some((at, tokens[3]))).tokens, 0.0, "a budget not kept starts with none banked");
        state.keep_budgets(200.0, [1.0, 2.0, 3.0, 4.0]).unwrap();
        assert_eq!(state.budgets().unwrap(), Some((200.0, [1.0, 2.0, 3.0, 4.0])));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_failed_save_changes_nothing_and_its_retry_moves_the_waiting_count_and_the_cursor_once() {
        let dir = std::env::temp_dir().join(format!("planner-state-{}", uuid::Uuid::new_v4().simple()));
        let state = State::open(&dir).unwrap();
        let key = "pages/a.example/1";
        let version =
            Version { content_sha1: "a1".into(), fetched_at: "2026-10-28T10:00:00+00:00".into(), page_only: false, seq: Some(3), task_id: "t1".into(), stripped: None };
        assert_eq!(state.wait(key, &version, 10, |_| false).unwrap(), Waited::Kept);
        let page = Planned {
            key: key.into(),
            url: "https://a.example/1".into(),
            host: "a.example".into(),
            content_sha1: "a1".into(),
            recipe: RECIPE_V2,
            fetched_at: version.fetched_at.clone(),
            texts: Vec::new(),
            page_only: false,
            seq: 3,
            task_id: "t1".into(),
            source: Source::Replan,
            stripped: None,
        };
        let save = || state.commit(std::slice::from_ref(&page), "embed/inputs/a.parquet", "{}", (Some(3), None, None), &[], None);
        // A page count that cannot be read fails the save.
        state.db.put(site_key("a.example"), "x").unwrap();
        for _ in 0..3 {
            assert!(save().is_err());
        }
        assert_eq!((state.waiting_count(), state.cursor().unwrap(), state.pending().unwrap().len()), (1, None, 0));
        state.db.put(site_key("a.example"), "0").unwrap();
        save().unwrap();
        let moved = (state.waiting_count(), state.cursor().unwrap(), state.pending().unwrap().len(), state.site_pages("a.example").unwrap());
        assert_eq!(moved, (0, Some(3), 1, 1));
        assert!(state.waiting(key).unwrap().is_none());
        drop(state);
        assert_eq!(State::open(&dir).unwrap().waiting_count(), 0, "the count kept on disk agrees");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_state_s_tables_carry_a_filter_for_keys_that_are_not_there() {
        let dir = std::env::temp_dir().join(format!("planner-filter-{}", uuid::Uuid::new_v4().simple()));
        let state = State::open(&dir).unwrap();
        for n in 0..1_000 {
            state.db.put(format!("planned/page-v2/pages/a.example/{n:040}"), "x").unwrap();
        }
        state.db.flush().unwrap();
        let tables = state.db.property_value("rocksdb.aggregated-table-properties").unwrap().unwrap_or_default();
        assert!(tables.contains("# entries for filter=1000;"), "{tables}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pages_that_began_waiting_without_a_class_get_their_site_s_and_a_class_key_left_by_a_planner_without_classes_is_dropped() {
        let dir = std::env::temp_dir().join(format!("planner-classes-{}", uuid::Uuid::new_v4().simple()));
        let state = State::open(&dir).unwrap();
        let version = |seq: i64| Version {
            content_sha1: "a1".into(),
            fetched_at: "2026-10-28T10:00:00+00:00".into(),
            page_only: false,
            seq: Some(seq),
            task_id: "t1".into(),
            stripped: None,
        };
        let (bench, other) = ("pages/bench.example/1", "pages/academic.example/1");
        for key in [bench, other] {
            state.db.put(waiting_key(key), version(3).value()).unwrap();
            state.db.put(replan_key(3, key), "").unwrap();
        }
        let set = br#"{"sites": [{"host": "bench.example", "rule": "whole", "why": ["simpleqa"]}, {"host": "academic.example", "rule": "whole", "type": "academic"}]}"#;
        state.use_set(Arc::new(Set::parse(set).unwrap()));
        assert_eq!(state.class_waiting().unwrap(), 2);
        assert_eq!(state.class_waiting().unwrap(), 0, "once");
        assert_eq!(state.replan_group(Class::Benchmark, 0).unwrap(), Some((3, HashSet::from([bench.to_string()]))));
        assert_eq!(state.replan_group(Class::Other, 0).unwrap(), Some((3, HashSet::from([other.to_string()]))));
        assert_eq!(state.waiting_held(bench).unwrap().map(|(_, class)| class), Some(Class::Benchmark));

        // A planner without classes lets the academic page go but leaves its class key; a page looking for room passes over it.
        state.db.delete(waiting_key(other)).unwrap();
        state.db.delete(replan_key(3, other)).unwrap();
        assert_eq!(state.worse_waiting(Class::Benchmark, |_| false).unwrap(), None);
        assert_eq!(state.replan_group(Class::Other, 0).unwrap(), None, "the left class key is dropped");

        state.keep_backfill(9, Some("pages/a.example/1")).unwrap();
        assert_eq!(
            (state.backfill_class_or_restart(2).unwrap(), state.backfill().unwrap()),
            (None, Some((2, None))),
            "a sweep begun before classes starts over"
        );
        state.keep_backfill(9, Some("pages/a.example/1")).unwrap();
        state.keep_backfill_class(Class::Docs).unwrap();
        assert_eq!((state.backfill_class_or_restart(2).unwrap(), state.backfill().unwrap()), (Some(Class::Docs), Some((9, Some("pages/a.example/1".into())))));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_large_change_file_is_read_in_ranges_and_a_small_one_whole() {
        let dir = std::env::temp_dir().join(format!("planner-ranges-{}", uuid::Uuid::new_v4().simple()));
        let stub = desearch::stub::start(dir.join("r2"), "127.0.0.1:0").await.unwrap();
        let credentials = r2::Credentials { access_key: "test".into(), secret_key: "test".into(), region: "auto".into() };
        let pages = Bucket::new(r2::client().unwrap(), &format!("http://{}", stub.addr), "desearch-pages", "", credentials, Default::default()).unwrap();
        let large: Vec<u8> = (0..20u64 << 20).map(|n| (n.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 56) as u8).collect();
        pages.put("changes/large.parquet", Bytes::from(large.clone()), PARQUET, None).await.unwrap();
        pages.put("changes/small.parquet", Bytes::from_static(b"small"), PARQUET, None).await.unwrap();
        let before = stub.state.count("GET");
        assert_eq!(get_whole(&pages, "changes/large.parquet").await.unwrap(), large);
        assert_eq!(stub.state.count("GET") - before, 3, "three ranges of 8 MB");
        assert_eq!(&get_whole(&pages, "changes/small.parquet").await.unwrap()[..], b"small");
        assert_eq!(stub.state.count("GET") - before, 4, "a small file in one GET");
        assert!(matches!(get_whole(&pages, "changes/gone.parquet").await, Err(r2::Error::Missing)));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_restarted_budget_goes_on_from_what_it_banked_and_refills_for_its_downtime_up_to_its_cap() {
        let now = now_us() as f64 / 1e6;
        let per_hour = 3600.0;
        assert_eq!(Budget::resumed(per_hour, Duration::ZERO, None).tokens, 0.0, "nothing kept, nothing banked");
        let resumed = Budget::resumed(per_hour, Duration::ZERO, Some((now - 10.0, 5.0))).tokens;
        assert!((14.9..15.1).contains(&resumed), "{resumed}");
        assert_eq!(Budget::resumed(per_hour, Duration::ZERO, Some((now - 3600.0, 5.0))).tokens, Budget::cap(per_hour), "never more than it banks");
        assert_eq!(Budget::resumed(per_hour, BUDGET_BANKED, Some((now, 0.0))).tokens, Budget::cap(per_hour), "a budget held from the start keeps it");
        let owed = Budget::resumed(per_hour, Duration::ZERO, Some((now, -50.0))).tokens;
        assert!(owed < -49.0, "a debt stays owed: {owed}");

        let dir = std::env::temp_dir().join(format!("planner-budgets-{}", uuid::Uuid::new_v4().simple()));
        let state = State::open(&dir).unwrap();
        assert_eq!(state.budgets().unwrap(), None);
        state.keep_budgets(now, [1.5, 2.0, -3.0, 4.0]).unwrap();
        assert_eq!(state.budgets().unwrap(), Some((now, [1.5, 2.0, -3.0, 4.0])));
        drop(state);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Holds the state at `PLANNER_HOLD_STATE` for a minute, as a planner still stopping would; run as its own process by the test below.
    #[test]
    #[ignore]
    fn hold_the_state() {
        let Ok(dir) = std::env::var("PLANNER_HOLD_STATE") else { return };
        let _held = State::open(Path::new(&dir)).unwrap();
        std::fs::write(format!("{dir}.held"), "").unwrap();
        std::thread::sleep(Duration::from_secs(60));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_state_another_planner_still_holds_is_opened_once_let_go_and_any_other_failure_fails_at_once() {
        let dir = std::env::temp_dir().join(format!("planner-lock-{}", uuid::Uuid::new_v4().simple()));
        let mut holder = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--ignored", "--exact", "planner::tests::hold_the_state"])
            .env("PLANNER_HOLD_STATE", &dir)
            .stdout(std::process::Stdio::null())
            .spawn()
            .unwrap();
        let held = format!("{}.held", dir.display());
        let started = Instant::now();
        while !Path::new(&held).exists() {
            assert!(started.elapsed() < Duration::from_secs(30), "the other process never held the state");
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        let still = State::open_when_free(&dir, Duration::from_millis(1500)).await.err().expect("held past the wait");
        assert!(format!("{still:#}").contains("While lock file"), "{still:#}");

        let stopping = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_secs(2)).await;
            holder.kill().unwrap();
            holder.wait().unwrap();
        });
        let started = Instant::now();
        State::open_when_free(&dir, Duration::from_secs(30)).await.unwrap();
        assert!(started.elapsed() >= Duration::from_secs(2));
        stopping.await.unwrap();

        let file = dir.join("a-file");
        std::fs::write(&file, "not a state").unwrap();
        let started = Instant::now();
        assert!(State::open_when_free(&file, Duration::from_secs(30)).await.is_err());
        assert!(started.elapsed() < LOCK_RETRY, "{:?}", started.elapsed());

        use std::os::unix::fs::PermissionsExt;
        let unwritable = dir.join("unwritable");
        std::fs::create_dir(&unwritable).unwrap();
        std::fs::write(unwritable.join("LOCK"), "").unwrap();
        std::fs::set_permissions(unwritable.join("LOCK"), std::fs::Permissions::from_mode(0o444)).unwrap();
        let started = Instant::now();
        // Root opens it anyway, and then there is nothing to check.
        if let Err(error) = State::open_when_free(&unwritable, Duration::from_secs(30)).await {
            assert!(format!("{error:#}").contains("/LOCK: Permission denied"), "{error:#}");
            assert!(started.elapsed() < LOCK_RETRY, "{:?}", started.elapsed());
        }
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_file(&held);
    }

    /// A state with the set's best, second worst and worst classes.
    fn three_class_state() -> (PathBuf, State) {
        let dir = std::env::temp_dir().join(format!("planner-classes-{}", uuid::Uuid::new_v4().simple()));
        let state = State::open(&dir).unwrap();
        let set = br#"{"sites": [{"host": "bench.example", "rule": "whole", "why": ["simpleqa"]}, {"host": "recent.example", "rule": "news", "since": "2020-01-01"}, {"host": "academic.example", "rule": "whole", "type": "academic"}]}"#;
        state.use_set(Arc::new(Set::parse(set).unwrap()));
        (dir, state)
    }

    fn version_in(seq: i64) -> Version {
        Version { content_sha1: "a1".into(), fetched_at: "2026-10-28T10:00:00+00:00".into(), page_only: false, seq: Some(seq), task_id: "t1".into(), stripped: None }
    }

    #[test]
    fn a_page_kept_in_place_of_a_worse_one_reads_no_more_once_the_worst_class_is_let_go_of() {
        let (dir, state) = three_class_state();
        let n: i64 = 20_000;
        let most = n + 1_000;
        for i in 0..n {
            state.wait(&format!("pages/academic.example/{i:07}"), &version_in(1 + i / 1_000), most, |_| false).unwrap();
        }
        for i in 0..1_000 {
            state.wait(&format!("pages/recent.example/{i:07}"), &version_in(100_000 + i), most, |_| false).unwrap();
        }
        state.class_waiting().unwrap();
        let started = Instant::now();
        for i in 0..n {
            let waited = state.wait(&format!("pages/bench.example/{i:07}"), &version_in(200_000), most, |_| false).unwrap();
            assert_eq!(waited, Waited::InPlaceOf(Class::Other));
        }
        let draining = started.elapsed() / n as u32;
        let started = Instant::now();
        for i in n..n + 200 {
            let waited = state.wait(&format!("pages/bench.example/{i:07}"), &version_in(200_000), most, |_| false).unwrap();
            assert_eq!(waited, Waited::InPlaceOf(Class::RecentNews));
        }
        let drained = started.elapsed() / 200;
        let started = Instant::now();
        for _ in 0..20 {
            assert_eq!(state.waiting_ahead(Class::Other, 0, REPLAN_FILES_PER_PASS, 50_000).unwrap(), (0, 0));
        }
        let ahead = started.elapsed() / 20;
        let _ = std::fs::remove_dir_all(&dir);
        assert!(drained < draining * 10, "a wait once the worst class is let go of reads past every key let go of: {drained:?} against {draining:?}");
        assert!(ahead < draining * 10, "counting a class with no page reads past its keys let go of: {ahead:?}");
    }

    #[test]
    fn class_keys_left_by_a_planner_without_classes_are_dropped_at_the_start_or_within_a_few_waits() {
        let (dir, state) = three_class_state();
        // The old planner re-planned 10,001 academic pages after this one gave them class keys, and kept one waiting.
        for i in 0..=EVICT_SCAN {
            state.db.put(class_key(Class::Other, 1, &format!("pages/academic.example/{i:07}")), "").unwrap();
        }
        state.db.put(waiting_key("pages/academic.example/live"), version_in(2).value()).unwrap();
        state.db.put(replan_key(2, "pages/academic.example/live"), "").unwrap();
        state.db.put(waiting_key("pages/academic.example/later"), version_in(4).value()).unwrap();
        state.db.put(replan_key(4, "pages/academic.example/later"), "").unwrap();
        state.waiting.store(2, Ordering::Relaxed);
        assert_eq!(state.class_waiting().unwrap(), 2);
        assert_eq!(state.prefixed(b"class/", b"class/").count(), 2, "only the waiting pages' class keys are left");
        assert_eq!(state.wait("pages/bench.example/0", &version_in(3), 2, |_| false).unwrap(), Waited::InPlaceOf(Class::Other));

        // Left while it runs, they are dropped as a search for a page to let go of reads past them.
        for i in 0..=EVICT_SCAN {
            state.db.put(class_key(Class::Other, 3, &format!("pages/academic.example/{i:07}")), "").unwrap();
        }
        let waits: Vec<Waited> = (1..3).map(|n| state.wait(&format!("pages/bench.example/{n}"), &version_in(5), 2, |_| false).unwrap()).collect();
        assert_eq!(waits, [Waited::Full, Waited::InPlaceOf(Class::Other)]);
        assert_eq!(state.prefixed(b"class/", b"class/").count(), 2, "the left keys read past are dropped");

        // A page that began waiting with an older change file than the last one let go of is found from the class's start.
        assert_eq!(state.wait("pages/academic.example/older", &version_in(1), 3, |_| false).unwrap(), Waited::Kept);
        assert_eq!(state.wait("pages/bench.example/3", &version_in(5), 3, |_| false).unwrap(), Waited::InPlaceOf(Class::Other));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The inputs cut in a clean hour of 2,500 tasks, after an hour to fill the banks, and the share the bulk feed paid; each lane offers pages of `chars` while it holds tasks, into one buffer as the rest lane's.
    fn task_hour(crawl: Option<usize>, bulk: Option<usize>) -> (f64, f64) {
        let caps = Caps { pages: 1_000, chars: 3_000_000, texts: 0 };
        let mut tasks = Tasks::new(2_500.0, 0.25, Duration::ZERO, None);
        let (mut inputs, mut bulk_paid, mut open, mut charged) = (0.0, 0.0, (0, 0), [0.0; 2]);
        for second in 0..7_200 {
            tasks.add(1.0 / 3600.0);
            for (payer, chars) in [(Payer::Crawl, crawl), (Payer::Bulk, bulk)] {
                let Some(chars) = chars else { continue };
                while tasks.holds(payer, 0.0) {
                    let before = caps.fill(open.0, open.1, 0);
                    open = (open.0 + 1, open.1 + chars);
                    let cost = caps.fill(open.0, open.1, 0) - before;
                    charged[payer as usize] += cost;
                    tasks.spend(payer, cost);
                    if open.0 >= caps.pages || open.1 >= caps.chars {
                        tasks.settle(charged);
                        if second >= 3_600 {
                            inputs += 1.0;
                            bulk_paid += charged[1] / (charged[0] + charged[1]);
                        }
                        (open, charged) = ((0, 0), [0.0; 2]);
                    }
                }
            }
        }
        (inputs, bulk_paid / inputs)
    }

    #[test]
    fn the_task_budget_cuts_its_hourly_inputs_and_bulk_share_whatever_the_pages_are_like() {
        // Long crawled pages beside short bulk rows, short crawled pages beside long bulk texts, and each lane alone.
        for (crawl, bulk, share) in [(Some(12_000), Some(1_500), true), (Some(2_000), Some(60_000), true), (Some(12_000), None, false), (None, Some(800), false)] {
            let (inputs, bulk_share) = task_hour(crawl, bulk);
            assert!((inputs - 2_500.0).abs() <= 75.0, "{inputs} inputs in the hour for crawl {crawl:?} and bulk {bulk:?}");
            if share {
                assert!((bulk_share - 0.25).abs() <= 0.03, "the bulk feed paid {bulk_share} for crawl {crawl:?} and bulk {bulk:?}");
            }
        }
    }

    #[test]
    fn an_input_costs_one_task_however_full_it_was_cut() {
        let mut tasks = Tasks::new(3_600.0, 0.25, Duration::ZERO, None);
        tasks.tokens = [10.0, 10.0];
        tasks.settle([0.3, 0.1]);
        assert!((tasks.tokens[0] - 9.55).abs() < 1e-9 && (tasks.tokens[1] - 9.85).abs() < 1e-9, "a part-filled input is paid up to a task by each payer's share");
        tasks.settle([0.9, 0.3]);
        assert!((tasks.tokens[0] - 9.7).abs() < 1e-9 && (tasks.tokens[1] - 9.9).abs() < 1e-9, "an input over its cap pays back the excess");
        tasks.tokens = [tasks.cap(), -1.0];
        tasks.add(60.0 / 3600.0);
        assert!(tasks.tokens[1] > 0.0 && tasks.tokens[0] == tasks.cap(), "what a full lane cannot bank goes to the other");
    }
}
