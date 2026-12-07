//! The v1 set: which pages belong in the index, site by site, as `v1-set.json` lists them for the crawl list builder, the planner and the indexer.

use std::collections::{HashMap, HashSet};

use anyhow::{anyhow, bail, Result};
use desearch::canonical::canonicalize;
use desearch::time::{civil_from_days, days_from_civil};
use serde_json::Value;

/// What the set takes of one site.
#[derive(Clone, Debug, PartialEq)]
pub enum Rule {
    /// Pages dated on or after `since`, an ISO date, or of any date without it, by `published` or a date in the URL path; with `hubs`, its undated hub pages too.
    News {
        since: Option<String>,
        hubs: bool,
    },
    /// Every page, or every page under one of `paths`; with `own`, of the listed host itself only, never the hosts under it.
    Whole {
        paths: Vec<String>,
        own: bool,
    },
    /// Pages from a bulk source, and the site's crawled pages too.
    Bulk,
    /// Pages from a bulk source only; the site's crawled pages are out.
    BulkOnly,
    /// The host's own homepage and pages at most `depth` levels down, never the hosts under it.
    Landing {
        depth: usize,
    },
    Out,
}

/// Path levels a landing page has at most unless its entry names a `depth`, a leading English locale (`/en-us/`) not counted.
pub const LANDING_DEPTH: usize = 1;

/// Why a page is left out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    Unlisted,
    Undated,
    BeforeSince,
    OffPaths,
    /// A crawled page of a site the set takes from bulk sources only.
    Crawled,
}

/// How much a site's pages are worth embedding while the budget is short, best first.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Class {
    /// A site a benchmark cites, whatever its rule.
    Benchmark,
    /// A ranked site's homepage and first-level pages.
    Landing,
    Docs,
    Reference,
    /// A news site taken for every year.
    News,
    /// A news site taken from its `since`.
    RecentNews,
    /// Every other site, whole academic and public ones among them.
    #[default]
    Other,
}

impl Class {
    pub const ALL: [Class; 7] = [Class::Benchmark, Class::Landing, Class::Docs, Class::Reference, Class::News, Class::RecentNews, Class::Other];

    pub fn of(rule: &Rule, kind: Option<&str>, why: &[&str]) -> Class {
        match rule {
            Rule::Out => Class::Other,
            _ if why.iter().any(|word| !BACKING.contains(word)) => Class::Benchmark,
            Rule::Landing { .. } => Class::Landing,
            Rule::News { since: None, .. } => Class::News,
            Rule::News { since: Some(_), .. } => Class::RecentNews,
            _ if kind == Some("docs") => Class::Docs,
            _ if kind == Some("reference") => Class::Reference,
            _ => Class::Other,
        }
    }

    pub fn from_digit(digit: u8) -> Option<Class> {
        Class::ALL.get(usize::from(digit.checked_sub(b'0')?)).copied()
    }

    pub fn digit(self) -> char {
        char::from(b'0' + self as u8)
    }
}

/// The set's backings that name no benchmark; any other word in a site's `why` is a benchmark's name.
const BACKING: [&str; 10] = ["wikidata", "news-list", "news-major", "news", "judge", "academic", "public", "docs", "evergreen", "rank"];

/// How a page the set takes is in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Admitted {
    ByRule,
    /// A news page with no date at all, in as an article because the file's `undated` is `article`.
    UndatedArticle,
    /// A news page with no date at all, in as a hub page of a site with `hubs`.
    UndatedHub,
}

/// What makes an undated page a hub page, as the set file's `hub_pages` names it: its type, or a word of a path level.
#[derive(Debug, Default)]
struct HubPages {
    types: Vec<String>,
    words: HashSet<String>,
}

impl HubPages {
    /// A page of a hub type, or one with a data word as a path level or as a word of one split at `-`, `_` and `.`, in ASCII lower case.
    fn take(&self, path: &str, page_type: Option<&str>) -> bool {
        page_type.is_some_and(|kind| self.types.iter().any(|hub| hub == kind))
            || path.split('/').filter(|level| !level.is_empty()).map(str::to_ascii_lowercase).any(|level| self.words.contains(&level) || level.split(['-', '_', '.']).any(|word| self.words.contains(word)))
    }
}

#[derive(Debug, Default)]
pub struct Set {
    /// When the set was built, as its file says.
    pub built: Option<String>,
    sites: HashMap<String, (Rule, Class)>,
    /// Listed hosts of type `reference`.
    references: HashSet<String>,
    /// Undated news pages typed `article` are in.
    undated_articles: bool,
    /// Undated hub pages of news sites with `hubs` are in.
    hub_pages: Option<HubPages>,
    /// Pages the set takes by their URL, whatever their host's rule says.
    pages: HashSet<String>,
    /// Every form a listed URL's row is published under: canonical, and without a default port.
    page_forms: HashSet<String>,
}

impl Set {
    pub fn parse(raw: &[u8]) -> Result<Set> {
        let file: Value = serde_json::from_slice(raw)?;
        let entries = file["sites"].as_array().ok_or_else(|| anyhow!("the set file has no sites"))?;
        let (mut sites, mut references) = (HashMap::new(), HashSet::new());
        for entry in entries {
            let host = entry["host"].as_str().map(host_of).filter(|host| !host.is_empty()).ok_or_else(|| anyhow!("a set entry without a host: {entry}"))?;
            let rule = match entry["rule"].as_str() {
                Some("news") => {
                    let since = match entry["since"].as_str() {
                        None => None,
                        Some(since) => Some(iso_date(since).ok_or_else(|| anyhow!("{host}: since {since:?} is not an ISO date"))?),
                    };
                    let hubs = match &entry["hubs"] {
                        Value::Null => false,
                        Value::Bool(hubs) => *hubs,
                        other => bail!("{host}: hubs {other} is not true or false"),
                    };
                    Rule::News { since, hubs }
                }
                Some("whole") => Rule::Whole {
                    paths: entry["paths"].as_array().into_iter().flatten().filter_map(Value::as_str).map(String::from).collect(),
                    own: match &entry["own_host"] {
                        Value::Null => false,
                        Value::Bool(own) => *own,
                        other => bail!("{host}: own_host {other} is not true or false"),
                    },
                },
                Some("bulk") => Rule::Bulk,
                Some("bulk_only") => Rule::BulkOnly,
                Some("landing") => Rule::Landing {
                    depth: match &entry["depth"] {
                        Value::Null => LANDING_DEPTH,
                        depth => depth.as_u64().filter(|depth| *depth >= 1).and_then(|depth| usize::try_from(depth).ok()).ok_or_else(|| anyhow!("{host}: depth {depth} is not a whole number from 1"))?,
                    },
                },
                Some("out") => Rule::Out,
                other => bail!("{host}: unknown rule {other:?}"),
            };
            let why: Vec<&str> = entry["why"].as_array().into_iter().flatten().filter_map(Value::as_str).collect();
            let class = Class::of(&rule, entry["type"].as_str(), &why);
            if entry["type"].as_str() == Some("reference") {
                references.insert(host.clone());
            }
            sites.insert(host, (rule, class));
        }
        let undated_articles = match file["undated"].as_str() {
            None | Some("out") => false,
            Some("article") => true,
            Some(other) => bail!("undated {other:?} is not article or out"),
        };
        let hub_pages = match &file["hub_pages"] {
            Value::Null => None,
            found => {
                let strings = |name: &str| -> Result<Vec<String>> {
                    let values = found[name].as_array().ok_or_else(|| anyhow!("hub_pages has no list of {name}"))?;
                    values.iter().map(|value| value.as_str().map(String::from).ok_or_else(|| anyhow!("hub_pages {name}: {value} is not a string"))).collect()
                };
                Some(HubPages { types: strings("types")?, words: strings("words")?.into_iter().collect() })
            }
        };
        let pages = match &file["pages"] {
            Value::Null => HashSet::new(),
            Value::Array(urls) => {
                urls.iter().map(|url| url.as_str().map(String::from).ok_or_else(|| anyhow!("pages: {url} is not a URL"))).collect::<Result<_>>()?
            }
            other => bail!("pages {other} is not a list of URLs"),
        };
        let page_forms = pages.iter().flat_map(|url: &String| page_forms(url)).collect();
        Ok(Set { built: file["built"].as_str().map(String::from), sites, references, undated_articles, hub_pages, pages, page_forms })
    }

    /// The listed host a host is, or is nearest under, and its rule.
    pub fn site(&self, host: &str) -> Option<(&str, &Rule)> {
        self.entry(host).map(|(listed, (rule, _))| (listed, rule))
    }

    /// Whether the listed host a host is, or is nearest under, is of type `reference`.
    pub fn reference(&self, host: &str) -> bool {
        self.entry(host).is_some_and(|(listed, _)| self.references.contains(listed))
    }

    /// Whether the set takes pages of some site of `class`.
    pub fn has(&self, class: Class) -> bool {
        self.sites.values().any(|(rule, held)| *held == class && *rule != Rule::Out)
    }

    /// The class of the listed host a host is, or is nearest under; `Other` when none is listed.
    pub fn class(&self, host: &str) -> Class {
        self.entry(host).map_or(Class::Other, |(_, (_, class))| *class)
    }

    fn entry(&self, host: &str) -> Option<(&str, &(Rule, Class))> {
        let host = host_of(without_port(host));
        let mut rest = host.as_str();
        loop {
            if let Some((listed, entry)) = self.sites.get_key_value(rest) {
                return Some((listed.as_str(), entry));
            }
            rest = rest.split_once('.')?.1;
        }
    }

    /// Whether `url` is on the pages list in any form its row is published under, which takes it whatever its language.
    pub fn listed(&self, url: &str) -> bool {
        self.pages.contains(url) || page_forms(url).iter().any(|form| self.page_forms.contains(form))
    }

    /// Whether the crawled page at `url` is in, by the rule of its host's entry, and how.
    pub fn admit(&self, url: &str, published: &str, page_type: Option<&str>) -> Result<Admitted, Refusal> {
        self.admit_from(url, published, page_type, false)
    }

    /// Whether the page at `url`, from the bulk feed or crawled, is in, as a listed page or by the rule of its host's entry, and how.
    pub fn admit_from(&self, url: &str, published: &str, page_type: Option<&str>, bulk: bool) -> Result<Admitted, Refusal> {
        if self.listed(url) {
            return Ok(Admitted::ByRule);
        }
        let (host, path) = split_url(url);
        let Some((listed, rule)) = self.site(host) else { return Err(Refusal::Unlisted) };
        match rule {
            Rule::Landing { .. } if !own_host(host, listed) => Err(Refusal::Unlisted),
            Rule::Landing { depth } if !landing_page(url, *depth) => Err(Refusal::OffPaths),
            Rule::Landing { .. } => Ok(Admitted::ByRule),
            Rule::Out => Err(Refusal::Unlisted),
            Rule::News { since, hubs } => match page_date(published, url) {
                None if self.undated_articles && page_type == Some("article") => Ok(Admitted::UndatedArticle),
                None if *hubs && self.hub_pages.as_ref().is_some_and(|hub_pages| hub_pages.take(path, page_type)) => Ok(Admitted::UndatedHub),
                None => Err(Refusal::Undated),
                Some(date) if since.as_ref().is_some_and(|since| date < *since) => Err(Refusal::BeforeSince),
                Some(_) => Ok(Admitted::ByRule),
            },
            Rule::Whole { own: true, .. } if !own_host(host, listed) => Err(Refusal::Unlisted),
            Rule::Whole { paths, .. } if !paths.is_empty() && !paths.iter().any(|prefix| path.starts_with(prefix.as_str())) => Err(Refusal::OffPaths),
            Rule::BulkOnly if !bulk => Err(Refusal::Crawled),
            Rule::Whole { .. } | Rule::Bulk | Rule::BulkOnly => Ok(Admitted::ByRule),
        }
    }

    pub fn len(&self) -> usize {
        self.sites.len()
    }

    pub fn is_empty(&self) -> bool {
        self.sites.is_empty()
    }
}

/// A URL's host and its path from the first `/`, without the query or fragment.
/// The forms a listed URL's row can be published under: as given, canonical, and either without a default port.
pub fn page_forms(url: &str) -> Vec<String> {
    let mut forms = vec![url.to_string()];
    if let Ok(canonical) = canonicalize(url) {
        forms.push(canonical);
    }
    let portless: Vec<String> = forms.iter().filter_map(|form| without_default_port(form)).collect();
    forms.extend(portless);
    forms
}

/// The URL without an explicit default port (`:443` on https, `:80` on http).
pub fn without_default_port(url: &str) -> Option<String> {
    let (scheme, rest) = url.split_once("://")?;
    let port = match scheme.to_ascii_lowercase().as_str() {
        "https" => ":443",
        "http" => ":80",
        _ => return None,
    };
    let end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let host = rest[..end].strip_suffix(port)?;
    Some(format!("{scheme}://{host}{}", &rest[end..]))
}

/// A key host without its port: page keys keep an explicit port, set hosts never carry one.
fn without_port(host: &str) -> &str {
    let Some((bare, port)) = host.rsplit_once(':') else { return host };
    let digits = !port.is_empty() && port.bytes().all(|b| b.is_ascii_digit());
    if digits && !bare.is_empty() && (bare.ends_with(']') || !bare.contains(':')) { bare } else { host }
}

fn split_url(url: &str) -> (&str, &str) {
    let rest = url.split_once("://").map_or(url, |(_, rest)| rest);
    let rest = &rest[..rest.find(['?', '#']).unwrap_or(rest.len())];
    let (authority, path) = rest.find('/').map_or((rest, "/"), |at| (&rest[..at], &rest[at..]));
    let host = authority.rsplit_once('@').map_or(authority, |(_, host)| host);
    (host.split_once(':').map_or(host, |(host, _)| host), path)
}

/// Whether a host is the listed host itself, or its `www.` or `m.` host.
fn own_host(host: &str, listed: &str) -> bool {
    let host = host_of(host);
    host == listed || host.strip_prefix("m.") == Some(listed)
}

/// A homepage or a page at most `depth` levels down with no query; a leading English locale (`en`, `en-us`) is no level, and a page under another locale (`de-de`) is none.
pub fn landing_page(url: &str, depth: usize) -> bool {
    let rest = url.split_once("://").map_or(url, |(_, rest)| rest);
    let rest = &rest[..rest.find('#').unwrap_or(rest.len())];
    let (rest, query) = rest.split_once('?').unwrap_or((rest, ""));
    let mut levels = rest.find('/').map_or("", |at| &rest[at..]).split('/').filter(|level| !level.is_empty()).peekable();
    match levels.peek() {
        Some(first) if first.eq_ignore_ascii_case("en") || (locale(first) && first[..2].eq_ignore_ascii_case("en")) => {
            levels.next();
        }
        Some(first) if locale(first) => return false,
        _ => {}
    }
    query.is_empty() && levels.count() <= depth
}

/// Two letters, `-` or `_`, two letters: `en-us`, `de_DE`.
fn locale(level: &str) -> bool {
    let b = level.as_bytes();
    b.len() == 5 && b[..2].iter().all(u8::is_ascii_alphabetic) && matches!(b[2], b'-' | b'_') && b[3..].iter().all(u8::is_ascii_alphabetic)
}

/// A host as the set names it: lowercase, without `www.`, and a mobile `<x>.m.<site>` as `<x>.<site>`.
pub fn host_of(host: &str) -> String {
    let host = host.trim().trim_end_matches('.').to_lowercase();
    let host = host.strip_prefix("www.").unwrap_or(&host);
    match host.split_once(".m.") {
        Some((first, rest)) if !first.contains('.') && rest.contains('.') => format!("{first}.{rest}"),
        _ => host.to_string(),
    }
}

/// A page's date: its `published` date when that opens with an ISO date, else a date in its URL path.
pub fn page_date(published: &str, url: &str) -> Option<String> {
    iso_date(published).or_else(|| url_date(url))
}

/// `YYYY-MM-DD` when `text` opens with a real calendar date, of any year.
pub fn iso_date(text: &str) -> Option<String> {
    let head = text.trim().get(..10)?;
    let b = head.as_bytes();
    let shaped = b[4] == b'-' && b[7] == b'-' && b.iter().enumerate().all(|(at, c)| at == 4 || at == 7 || c.is_ascii_digit());
    shaped.then(|| calendar(&head[..4], &head[5..7], &head[8..10])).flatten().map(|_| head.to_string())
}

/// A date in a URL's path: `/YYYY/MM/DD/`, `/YYYY/MM/` (the first of the month), or `YYYY-MM-DD` or `YYYYMMDD` standing apart from other digits.
pub fn url_date(url: &str) -> Option<String> {
    let parts: Vec<&str> = split_url(url).1.split('/').collect();
    for (at, part) in parts.iter().enumerate() {
        if part.len() == 4 {
            if let Some(month) = parts.get(at + 1).filter(|m| (1..=2).contains(&m.len())) {
                let day = parts.get(at + 2).filter(|d| (1..=2).contains(&d.len())).copied().unwrap_or("1");
                if let Some(found) = date(part, month, day).or_else(|| date(part, month, "1")) {
                    return Some(found);
                }
            }
        }
        if let Some(found) = digits_date(part) {
            return Some(found);
        }
    }
    None
}

fn digits_date(part: &str) -> Option<String> {
    let b = part.as_bytes();
    let digit = |at: usize| b.get(at).is_some_and(u8::is_ascii_digit);
    for at in (0..b.len()).filter(|&at| digit(at) && (at == 0 || !digit(at - 1))) {
        let piece = |from: usize, to: usize| part.get(at + from..at + to).unwrap_or("");
        let dashed = b.get(at + 4) == Some(&b'-') && b.get(at + 7) == Some(&b'-') && !digit(at + 10);
        if let Some(found) = dashed.then(|| date(piece(0, 4), piece(5, 7), piece(8, 10))).flatten() {
            return Some(found);
        }
        let compact = (at..at + 8).all(digit) && !digit(at + 8);
        if let Some(found) = compact.then(|| date(piece(0, 4), piece(4, 6), piece(6, 8))).flatten() {
            return Some(found);
        }
    }
    None
}

/// A URL's date: a real calendar date from 1990 to 2099.
fn date(year: &str, month: &str, day: &str) -> Option<String> {
    let (year, month, day) = calendar(year, month, day)?;
    (1990..=2099).contains(&year).then(|| format!("{year:04}-{month:02}-{day:02}"))
}

/// Year, month and day when they name a day that exists.
fn calendar(year: &str, month: &str, day: &str) -> Option<(i64, i64, i64)> {
    let found: (i64, i64, i64) = (year.parse().ok()?, month.parse().ok()?, day.parse().ok()?);
    ((1..=12).contains(&found.1) && civil_from_days(days_from_civil(found.0, found.1, found.2)) == found).then_some(found)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dates_come_from_published_or_the_url_path() {
        assert_eq!(page_date("2024-03-15T10:00:00+00:00", "https://a.example/x"), Some("2024-03-15".into()));
        assert_eq!(page_date("March 15, 2024", "https://a.example/2023/11/02/story"), Some("2023-11-02".into()));
        assert_eq!(url_date("https://a.example/news/2021/7/slug"), Some("2021-07-01".into()));
        assert_eq!(url_date("https://a.example/a/story-2022-05-09-slug"), Some("2022-05-09".into()));
        assert_eq!(url_date("https://a.example/a/2022-05-09-123"), Some("2022-05-09".into()));
        assert_eq!(url_date("https://a.example/20190412/slug.html"), Some("2019-04-12".into()));
        assert_eq!(url_date("https://a.example/a/123456789/slug"), None, "a long number is not a date");
        assert_eq!(url_date("https://a.example/p/2024"), None, "a year alone is not a date");
        assert_eq!(url_date("https://a.example/x?d=2024-01-01"), None, "only the path counts");
        assert_eq!(url_date("https://a.example/2024/13/x"), None);
        assert_eq!(url_date("https://a.example/a/2022-05-0\u{e9}"), None);
        assert_eq!(url_date("https://2024-01-01.example/a"), None, "the host is not the path");
        assert_eq!(url_date("https://a.example/2023/02/30/x"), Some("2023-02-01".into()), "a day that does not exist falls back to the month");
        assert_eq!(url_date("https://a.example/a/20230230/x"), None);
        assert_eq!(url_date("https://a.example/2024/02/29/x"), Some("2024-02-29".into()));
        assert_eq!(page_date("1985-06-01", "https://a.example/x"), Some("1985-06-01".into()), "a published date of any year");
        assert_eq!(page_date("2024-02-30", "https://a.example/2023/05/x"), Some("2023-05-01".into()));
    }

    #[test]
    fn a_host_takes_the_rule_of_the_nearest_listed_host_it_is_under() {
        let set = Set::parse(
            br#"{"sites": [
                {"host": "apnews.com", "rule": "news", "since": "2020-01-01"},
                {"host": "www.Nature.com", "rule": "whole"},
                {"host": "en.wikipedia.org", "rule": "bulk", "source": "wikipedia"},
                {"host": "blogs.nature.com", "rule": "out"}
            ]}"#,
        )
        .unwrap();
        assert_eq!(set.site("www.media.nature.com").map(|s| s.0), Some("nature.com"));
        assert_eq!(set.site("en.m.wikipedia.org").map(|s| s.0), Some("en.wikipedia.org"));
        assert_eq!(set.admit("https://x.blogs.nature.com/a", "", None), Err(Refusal::Unlisted), "out shuts its host and everything under it");
        assert_eq!(
            set.admit("https://apnews.com/article/abc", "", Some("article")),
            Err(Refusal::Undated),
            "undated articles are out unless the file says otherwise"
        );
        assert_eq!(set.admit("https://apnews.com/article/abc", "2019-12-31", None), Err(Refusal::BeforeSince));
        assert_eq!(set.admit("https://APNEWS.com:443/2020/01/01/abc", "", None), Ok(Admitted::ByRule));
        assert!(Set::parse(br#"{"undated": "sometimes", "sites": []}"#).is_err());
        assert_eq!(set.class("apnews.com"), Class::RecentNews);
        let landing = Set::parse(br#"{"sites": [{"host": "vendor.example", "rule": "landing"}]}"#).unwrap();
        assert_eq!(landing.admit("https://www.vendor.example/en_GB/about", "", None), Ok(Admitted::ByRule));
        assert_eq!(landing.admit("https://vendor.example/products/gpu", "", None), Err(Refusal::OffPaths));
        assert_eq!(landing.admit("https://shop.vendor.example/", "", None), Err(Refusal::Unlisted), "landing takes its own host only");
        assert!(!landing_page("https://vendor.example/fr-fr/", 1) && !landing_page("https://vendor.example?p=1", 1) && landing_page("https://vendor.example/a#b?c", 1));
        assert!(Set::parse(br#"{"sites": [{"host": "a.example", "rule": "news", "since": "soon"}]}"#).is_err());
    }

    #[test]
    fn a_bulk_only_site_takes_bulk_rows_and_refuses_its_crawled_pages() {
        let set = Set::parse(
            br#"{"sites": [
                {"host": "uniprot.org", "rule": "bulk_only", "source": "uniprot-swissprot", "type": "reference"},
                {"host": "sec.gov", "rule": "bulk", "source": "edgar"}
            ]}"#,
        )
        .unwrap();
        let entry = "https://www.uniprot.org/uniprotkb/P69905/entry";
        assert_eq!(set.admit_from(entry, "", Some("reference"), true), Ok(Admitted::ByRule));
        assert_eq!(set.admit_from(entry, "", Some("other"), false), Err(Refusal::Crawled));
        assert_eq!(set.admit("https://rest.uniprot.org/uniprotkb/P69905/publications", "", Some("listing")), Err(Refusal::Crawled), "the hosts under it too");
        assert!(set.reference("www.uniprot.org"));
        assert_eq!(set.class("uniprot.org"), Class::Reference);
        for bulk in [true, false] {
            assert_eq!(set.admit_from("https://www.sec.gov/Archives/edgar/data/1/a.htm", "", None, bulk), Ok(Admitted::ByRule), "bulk takes crawled pages too");
        }
        assert!(Set::parse(br#"{"sites": [{"host": "uniprot.org", "rule": "bulk-only"}]}"#).is_err(), "an unknown rule fails the set");
    }

    #[test]
    fn a_landing_entry_may_go_deeper_and_an_established_outlet_gives_its_undated_hub_pages() {
        let set = Set::parse(
            br#"{"hub_pages": {"types": ["home", "listing"], "words": ["scoreboard", "table"]}, "sites": [
                {"host": "deep.example", "rule": "landing", "depth": 3},
                {"host": "outlet.example", "rule": "news", "hubs": true},
                {"host": "plain.example", "rule": "news"}
            ]}"#,
        )
        .unwrap();
        assert_eq!(set.admit("https://deep.example/a/b/c", "", None), Ok(Admitted::ByRule));
        assert_eq!(set.admit("https://deep.example/a/b/c/d", "", None), Err(Refusal::OffPaths));
        assert_eq!(set.admit("https://outlet.example/world/", "", Some("listing")), Ok(Admitted::UndatedHub));
        assert_eq!(set.admit("https://outlet.example/NFL/Scoreboard?week=9", "", Some("other")), Ok(Admitted::UndatedHub));
        assert_eq!(set.admit("https://outlet.example/premier-league-table", "", None), Ok(Admitted::UndatedHub));
        assert_eq!(set.admit("https://outlet.example/tabletop", "", None), Err(Refusal::Undated));
        assert_eq!(set.admit("https://plain.example/world/", "", Some("listing")), Err(Refusal::Undated), "no hubs, no hub pages");
        let own = Set::parse(br#"{"sites": [{"host": "mag.example", "rule": "whole", "own_host": true}, {"host": "nulls.example", "rule": "landing", "depth": null, "hubs": null, "own_host": null}]}"#).unwrap();
        assert_eq!(own.admit("https://www.mag.example/reviews/a/b/c/d?x=1", "", None), Ok(Admitted::ByRule));
        assert_eq!(own.admit("https://shop.mag.example/x", "", None), Err(Refusal::Unlisted), "a whole entry for its own host takes no host under it");
        assert_eq!(own.admit("https://nulls.example/a/b", "", None), Err(Refusal::OffPaths), "null is no value: depth 1");
        assert!(Set::parse(br#"{"sites": [{"host": "a.example", "rule": "whole", "own_host": 1}]}"#).is_err());
        let bare = Set::parse(br#"{"sites": [{"host": "outlet.example", "rule": "news", "hubs": true}]}"#).unwrap();
        assert_eq!(bare.admit("https://outlet.example/world/", "", Some("listing")), Err(Refusal::Undated), "hubs need the file's hub pages");
        for bad in [
            &br#"{"sites": [{"host": "a.example", "rule": "landing", "depth": 0}]}"#[..],
            br#"{"sites": [{"host": "a.example", "rule": "landing", "depth": "3"}]}"#,
            br#"{"sites": [{"host": "a.example", "rule": "news", "hubs": "yes"}]}"#,
            br#"{"hub_pages": {"types": ["home"]}, "sites": []}"#,
            br#"{"hub_pages": {"types": ["home"], "words": [1]}, "sites": []}"#,
        ] {
            assert!(Set::parse(bad).is_err(), "{}", String::from_utf8_lossy(bad));
        }
    }

    #[test]
    fn a_listed_page_is_in_whatever_its_host_s_rule_says() {
        let set = Set::parse(
            br#"{"pages": ["https://unlisted.example/a/b", "https://shut.example/x?id=1", "https://outlet.example/world/"], "sites": [
                {"host": "shut.example", "rule": "out", "why": ["people-search"]},
                {"host": "outlet.example", "rule": "news"}
            ]}"#,
        )
        .unwrap();
        assert_eq!(set.admit("https://unlisted.example/a/b", "", None), Ok(Admitted::ByRule), "a listed page on a host the set does not list");
        assert_eq!(set.admit("https://unlisted.example/a/c", "", None), Err(Refusal::Unlisted), "its host's other pages stay out");
        assert_eq!(set.admit_from("https://shut.example/x?id=1", "", None, true), Ok(Admitted::ByRule), "an out host's listed page");
        assert_eq!(set.admit("https://shut.example/x?id=2", "", None), Err(Refusal::Unlisted));
        assert_eq!(set.admit("https://outlet.example/world/", "", Some("listing")), Ok(Admitted::ByRule), "an undated page of a news site");
        assert_eq!(set.admit("https://www.unlisted.example/a/b", "", None), Err(Refusal::Unlisted), "only the exact URL");
        assert_eq!(set.len(), 2, "pages are not sites");
        let plain = Set::parse(br#"{"built": "2026-11-11", "news": "A", "undated": "article", "sites": [{"host": "a.example", "rule": "whole"}]}"#).unwrap();
        assert_eq!(plain.admit("https://a.example/p", "", None), Ok(Admitted::ByRule), "a set file without pages reads as before");
        assert_eq!(Set::parse(br#"{"pages": [], "sites": []}"#).unwrap().admit("https://a.example/", "", None), Err(Refusal::Unlisted));
        for bad in [&br#"{"pages": "https://a.example/", "sites": []}"#[..], br#"{"pages": [1], "sites": []}"#] {
            assert!(Set::parse(bad).is_err(), "{}", String::from_utf8_lossy(bad));
        }
    }

    #[test]
    fn a_listed_url_is_in_under_the_canonical_form_its_row_is_published_under() {
        let set = Set::parse(
            br#"{"pages": ["https://x.org/a?b=1,2&utm_source=q&hl#top", "https://eia.gov:443/t?id=9"], "sites": [
                {"host": "landing.example", "rule": "landing"}
            ]}"#,
        )
        .unwrap();
        assert_eq!(set.admit("https://x.org/a?b=1%2C2&hl=", "", None), Ok(Admitted::ByRule), "the stored canonical form of a listed URL");
        assert_eq!(set.admit("https://x.org/a?b=1,2&utm_source=q&hl#top", "", None), Ok(Admitted::ByRule), "the listed string itself");
        assert_eq!(set.admit("https://x.org/a?b=1%2C3", "", None), Err(Refusal::Unlisted));
        assert!(set.listed("https://x.org/a?b=1%2C2&hl="));
        assert_eq!(set.admit("https://eia.gov/t?id=9", "", None), Ok(Admitted::ByRule), "a listed URL with a default port, stored without it");
        assert_eq!(set.admit("https://eia.gov:443/t?id=9", "", None), Ok(Admitted::ByRule));
        assert_eq!(without_default_port("https://x.org:2087/a"), None);
    }

    #[test]
    fn a_key_host_with_a_port_has_its_host_s_class() {
        let set = Set::parse(br#"{"sites": [{"host": "eia.gov", "rule": "whole", "why": ["reference"]}]}"#).unwrap();
        assert_eq!(set.class("eia.gov:443"), set.class("eia.gov"));
        assert!(set.site("eia.gov:443").is_some());
        assert_eq!(without_port("[2001:db8::1]:443"), "[2001:db8::1]");
    }

    #[test]
    fn a_site_s_class_comes_from_its_why_then_its_rule_and_type() {
        let set = Set::parse(
            br#"{"sites": [
                {"host": "latimes.com", "rule": "news", "type": "news", "why": ["wikidata", "simpleqa"]},
                {"host": "apnews.com", "rule": "news", "type": "news", "why": ["wikidata", "news-list"]},
                {"host": "local.example", "rule": "news", "since": "2025-10-01", "type": "news", "why": ["news"]},
                {"host": "docs.python.org", "rule": "whole", "type": "docs", "why": ["docs"]},
                {"host": "britannica.com", "rule": "whole", "type": "reference", "why": ["judge", "wikidata"]},
                {"host": "en.wikipedia.org", "rule": "bulk", "source": "wikipedia", "type": "reference", "why": ["benchmark"]},
                {"host": "nature.com", "rule": "whole", "type": "academic", "why": ["academic", "wikidata"]},
                {"host": "sec.gov", "rule": "whole", "type": "public", "why": ["public"]},
                {"host": "nvidia.com", "rule": "whole", "type": "company"},
                {"host": "vendor.example", "rule": "landing", "type": "company", "why": ["rank"]},
                {"host": "blogs.nature.com", "rule": "out", "why": ["spam"]}
            ]}"#,
        )
        .unwrap();
        let classes: Vec<Class> = [
            "latimes.com",
            "apnews.com",
            "local.example",
            "docs.python.org",
            "britannica.com",
            "en.m.wikipedia.org",
            "nature.com",
            "sec.gov",
            "nvidia.com",
            "www.vendor.example",
            "unlisted.example",
        ]
        .iter()
        .map(|host| set.class(host))
        .collect();
        use Class::*;
        assert_eq!(classes, [Benchmark, News, RecentNews, Docs, Reference, Benchmark, Other, Other, Other, Landing, Other]);
        assert!(Class::ALL.windows(2).all(|pair| pair[0] < pair[1]), "best first");
        assert_eq!(set.class("blogs.nature.com"), Other, "an out site's reasons name no benchmark");
        assert!(Class::ALL.iter().all(|class| set.has(*class)));
        let news_only = Set::parse(br#"{"sites": [{"host": "a.example", "rule": "news"}, {"host": "b.example", "rule": "out", "why": ["spam"]}]}"#).unwrap();
        assert_eq!(Class::ALL.map(|class| news_only.has(class)), [false, false, false, false, true, false, false]);
        assert!(Class::ALL.iter().all(|class| Class::from_digit(class.digit() as u8) == Some(*class)));
    }
}
