//! Texts a bulk feed's pages would be embedded as, by domain: what a bulk run costs in page-v2 vectors.

use std::collections::BTreeMap;

use desearch::feeds::BULK;
use publisher::compactor::{feed_key, latest_bulk, LocalStore, Store};
use publisher::current::{decode_changes, ChangeRow};
use publisher::planner::texts;

fn main() -> anyhow::Result<()> {
    let root = std::env::args().nth(1).expect("a log folder");
    let store = LocalStore { root: root.into() };
    let mut by_domain: BTreeMap<String, (usize, usize, usize, usize, Vec<usize>)> = BTreeMap::new();
    for seq in 1..=latest_bulk(&store)? {
        let Some(key) = feed_key(&store, &BULK, seq)? else { continue };
        for row in decode_changes(store.get(&key)?.expect("numbered file"), seq)? {
            let ChangeRow::Page(page) = row else { continue };
            let chars = page.record.text.chars().count();
            let entry = by_domain.entry(page.record.domain.clone()).or_default();
            entry.0 += 1;
            if chars < 300 {
                entry.1 += 1;
                continue;
            }
            entry.2 += texts(&page.key, &page.record).len();
            entry.3 += chars;
            entry.4.push(chars);
        }
    }
    println!("{:28} {:>7} {:>9} {:>11} {:>10} {:>10}", "domain", "pages", "<300ch", "texts/page", "mean ch", "median ch");
    for (domain, (pages, short, texts, chars, mut all)) in by_domain {
        all.sort_unstable();
        let kept = (pages - short).max(1);
        println!("{domain:28} {pages:>7} {:>8.1}% {:>11.2} {:>10.0} {:>10}", 100.0 * short as f64 / pages as f64, texts as f64 / kept as f64, chars as f64 / kept as f64, all.get(all.len() / 2).copied().unwrap_or(0));
    }
    Ok(())
}
