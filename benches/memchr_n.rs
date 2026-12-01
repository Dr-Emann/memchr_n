use criterion::{
    BenchmarkGroup, BenchmarkId, Criterion, Throughput, criterion_group, criterion_main,
    measurement::WallTime,
};
use memchr_n::{Backend, MemchrN};
use std::cell::{LazyCell, RefCell};
use std::collections::BTreeSet;
use std::hint::black_box;
use std::time::Duration;

const SHERLOCK: &[u8] = include_bytes!("haystacks/sherlock/huge.txt");
const ALNUM: &[u8] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
const HEX_LOWER: &[u8] = b"0123456789abcdef";
// Nine diagonal entries require more than SmallSet's eight nibble groups.
const BITSET_DIAGONAL: &[u8] = &[0x77, 0x88, 0x99, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF];
const OURS: &str = "memchr_n";
const THEIRS: &str = "memchr";

#[derive(Copy, Clone)]
enum ByteSet {
    List(&'static [u8]),
    Range(u8, u8),
    NotByte(u8),
}

impl ByteSet {
    fn finder(self, backend: Backend) -> MemchrN {
        match self {
            ByteSet::List(bytes) => MemchrN::new_with_backend(bytes, backend),
            ByteSet::NotByte(byte) => MemchrN::from_not_byte_with_backend(byte, backend),
            ByteSet::Range(start, end) => MemchrN::from_range_with_backend(start..=end, backend),
        }
    }

    fn contains(self, byte: u8) -> bool {
        match self {
            ByteSet::List(bytes) => bytes.contains(&byte),
            ByteSet::NotByte(excluded) => byte != excluded,
            ByteSet::Range(start, end) => start <= byte && byte <= end,
        }
    }
}

#[derive(Copy, Clone)]
enum Needles {
    One(u8),
    Two(u8, u8),
    Three(u8, u8, u8),
}

impl Needles {
    fn from_set(set: ByteSet) -> Option<Self> {
        let ByteSet::List(bytes) = set else {
            return None;
        };
        match *bytes {
            [a] => Some(Self::One(a)),
            [a, b] => Some(Self::Two(a, b)),
            [a, b, c] => Some(Self::Three(a, b, c)),
            _ => None,
        }
    }

    fn find(self, haystack: &[u8]) -> Option<usize> {
        match self {
            Self::One(a) => memchr::memchr(a, haystack),
            Self::Two(a, b) => memchr::memchr2(a, b, haystack),
            Self::Three(a, b, c) => memchr::memchr3(a, b, c, haystack),
        }
    }

    fn rfind(self, haystack: &[u8]) -> Option<usize> {
        match self {
            Self::One(a) => memchr::memrchr(a, haystack),
            Self::Two(a, b) => memchr::memrchr2(a, b, haystack),
            Self::Three(a, b, c) => memchr::memrchr3(a, b, c, haystack),
        }
    }

    fn count(self, haystack: &[u8]) -> usize {
        match self {
            Self::One(a) => memchr::memchr_iter(a, haystack).count(),
            Self::Two(a, b) => memchr::memchr2_iter(a, b, haystack).count(),
            Self::Three(a, b, c) => memchr::memchr3_iter(a, b, c, haystack).count(),
        }
    }

    fn offset_sum(self, haystack: &[u8]) -> usize {
        let mut sum = 0usize;
        match self {
            Self::One(a) => {
                for offset in memchr::memchr_iter(a, haystack) {
                    sum = sum.wrapping_add(offset);
                }
            }
            Self::Two(a, b) => {
                for offset in memchr::memchr2_iter(a, b, haystack) {
                    sum = sum.wrapping_add(offset);
                }
            }
            Self::Three(a, b, c) => {
                for offset in memchr::memchr3_iter(a, b, c, haystack) {
                    sum = sum.wrapping_add(offset);
                }
            }
        }
        sum
    }
}

const BUILD_CASES: &[(&str, ByteSet)] = &[
    ("empty", ByteSet::List(b"")),
    ("one-byte", ByteSet::List(b"z")),
    ("not-byte", ByteSet::NotByte(b' ')),
    ("three-bytes", ByteSet::List(b"zRJ")),
    ("one-range", ByteSet::Range(b'0', b'9')),
    ("small-set", ByteSet::List(b"aeiouAEI")),
    ("fixed-nibble", ByteSet::List(b"abcdefghjl")),
    ("hex-16", ByteSet::List(HEX_LOWER)),
    ("alnum-62", ByteSet::List(ALNUM)),
    ("bitset-diagonal-9", ByteSet::List(BITSET_DIAGONAL)),
];

const COUNT_CASES: &[(&str, ByteSet)] = &[
    ("rare-one", ByteSet::List(b"z")),
    ("not-byte", ByteSet::NotByte(b' ')),
    ("common-one", ByteSet::List(b"a")),
    ("rare-two", ByteSet::List(b"zR")),
    ("common-three", ByteSet::List(b"ato")),
    ("one-range", ByteSet::Range(b'0', b'9')),
    ("small-set", ByteSet::List(b"aeiouAEI")),
    ("fixed-nibble", ByteSet::List(b"abcdefghjl")),
    ("hex-16", ByteSet::List(HEX_LOWER)),
    ("alnum-62", ByteSet::List(ALNUM)),
    ("bitset-diagonal-9", ByteSet::List(BITSET_DIAGONAL)),
];

const ITERATE_CASES: &[(&str, ByteSet)] = &[
    ("rare-one", ByteSet::List(b"z")),
    ("not-byte", ByteSet::NotByte(b' ')),
    ("common-one", ByteSet::List(b"a")),
    ("common-three", ByteSet::List(b"ato")),
    ("hex-16", ByteSet::List(HEX_LOWER)),
    ("bitset-diagonal-9", ByteSet::List(BITSET_DIAGONAL)),
];

fn expected_count(set: ByteSet, haystack: &[u8]) -> usize {
    let mut count = 0;
    for &byte in haystack {
        if set.contains(byte) {
            count += 1;
        }
    }
    count
}

fn expected_find(set: ByteSet, haystack: &[u8]) -> Option<usize> {
    for (offset, &byte) in haystack.iter().enumerate() {
        if set.contains(byte) {
            return Some(offset);
        }
    }
    None
}

fn expected_rfind(set: ByteSet, haystack: &[u8]) -> Option<usize> {
    let mut last = None;
    for (offset, &byte) in haystack.iter().enumerate() {
        if set.contains(byte) {
            last = Some(offset);
        }
    }
    last
}

fn expected_offset_sum(set: ByteSet, haystack: &[u8]) -> usize {
    let mut sum = 0usize;
    for (offset, &byte) in haystack.iter().enumerate() {
        if set.contains(byte) {
            sum = sum.wrapping_add(offset);
        }
    }
    sum
}

fn offset_sum(finder: &MemchrN, haystack: &[u8]) -> usize {
    let mut sum = 0usize;
    for offset in finder.iter(haystack) {
        sum = sum.wrapping_add(offset);
    }
    sum
}

/// Whether to check each benchmark's results against the scalar reference before measuring it.
///
/// Skipped in CodSpeed builds (`cargo-codspeed` sets `--cfg codspeed_build` in every mode), where
/// the reference scans over Sherlock can cost more than the measurement itself. CI still runs the
/// checks natively with `cargo test --bench memchr_n`.
const VERIFY: bool = !cfg!(codspeed_build);

fn verified_finder(set: ByteSet, backend: Backend, haystack: &[u8], label: &str) -> MemchrN {
    let finder = set.finder(backend);
    if !VERIFY {
        return finder;
    }
    assert_eq!(
        finder.find(haystack),
        expected_find(set, haystack),
        "first-match mismatch for {label}"
    );
    assert_eq!(
        finder.rfind(haystack),
        expected_rfind(set, haystack),
        "last-match mismatch for {label}"
    );
    assert_eq!(
        finder.iter(haystack).count(),
        expected_count(set, haystack),
        "count mismatch for {label}"
    );
    assert_eq!(
        offset_sum(&finder, haystack),
        expected_offset_sum(set, haystack),
        "offset mismatch for {label}"
    );
    finder
}

fn verify_needles(needles: Needles, set: ByteSet, haystack: &[u8], label: &str) {
    if !VERIFY {
        return;
    }
    assert_eq!(
        needles.find(haystack),
        expected_find(set, haystack),
        "memchr first-match mismatch for {label}"
    );
    assert_eq!(
        needles.rfind(haystack),
        expected_rfind(set, haystack),
        "memchr last-match mismatch for {label}"
    );
    assert_eq!(
        needles.count(haystack),
        expected_count(set, haystack),
        "memchr count mismatch for {label}"
    );
    assert_eq!(
        needles.offset_sum(haystack),
        expected_offset_sum(set, haystack),
        "memchr offset mismatch for {label}"
    );
}

/// The benchmarks CodSpeed measures, as `group/function[/parameter]` IDs.
///
/// Local `cargo bench` runs the full matrix below for tuning; CodSpeed only tracks this subset for
/// regressions. It covers each kernel once, at a short and a long length, plus a few `memchr`
/// controls: if a control moves along with our numbers, the runner changed, not the code.
const CODSPEED_BENCHES: &[&str] = &[
    "build/one-byte",
    "build/small-set",
    "build/bitset-diagonal-9",
    "find/memchr_n/one-byte/hit-064",
    "find/memchr_n/one-byte/miss-128",
    "find/memchr_n/one-byte/miss-65536",
    "find/memchr/one-byte/miss-65536",
    "find/memchr_n/not-byte/miss-65536",
    "find/memchr_n/hex-16/miss-65536",
    "find/memchr_n/bitset-diagonal-9/miss-65536",
    "find/memchr_n/swar/miss-008",
    "rfind/memchr_n/auto/one-byte/miss-065",
    "rfind/memchr_n/auto/one-byte/miss-4096",
    "rfind/memchr_n/swar/one-byte/miss-4096",
    "rfind/memchr/one-byte/miss-4096",
    "rfind/memchr_n/auto/hex-16/miss-4096",
    "rfind/memchr_n/auto/bitset-diagonal-9/miss-4096",
    "count/sherlock/memchr_n/rare-one",
    "count/sherlock/memchr/rare-one",
    "count/sherlock/memchr_n/common-three",
    "count/sherlock/memchr_n/not-byte",
    "count/sherlock/memchr_n/one-range",
    "count/sherlock/memchr_n/small-set",
    "count/sherlock/memchr_n/fixed-nibble",
    "count/sherlock/memchr_n/hex-16",
    "count/sherlock/memchr_n/hex-16/swar",
    "count/sherlock/memchr_n/alnum-62",
    "count/sherlock/memchr_n/bitset-diagonal-9",
    "iterate/sherlock/memchr_n/common-one",
    "iterate/sherlock/memchr/common-one",
    "iterate/sherlock/memchr_n/hex-16",
];

thread_local! {
    /// Every benchmark ID registered, so `check_codspeed_subset` can catch stale allowlist entries.
    static REGISTERED: RefCell<BTreeSet<String>> = const { RefCell::new(BTreeSet::new()) };
}

/// A benchmark group that knows its name, so benchmarks can be matched against `CODSPEED_BENCHES`.
struct Group<'a> {
    name: &'static str,
    inner: BenchmarkGroup<'a, WallTime>,
}

impl<'a> Group<'a> {
    fn new(c: &'a mut Criterion, name: &'static str) -> Self {
        Self {
            name,
            inner: c.benchmark_group(name),
        }
    }

    fn throughput(&mut self, throughput: Throughput) {
        self.inner.throughput(throughput);
    }

    /// Registers a benchmark whose fixture is built only when the benchmark is selected to run.
    ///
    /// CodSpeed's simulation mode launches the binary once per benchmark with an exact filter, so
    /// eager setup would rebuild every group's fixtures for each benchmark. Under CodSpeed, benchmarks missing from
    /// `CODSPEED_BENCHES` are not registered at all.
    fn bench_lazy<S, O>(
        &mut self,
        function: &str,
        parameter: Option<&str>,
        setup: impl FnOnce() -> S,
        mut routine: impl FnMut(&S) -> O,
    ) {
        let id = match parameter {
            Some(parameter) => format!("{}/{function}/{parameter}", self.name),
            None => format!("{}/{function}", self.name),
        };
        if cfg!(codspeed_build) && !CODSPEED_BENCHES.contains(&id.as_str()) {
            return;
        }
        REGISTERED.with_borrow_mut(|registered| registered.insert(id));

        let state = LazyCell::new(setup);
        let routine = |b: &mut criterion::Bencher<'_>| {
            let state = &*state;
            b.iter(|| routine(state))
        };
        match parameter {
            Some(parameter) => self
                .inner
                .bench_function(BenchmarkId::new(function, parameter), routine),
            None => self.inner.bench_function(function, routine),
        };
    }

    fn finish(self) {
        self.inner.finish();
    }
}

/// Fails the run if `CODSPEED_BENCHES` names a benchmark that no longer exists.
fn check_codspeed_subset(_: &mut Criterion) {
    if cfg!(codspeed_build) {
        return;
    }
    REGISTERED.with_borrow(|registered| {
        let stale: Vec<_> = CODSPEED_BENCHES
            .iter()
            .filter(|id| !registered.contains(**id))
            .collect();
        assert!(
            stale.is_empty(),
            "CODSPEED_BENCHES names unknown benchmarks: {stale:?}"
        );
    });
}

fn planted_haystack(set: ByteSet, offset: Option<usize>) -> [u8; 128] {
    let mut haystack = [b'.'; 128];
    let Some(offset) = offset else {
        return haystack;
    };
    let byte = match set {
        ByteSet::List(bytes) => bytes[0],
        ByteSet::NotByte(byte) => byte.wrapping_add(1),
        ByteSet::Range(start, _) => start,
    };
    haystack[offset] = byte;
    haystack
}

fn bench_build(c: &mut Criterion) {
    if VERIFY {
        let finder = MemchrN::new(BITSET_DIAGONAL);
        let debug = format!("{finder:?}");
        assert!(debug.contains("BitsetLookup"), "bitset-diagonal-9: {debug}");
        eprintln!("bitset-diagonal-9: {debug}");
    }

    let mut group = Group::new(c, "build");
    for &(name, case) in BUILD_CASES {
        group.bench_lazy(
            name,
            None,
            || (),
            |()| black_box(case).finder(Backend::Auto),
        );
    }
    group.finish();
}

fn bench_find_case(
    group: &mut Group<'_>,
    set: ByteSet,
    backend: Backend,
    haystack: impl Fn() -> Vec<u8> + Copy,
    label: &str,
    include_memchr: bool,
) {
    group.bench_lazy(
        OURS,
        Some(label),
        || {
            let haystack = haystack();
            let finder = verified_finder(set, backend, &haystack, label);
            (haystack, finder)
        },
        |(haystack, finder)| black_box(finder).find(black_box(haystack)),
    );
    if !include_memchr {
        return;
    }
    let Some(needles) = Needles::from_set(set) else {
        return;
    };
    group.bench_lazy(
        THEIRS,
        Some(label),
        || {
            let haystack = haystack();
            verify_needles(needles, set, &haystack, label);
            haystack
        },
        |haystack| black_box(needles).find(black_box(haystack)),
    );
}

fn bench_find(c: &mut Criterion) {
    let mut group = Group::new(c, "find");
    let one_byte = ByteSet::List(b"x");
    for (name, offset) in [
        ("hit-000", Some(0usize)),
        ("hit-015", Some(15)),
        ("hit-016", Some(16)),
        ("hit-063", Some(63)),
        ("hit-064", Some(64)),
        ("hit-127", Some(127)),
        ("miss-128", None),
    ] {
        let label = format!("one-byte/{name}");
        let haystack = || planted_haystack(one_byte, offset).to_vec();
        bench_find_case(&mut group, one_byte, Backend::Auto, haystack, &label, true);
    }

    let bitset = ByteSet::List(BITSET_DIAGONAL);
    for (set_name, set) in [
        ("hex-16", ByteSet::List(HEX_LOWER)),
        ("bitset-diagonal-9", bitset),
    ] {
        for (name, offset) in [
            ("hit-000", Some(0usize)),
            ("hit-064", Some(64)),
            ("miss-128", None),
        ] {
            let label = format!("{set_name}/{name}");
            let haystack = || planted_haystack(set, offset).to_vec();
            bench_find_case(&mut group, set, Backend::Auto, haystack, &label, false);
        }
    }

    for (name, set) in [
        ("one-byte", one_byte),
        ("hex-16", ByteSet::List(HEX_LOWER)),
        ("bitset-diagonal-9", bitset),
        ("not-byte", ByteSet::NotByte(b'.')),
    ] {
        for len in [4096, 65536] {
            let label = format!("{name}/miss-{len}");
            let haystack = || vec![b'.'; len];
            bench_find_case(&mut group, set, Backend::Auto, haystack, &label, true);
        }
    }

    for len in [7usize, 8, 9] {
        let label = format!("swar/miss-{len:03}");
        let haystack = || SHERLOCK[..len].to_vec();
        let set = ByteSet::List(b"<");
        bench_find_case(&mut group, set, Backend::Swar, haystack, &label, false);
    }
    group.finish();
}

fn reverse_haystack(set: ByteSet, len: usize, offset: Option<usize>) -> Vec<u8> {
    let mut filler = None;
    let mut needle = None;
    for byte in 0..=u8::MAX {
        if set.contains(byte) {
            needle = Some(byte);
        } else {
            filler = Some(byte);
        }
    }
    let mut haystack = vec![filler.expect("reverse benchmark set must permit misses"); len];
    if let Some(offset) = offset {
        haystack[offset] = needle.expect("reverse benchmark set must permit hits");
    }
    if VERIFY {
        assert_eq!(expected_rfind(set, &haystack), offset);
    }
    haystack
}

fn bench_rfind_case(
    group: &mut Group<'_>,
    set: ByteSet,
    len: usize,
    offset: Option<usize>,
    label: &str,
) {
    for (backend_name, backend) in [("auto", Backend::Auto), ("swar", Backend::Swar)] {
        let label = format!("{backend_name}/{label}");
        group.bench_lazy(
            OURS,
            Some(&label),
            || {
                let haystack = reverse_haystack(set, len, offset);
                let finder = verified_finder(set, backend, &haystack, &label);
                (haystack, finder)
            },
            |(haystack, finder)| black_box(finder).rfind(black_box(haystack)),
        );
    }
    let Some(needles) = Needles::from_set(set) else {
        return;
    };
    group.bench_lazy(
        THEIRS,
        Some(label),
        || {
            let haystack = reverse_haystack(set, len, offset);
            verify_needles(needles, set, &haystack, label);
            haystack
        },
        |haystack| black_box(needles).rfind(black_box(haystack)),
    );
}

fn bench_rfind(c: &mut Criterion) {
    let mut group = Group::new(c, "rfind");
    let one_byte = ByteSet::List(b"x");
    for len in [0usize, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65] {
        for (name, offset) in [
            ("miss", None),
            ("hit-start", Some(0)),
            ("hit-end", len.checked_sub(1)),
        ] {
            if len == 0 && name != "miss" {
                continue;
            }
            let label = format!("one-byte/{name}-{len:03}");
            bench_rfind_case(&mut group, one_byte, len, offset, &label);
        }
    }

    for (set_name, set) in [
        ("one-byte", one_byte),
        ("two-bytes", ByteSet::List(b"xy")),
        ("three-bytes", ByteSet::List(b"xyz")),
        ("not-byte", ByteSet::NotByte(b'.')),
        ("one-range", ByteSet::Range(b'0', b'9')),
        ("small-set", ByteSet::List(b"aeiouAEI")),
        ("fixed-nibble", ByteSet::List(b"abcdefghjl")),
        ("hex-16", ByteSet::List(HEX_LOWER)),
        ("alnum-62", ByteSet::List(ALNUM)),
        ("bitset-diagonal-9", ByteSet::List(BITSET_DIAGONAL)),
    ] {
        for len in [128, 4096, 65536] {
            for (name, offset) in [
                ("miss", None),
                ("hit-start", Some(1)),
                ("hit-end", Some(len - 2)),
            ] {
                let label = format!("{set_name}/{name}-{len:03}");
                bench_rfind_case(&mut group, set, len, offset, &label);
            }
        }
    }
    group.finish();
}

fn bench_count(c: &mut Criterion) {
    let mut group = Group::new(c, "count/sherlock");
    group.throughput(Throughput::Bytes(SHERLOCK.len() as u64));
    for &(name, set) in COUNT_CASES {
        group.bench_lazy(
            OURS,
            Some(name),
            || verified_finder(set, Backend::Auto, SHERLOCK, name),
            |finder| black_box(finder).iter(black_box(SHERLOCK)).count(),
        );
        let Some(needles) = Needles::from_set(set) else {
            continue;
        };
        group.bench_lazy(
            THEIRS,
            Some(name),
            || verify_needles(needles, set, SHERLOCK, name),
            |()| black_box(needles).count(black_box(SHERLOCK)),
        );
    }

    let set = ByteSet::List(HEX_LOWER);
    group.bench_lazy(
        OURS,
        Some("hex-16/swar"),
        || verified_finder(set, Backend::Swar, SHERLOCK, "hex-16/swar"),
        |finder| black_box(finder).iter(black_box(SHERLOCK)).count(),
    );
    group.finish();
}

fn bench_iterate(c: &mut Criterion) {
    let mut group = Group::new(c, "iterate/sherlock");
    group.throughput(Throughput::Bytes(SHERLOCK.len() as u64));
    for &(name, set) in ITERATE_CASES {
        group.bench_lazy(
            OURS,
            Some(name),
            || verified_finder(set, Backend::Auto, SHERLOCK, name),
            |finder| offset_sum(black_box(finder), black_box(SHERLOCK)),
        );
        let Some(needles) = Needles::from_set(set) else {
            continue;
        };
        group.bench_lazy(
            THEIRS,
            Some(name),
            || verify_needles(needles, set, SHERLOCK, name),
            |()| black_box(needles).offset_sum(black_box(SHERLOCK)),
        );
    }
    group.finish();
}

criterion_group! {
    name = benches;
    config = Criterion::default()
        .sample_size(20)
        .warm_up_time(Duration::from_secs(1))
        .measurement_time(Duration::from_secs(2));
    targets = bench_build, bench_find, bench_rfind, bench_count, bench_iterate, check_codspeed_subset
}
criterion_main!(benches);
