use criterion::{
    BenchmarkGroup, BenchmarkId, Criterion, Throughput, criterion_group, criterion_main,
    measurement::WallTime,
};
use memchr_n::{Backend, MemchrN};
use std::cell::LazyCell;
use std::hint::black_box;
use std::ops::{Deref, RangeInclusive};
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
/// CodSpeed runs every benchmark under Valgrind, where the reference scans over Sherlock cost far
/// more than the measurement itself. `cargo test --benches` still runs the checks natively.
const VERIFY: bool = !cfg!(codspeed);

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

/// Registers a benchmark whose fixture is built only when the benchmark is selected to run.
///
/// CodSpeed launches the binary once per benchmark with an exact filter, so eager setup would
/// rebuild every group's fixtures for each of several hundred benchmarks.
fn bench_lazy<S, O>(
    group: &mut BenchmarkGroup<'_, WallTime>,
    id: BenchmarkId,
    setup: impl FnOnce() -> S,
    mut routine: impl FnMut(&S) -> O,
) {
    let state = LazyCell::new(setup);
    group.bench_function(id, |b| {
        let state = &*state;
        b.iter(|| routine(state))
    });
}

const CACHE_LINE: usize = 64;

/// A copy of a haystack whose first byte sits on a cache-line boundary.
///
/// CodSpeed's simulator measures one call on a cold cache and counts a load that straddles two
/// lines as a single miss. Wherever the allocator happened to place a haystack could otherwise
/// halve or double the simulated cost of the vector paths.
struct AlignedHaystack {
    storage: Vec<u8>,
    start: usize,
    len: usize,
}

impl AlignedHaystack {
    fn new(bytes: &[u8]) -> Self {
        let mut storage = vec![0; bytes.len() + CACHE_LINE - 1];
        let misalignment = storage.as_ptr() as usize % CACHE_LINE;
        let start = (CACHE_LINE - misalignment) % CACHE_LINE;
        storage[start..start + bytes.len()].copy_from_slice(bytes);
        Self {
            storage,
            start,
            len: bytes.len(),
        }
    }
}

impl Deref for AlignedHaystack {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &self.storage[self.start..self.start + self.len]
    }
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

    let mut group = c.benchmark_group("build");
    for &(name, case) in BUILD_CASES {
        group.bench_function(name, |b| b.iter(|| black_box(case).finder(Backend::Auto)));
    }
    group.finish();
}

fn bench_find_case(
    group: &mut BenchmarkGroup<'_, WallTime>,
    set: ByteSet,
    backend: Backend,
    haystack: impl Fn() -> Vec<u8> + Copy,
    label: &str,
    include_memchr: bool,
) {
    bench_lazy(
        group,
        BenchmarkId::new(OURS, label),
        || {
            let haystack = AlignedHaystack::new(&haystack());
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
    bench_lazy(
        group,
        BenchmarkId::new(THEIRS, label),
        || {
            let haystack = AlignedHaystack::new(&haystack());
            verify_needles(needles, set, &haystack, label);
            haystack
        },
        |haystack| black_box(needles).find(black_box(haystack)),
    );
}

fn bench_find(c: &mut Criterion) {
    let mut group = c.benchmark_group("find");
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
    group: &mut BenchmarkGroup<'_, WallTime>,
    set: ByteSet,
    len: usize,
    offset: Option<usize>,
    label: &str,
) {
    for (backend_name, backend) in [("auto", Backend::Auto), ("swar", Backend::Swar)] {
        let label = format!("{backend_name}/{label}");
        bench_lazy(
            group,
            BenchmarkId::new(OURS, &label),
            || {
                let haystack = AlignedHaystack::new(&reverse_haystack(set, len, offset));
                let finder = verified_finder(set, backend, &haystack, &label);
                (haystack, finder)
            },
            |(haystack, finder)| black_box(finder).rfind(black_box(haystack)),
        );
    }
    let Some(needles) = Needles::from_set(set) else {
        return;
    };
    bench_lazy(
        group,
        BenchmarkId::new(THEIRS, label),
        || {
            let haystack = AlignedHaystack::new(&reverse_haystack(set, len, offset));
            verify_needles(needles, set, &haystack, label);
            haystack
        },
        |haystack| black_box(needles).rfind(black_box(haystack)),
    );
}

fn bench_rfind(c: &mut Criterion) {
    let mut group = c.benchmark_group("rfind");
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

fn sherlock_finder(set: ByteSet, backend: Backend, label: &str) -> (AlignedHaystack, MemchrN) {
    let haystack = AlignedHaystack::new(SHERLOCK);
    let finder = verified_finder(set, backend, &haystack, label);
    (haystack, finder)
}

fn sherlock_needles(needles: Needles, set: ByteSet, label: &str) -> AlignedHaystack {
    let haystack = AlignedHaystack::new(SHERLOCK);
    verify_needles(needles, set, &haystack, label);
    haystack
}

fn bench_count(c: &mut Criterion) {
    let mut group = c.benchmark_group("count/sherlock");
    group.throughput(Throughput::Bytes(SHERLOCK.len() as u64));
    for &(name, set) in COUNT_CASES {
        bench_lazy(
            &mut group,
            BenchmarkId::new(OURS, name),
            || sherlock_finder(set, Backend::Auto, name),
            |(haystack, finder)| black_box(finder).iter(black_box(haystack)).count(),
        );
        let Some(needles) = Needles::from_set(set) else {
            continue;
        };
        bench_lazy(
            &mut group,
            BenchmarkId::new(THEIRS, name),
            || sherlock_needles(needles, set, name),
            |haystack| black_box(needles).count(black_box(haystack)),
        );
    }

    let set = ByteSet::List(HEX_LOWER);
    bench_lazy(
        &mut group,
        BenchmarkId::new(OURS, "hex-16/swar"),
        || sherlock_finder(set, Backend::Swar, "hex-16/swar"),
        |(haystack, finder)| black_box(finder).iter(black_box(haystack)).count(),
    );
    group.finish();
}

fn bench_iterate(c: &mut Criterion) {
    let mut group = c.benchmark_group("iterate/sherlock");
    group.throughput(Throughput::Bytes(SHERLOCK.len() as u64));
    for &(name, set) in ITERATE_CASES {
        bench_lazy(
            &mut group,
            BenchmarkId::new(OURS, name),
            || sherlock_finder(set, Backend::Auto, name),
            |(haystack, finder)| offset_sum(black_box(finder), black_box(haystack)),
        );
        let Some(needles) = Needles::from_set(set) else {
            continue;
        };
        bench_lazy(
            &mut group,
            BenchmarkId::new(THEIRS, name),
            || sherlock_needles(needles, set, name),
            |haystack| black_box(needles).offset_sum(black_box(haystack)),
        );
    }
    group.finish();
}

/// Bytes in the L1-resident buffer that short haystacks are sliced from.
const SHORT_BUFFER_BYTES: usize = 16 * 1024;
/// Short haystacks searched per benchmark iteration.
const SHORT_QUERIES: usize = 4096;

/// A small deterministic PRNG, so every run searches the same slices.
struct XorShift(u64);

impl XorShift {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// The AVX2 level, when it can be selected explicitly and the CPU has it.
fn avx2_backend() -> Option<Backend> {
    #[cfg(all(feature = "manual_level", target_arch = "x86_64"))]
    if let Some(avx2) = fearless_simd::Level::new().as_avx2() {
        return Some(Backend::Level(fearless_simd::Level::Avx2(avx2)));
    }
    None
}

/// A cache-line-aligned random buffer and the short slices of it one benchmark searches.
struct ShortFixture {
    buffer: AlignedHaystack,
    /// `(offset, len)` of each slice.
    queries: Vec<(usize, usize)>,
    finder: MemchrN,
}

impl ShortFixture {
    fn new(set: ByteSet, backend: Backend, lens: RangeInclusive<usize>, label: &str) -> Self {
        let mut rng = XorShift(0x2545_F491_4F6C_DD1D);
        let buffer: Vec<u8> = (0..SHORT_BUFFER_BYTES).map(|_| rng.next() as u8).collect();
        let buffer = AlignedHaystack::new(&buffer);
        let span = (lens.end() - lens.start() + 1) as u64;
        let queries: Vec<(usize, usize)> = (0..SHORT_QUERIES)
            .map(|_| {
                let len = lens.start() + (rng.next() % span) as usize;
                let offset = (rng.next() % (SHORT_BUFFER_BYTES - len) as u64) as usize;
                (offset, len)
            })
            .collect();
        let finder = set.finder(backend);
        if VERIFY {
            for &(offset, len) in &queries {
                verified_finder(set, backend, &buffer[offset..offset + len], label);
            }
        }
        Self {
            buffer,
            queries,
            finder,
        }
    }

    /// Sums `op` over every slice, standing in for a miss with the slice length.
    fn run(&self, op: impl Fn(&MemchrN, &[u8]) -> Option<usize>) -> usize {
        let finder = black_box(&self.finder);
        let mut acc = 0usize;
        for &(offset, len) in &self.queries {
            let haystack = black_box(&self.buffer[offset..offset + len]);
            acc = acc.wrapping_add(op(finder, haystack).unwrap_or(len));
        }
        acc
    }
}

/// Searches many sub-vector haystacks at random offsets of a random buffer.
///
/// Uniform lengths defeat the branch predictor on the size classes; fixed lengths show the
/// predictable cost of each class. Throughput is per haystack, so the reported time is per call.
fn bench_short(c: &mut Criterion) {
    // Random bytes match a one-byte set about once in 256 bytes, so most searches miss.
    let set = ByteSet::List(b"x");
    let backends = [
        ("auto", Some(Backend::Auto)),
        ("swar", Some(Backend::Swar)),
        ("avx2", avx2_backend()),
    ];

    let mut group = c.benchmark_group("short");
    group.throughput(Throughput::Elements(SHORT_QUERIES as u64));
    for (len_name, lens) in [
        ("len-01-15", 1..=15),
        ("len-03", 3..=3),
        ("len-05", 5..=5),
        ("len-07", 7..=7),
        ("len-12", 12..=12),
    ] {
        for (backend_name, backend) in backends {
            let Some(backend) = backend else {
                continue;
            };
            let label = format!("{backend_name}/{len_name}");
            let fixture = || ShortFixture::new(set, backend, lens.clone(), &label);
            bench_lazy(
                &mut group,
                BenchmarkId::new("find", &label),
                fixture,
                |fixture| fixture.run(|finder, haystack| finder.find(haystack)),
            );
            bench_lazy(
                &mut group,
                BenchmarkId::new("rfind", &label),
                fixture,
                |fixture| fixture.run(|finder, haystack| finder.rfind(haystack)),
            );
            bench_lazy(
                &mut group,
                BenchmarkId::new("count", &label),
                fixture,
                |fixture| fixture.run(|finder, haystack| Some(finder.iter(haystack).count())),
            );
        }
    }
    group.finish();
}

criterion_group! {
    name = benches;
    config = Criterion::default()
        .sample_size(20)
        .warm_up_time(Duration::from_secs(1))
        .measurement_time(Duration::from_secs(2));
    targets = bench_build, bench_find, bench_rfind, bench_count, bench_iterate, bench_short
}
criterion_main!(benches);
