#![deny(clippy::inline_always)]

//! Searches eight bytes at a time for [`crate::Backend::Swar`] and SIMD fallback levels.

pub(crate) mod kernels;

use crate::search::{KernelStorage, ScanOps, StoredKernel};
use crate::{IterState, MatchedBitset};

const WORD_BYTES: usize = 8;

const HIGH: u64 = splat(1 << 7);

#[inline]
const fn splat(byte: u8) -> u64 {
    u64::from_ne_bytes([byte; WORD_BYTES])
}

/// Sets bit 7 of every nonzero byte.
///
/// `(b & 0x7f) + 0x7f` carries into bit 7 exactly when the low seven bits are non-zero
/// and cannot carry out of the byte, so OR-ing `b` back in covers `0x80` as well.
#[inline]
const fn nonzero_bytes(word: u64) -> u64 {
    ((word & !HIGH) + !HIGH) | word
}

/// Gathers bit 7 of each byte into the low byte.
///
/// The multiplier maps bit `8i + 7` to bit `56 + i`; other products fall outside the result.
#[inline]
const fn movemask(marks: u64) -> u64 {
    marks.wrapping_mul(0x0002_0408_1020_4081) >> 56
}

/// Tests [`WORD_BYTES`] bytes at a time and marks matches in each byte's high bit.
pub(crate) trait Kernel: StoredKernel {
    /// Marks each matching byte of `word` with `0x80` and each nonmatching byte with zero.
    fn matches(&self, word: u64) -> u64;

    /// Whether the byte set holds `byte`.
    fn matches_byte(&self, byte: u8) -> bool;
}

#[inline]
fn next_match_batch<K: Kernel>(state: &mut IterState<'_>, kernel: &K) -> MatchedBitset {
    let (haystack, mut offset) = (state.haystack, state.scan_offset);
    // SAFETY: `state.scan_offset` never exceeds the haystack length.
    let unscanned = unsafe { haystack.get_unchecked(offset..) };
    let (words, tail) = unscanned.as_chunks::<WORD_BYTES>();
    let (pairs, words) = words.as_chunks::<2>();

    for [first_word, second_word] in pairs {
        let first_match = kernel.matches(u64::from_le_bytes(*first_word));
        let second_match = kernel.matches(u64::from_le_bytes(*second_word));
        if (first_match | second_match) != 0 {
            state.match_base = offset;
            state.scan_offset = offset + 2 * WORD_BYTES;
            return MatchedBitset::from(
                movemask(first_match) | movemask(second_match) << WORD_BYTES,
            );
        }
        offset += 2 * WORD_BYTES;
    }
    for word in words {
        let marks = kernel.matches(u64::from_le_bytes(*word));
        if marks != 0 {
            state.match_base = offset;
            state.scan_offset = offset + WORD_BYTES;
            return MatchedBitset::from(movemask(marks));
        }
        offset += WORD_BYTES;
    }

    state.match_base = haystack.len() - tail.len();
    state.scan_offset = haystack.len();
    if tail.is_empty() {
        0
    } else {
        tail_bits(kernel, haystack, tail).into()
    }
}

/// Returns the offset of the first matching byte of `haystack`.
///
/// Uses the first marked byte directly instead of building a full [`movemask`].
#[inline]
fn first_match<K: Kernel>(haystack: &[u8], kernel: &K) -> Option<usize> {
    #[inline]
    fn first_lane(marks: u64) -> usize {
        debug_assert!(marks != 0);
        marks.trailing_zeros() as usize / 8
    }

    // Byte-wise probing is faster than staging for fewer than eight bytes.
    if haystack.len() < WORD_BYTES {
        return haystack.iter().position(|&byte| kernel.matches_byte(byte));
    }

    let (words, tail) = haystack.as_chunks::<WORD_BYTES>();
    let (pairs, words) = words.as_chunks::<2>();

    let mut offset = 0;
    for [first_word, second_word] in pairs {
        let first_match = kernel.matches(u64::from_le_bytes(*first_word));
        let second_match = kernel.matches(u64::from_le_bytes(*second_word));
        if (first_match | second_match) != 0 {
            return Some(if first_match != 0 {
                offset + first_lane(first_match)
            } else {
                offset + WORD_BYTES + first_lane(second_match)
            });
        }
        offset += 2 * WORD_BYTES;
    }
    for word in words {
        let marks = kernel.matches(u64::from_le_bytes(*word));
        if marks != 0 {
            return Some(offset + first_lane(marks));
        }
        offset += WORD_BYTES;
    }

    if tail.is_empty() {
        return None;
    }
    let bits = tail_bits(kernel, haystack, tail);
    (bits != 0).then(|| haystack.len() - tail.len() + bits.trailing_zeros() as usize)
}

#[inline]
fn last_match<K: Kernel>(haystack: &[u8], kernel: &K) -> Option<usize> {
    #[inline]
    fn last_lane(marks: u64) -> usize {
        debug_assert!(marks != 0);
        (63 - marks.leading_zeros() as usize) / 8
    }

    if haystack.len() < WORD_BYTES {
        for (offset, &byte) in haystack.iter().enumerate().rev() {
            if kernel.matches_byte(byte) {
                return Some(offset);
            }
        }
        return None;
    }

    let (prefix, words) = haystack.as_rchunks::<WORD_BYTES>();
    let (word, pairs) = words.as_rchunks::<2>();
    let mut end = haystack.len();
    for [left, right] in pairs.iter().rev() {
        let left = kernel.matches(u64::from_le_bytes(*left));
        let right = kernel.matches(u64::from_le_bytes(*right));
        end -= 2 * WORD_BYTES;
        if (left | right) != 0 {
            return Some(if right != 0 {
                end + WORD_BYTES + last_lane(right)
            } else {
                end + last_lane(left)
            });
        }
    }
    for word in word {
        let marks = kernel.matches(u64::from_le_bytes(*word));
        end -= WORD_BYTES;
        if marks != 0 {
            return Some(end + last_lane(marks));
        }
    }
    if prefix.is_empty() {
        return None;
    }
    let word = haystack.first_chunk::<WORD_BYTES>().unwrap();
    let marks = kernel.matches(u64::from_le_bytes(*word));
    let marks = marks & (u64::MAX >> ((WORD_BYTES - prefix.len()) * 8));
    (marks != 0).then(|| last_lane(marks))
}

#[inline]
fn count_all<K: Kernel>(haystack: &[u8], kernel: &K) -> usize {
    // Drain after 255 words to prevent byte-lane overflow.
    const CHUNKS_PER_ACCUMULATOR: usize = u8::MAX as usize;

    let (words, tail) = haystack.as_chunks::<WORD_BYTES>();

    let mut total = 0;
    for batch in words.chunks(CHUNKS_PER_ACCUMULATOR) {
        let mut counts = 0u64;

        for word in batch {
            let marks = kernel.matches(u64::from_le_bytes(*word)) >> 7;
            counts += marks;
        }

        for byte in counts.to_ne_bytes() {
            total += usize::from(byte);
        }
    }
    if !tail.is_empty() {
        total += short_tail_bits(kernel, tail).count_ones() as usize;
    }
    total
}

/// Returns match bits for the final partial word in `haystack`.
///
/// Re-reads the last full word when possible; shorter haystacks are staged.
#[inline]
fn tail_bits<K: Kernel>(kernel: &K, haystack: &[u8], tail: &[u8]) -> u64 {
    debug_assert!(!tail.is_empty() && tail.len() < WORD_BYTES);
    if let Some(word) = haystack.last_chunk::<WORD_BYTES>() {
        let matched = kernel.matches(u64::from_le_bytes(*word));
        movemask(matched) >> (WORD_BYTES - tail.len())
    } else {
        short_tail_bits(kernel, tail)
    }
}

/// Returns match bits for a haystack shorter than [`WORD_BYTES`], bit `i` for `haystack[i]`.
///
/// Each loaded piece is shifted to its own lane before the kernel runs; overlapping bytes are
/// ORed with identical copies of themselves, so lanes `0..len` hold exactly the haystack. The
/// kernels mark each lane from that lane alone, so only the zero padding above `len` needs
/// masking.
#[inline]
fn short_tail_bits<K: Kernel>(kernel: &K, haystack: &[u8]) -> u64 {
    let h = haystack;
    let len = h.len();
    debug_assert!(!h.is_empty() && len < WORD_BYTES);

    let word = match len {
        4.. => {
            let a = u32::from_le_bytes(*h.first_chunk::<4>().unwrap());
            let b = u32::from_le_bytes(*h.last_chunk::<4>().unwrap());
            // `b` lands on lanes `len - 4..len`, overlapping `a` with identical bytes.
            u64::from(a) | u64::from(b) << (8 * (len - 4))
        }
        // Bytes `0`, `len / 2` and `len - 1` cover every byte of one to three, each on its own lane.
        _ => {
            let (mid, last) = (len / 2, len - 1);
            u64::from(h[0]) | u64::from(h[mid]) << (8 * mid) | u64::from(h[last]) << (8 * last)
        }
    };
    // Padding lanes hold zero, which matches some sets (a zero needle, negated kernels).
    movemask(kernel.matches(word)) & !(u64::MAX << len)
}

/// The [`ScanOps`] whose entry points run `K`.
pub(crate) fn scan_ops<K: Kernel>() -> &'static ScanOps {
    unsafe fn next_match_batch<K: Kernel>(
        kernel_storage: &KernelStorage,
        state: &mut IterState<'_>,
    ) -> MatchedBitset {
        // SAFETY: `MemchrN` pairs `K` with its live `KernelStorage` field.
        let kernel = unsafe { kernel_storage.get_unchecked::<K>() };
        self::next_match_batch(state, kernel)
    }

    unsafe fn count_all<K: Kernel>(kernel_storage: &KernelStorage, haystack: &[u8]) -> usize {
        // SAFETY: `MemchrN` pairs `K` with its live `KernelStorage` field.
        let kernel = unsafe { kernel_storage.get_unchecked::<K>() };
        self::count_all(haystack, kernel)
    }

    unsafe fn first_match<K: Kernel>(
        kernel_storage: &KernelStorage,
        haystack: &[u8],
    ) -> Option<usize> {
        // SAFETY: `MemchrN` pairs `K` with its live `KernelStorage` field.
        let kernel = unsafe { kernel_storage.get_unchecked::<K>() };
        self::first_match(haystack, kernel)
    }

    unsafe fn last_match<K: Kernel>(
        kernel_storage: &KernelStorage,
        haystack: &[u8],
    ) -> Option<usize> {
        // SAFETY: `MemchrN` pairs `K` with its live `KernelStorage` field.
        let kernel = unsafe { kernel_storage.get_unchecked::<K>() };
        self::last_match(haystack, kernel)
    }

    &const {
        // SAFETY: all entry points use `K`; word scans and masked tails preserve the scan contracts.
        unsafe {
            ScanOps::new(
                next_match_batch::<K>,
                count_all::<K>,
                first_match::<K>,
                last_match::<K>,
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn movemask_gathers_high_bits() {
        for expected in 0..256u64 {
            let mut marks = 0;
            for i in 0..WORD_BYTES {
                marks |= ((expected >> i) & 1) << (i * 8 + 7);
            }
            assert_eq!(movemask(marks), expected, "marks {marks:#018x}");
        }
    }

    /// Small deterministic PRNG for subset sampling.
    struct XorShift(u64);

    impl XorShift {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    fn check_kernel<K: Kernel>(kernel: &K, name: &str) {
        let (mut hits, mut misses) = (Vec::new(), Vec::new());
        for byte in 0..=u8::MAX {
            if kernel.matches_byte(byte) {
                hits.push(byte);
            } else {
                misses.push(byte);
            }
        }
        let mut rng = XorShift(0x9E37_79B9_7F4A_7C15);
        let mut buffer = [0u8; 3 * WORD_BYTES];
        for len in 1..WORD_BYTES {
            // Every subset of `len` bytes, each with several hit and miss bytes, at several
            // offsets inside a buffer whose surrounding bytes alternate between the classes.
            for pattern in 0..1u64 << len {
                for _ in 0..8 {
                    let fill = rng.next() as u8;
                    let start = (rng.next() % (2 * WORD_BYTES) as u64) as usize;
                    buffer.fill(fill);
                    for (i, byte) in buffer[start..start + len].iter_mut().enumerate() {
                        let class = if pattern >> i & 1 == 1 {
                            &hits
                        } else {
                            &misses
                        };
                        *byte = match class.len() {
                            0 => fill,
                            n => class[rng.next() as usize % n],
                        };
                    }
                    let haystack = &buffer[start..start + len];
                    let mut expected = 0;
                    for (i, &byte) in haystack.iter().enumerate() {
                        expected |= u64::from(kernel.matches_byte(byte)) << i;
                    }
                    assert_eq!(
                        short_tail_bits(kernel, haystack),
                        expected,
                        "{name}: {haystack:02x?}"
                    );
                    assert_eq!(
                        tail_bits(kernel, haystack, haystack),
                        expected,
                        "{name} tail_bits: {haystack:02x?}"
                    );
                    assert_eq!(
                        count_all(haystack, kernel),
                        expected.count_ones() as usize,
                        "{name} count: {haystack:02x?}"
                    );
                }
            }
            // Edge bytes, including all-zero haystacks next to the zero padding.
            for byte in [0, 1, 0x7F, 0x80, u8::MAX] {
                let haystack = vec![byte; len];
                let expected = if kernel.matches_byte(byte) {
                    !(u64::MAX << len)
                } else {
                    0
                };
                assert_eq!(
                    short_tail_bits(kernel, &haystack),
                    expected,
                    "{name}: {haystack:02x?}"
                );
            }
        }
    }

    #[test]
    fn short_tail_bits_match_scalar_reference_for_every_kernel() {
        use crate::bitset::{ByteRange, ByteSet};
        use crate::search::BitsetLookup;

        for needle in [0, 1, b'x', 0x7F, 0x80, u8::MAX] {
            let other = needle ^ 0x55;
            check_kernel(&kernels::AnyOf::new([needle]), "AnyOf<1>");
            check_kernel(&kernels::AnyOf::new([needle, other]), "AnyOf<2>");
            check_kernel(&kernels::AnyOf::new([needle, other, !needle]), "AnyOf<3>");
            check_kernel(&kernels::NotByte::new(needle), "NotByte");
        }
        for (start, last) in [
            (0, 0),
            (0, 9),
            (b'0', b'9'),
            (0x70, 0x90),
            (200, 255),
            (255, 255),
            (1, 254),
            (0, 255),
        ] {
            check_kernel(
                &kernels::OneRange::new(ByteRange { start, last }),
                "OneRange",
            );
        }
        for members in [&[0u8, 3, 31, 64, 129, 200, 251, 255][..], &[]] {
            let mut set = ByteSet::new();
            for &byte in members {
                set.add(byte);
            }
            check_kernel(&BitsetLookup::new(set), "BitsetLookup");
            check_kernel(&BitsetLookup::new(!set), "!BitsetLookup");
        }
    }
}
