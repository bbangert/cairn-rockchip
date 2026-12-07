//! H.264 Annex-B into access units by the first-NAL rules
//! (7.4.1.2.3), as `cairn_rockchip`'s probe splits them: an AUD, an
//! SEI/SPS/PPS after a VCL NAL, or a slice with `first_mb_in_slice` 0 after
//! one starts the next. A 4-byte start code's leading zero goes with the AU
//! it opens; bytes before the first start code are dropped. [`Splitter`] does
//! it as bytes arrive, for a live stream.

/// Whether the NAL whose header byte is at `h` starts an AU; `None` until
/// the byte after the header has arrived. Updates `seen_vcl`.
fn starts(data: &[u8], h: usize, first: bool, seen_vcl: &mut bool) -> Option<bool> {
    let next = *data.get(h + 1)?;
    let ty = data[h] & 0x1f;
    let vcl = ty == 1 || ty == 5;
    // ue(v) 0 is a single 1 bit: the slice header's first byte has its top bit
    // set exactly when `first_mb_in_slice` is 0.
    let first_slice = next & 0x80 != 0;
    let start = first || ty == 9 || (*seen_vcl && (matches!(ty, 6..=8) || (vcl && first_slice)));
    if start {
        *seen_vcl = false;
    }
    *seen_vcl |= vcl;
    Some(start)
}

/// Incremental splitting: [`Splitter::push`] returns the AUs a chunk
/// completes, [`Splitter::finish`] the last one.
#[derive(Default)]
pub struct Splitter {
    buf: Vec<u8>,
    /// Where the next start code search resumes.
    scan: usize,
    /// The current AU's first byte, once one has begun.
    au: Option<usize>,
    seen_vcl: bool,
}

impl Splitter {
    pub fn push(&mut self, data: &[u8]) -> Vec<Vec<u8>> {
        self.buf.extend_from_slice(data);
        let mut out = Vec::new();
        let mut i = self.scan;
        while i + 3 < self.buf.len() {
            if self.buf[i..i + 3] != [0, 0, 1] {
                i += 1;
                continue;
            }
            let at = if i > 0 && self.buf[i - 1] == 0 {
                i - 1
            } else {
                i
            };
            let Some(start) = starts(&self.buf, i + 3, self.au.is_none(), &mut self.seen_vcl)
            else {
                break;
            };
            if start {
                if let Some(a) = self.au {
                    out.push(self.buf[a..at].to_vec());
                }
                self.au = Some(at);
            }
            i += 3;
        }
        // Keep the current AU, or before one has begun the last bytes, which
        // may hold the start of a start code.
        let keep = self.au.unwrap_or(i.saturating_sub(1).min(self.buf.len()));
        self.buf.drain(..keep);
        self.scan = i - keep;
        self.au = self.au.map(|a| a - keep);
        out
    }

    pub fn finish(&mut self) -> Option<Vec<u8>> {
        let a = self.au.take()?;
        let au = self.buf[a..].to_vec();
        self.buf.clear();
        self.scan = 0;
        Some(au)
    }
}

/// A whole stream at once.
pub fn split(data: &[u8]) -> Vec<std::ops::Range<usize>> {
    let mut aus: Vec<std::ops::Range<usize>> = Vec::new();
    let (mut seen_vcl, mut i) = (false, 0);
    while i + 3 < data.len() {
        if data[i..i + 3] != [0, 0, 1] {
            i += 1;
            continue;
        }
        let at = if i > 0 && data[i - 1] == 0 { i - 1 } else { i };
        // At the very end the byte after the header is missing: no new AU.
        if starts(data, i + 3, aus.is_empty(), &mut seen_vcl).unwrap_or(aus.is_empty()) {
            if let Some(last) = aus.last_mut() {
                last.end = at;
            }
            aus.push(at..data.len());
        }
        i += 3;
    }
    aus
}

/// The NAL units of an AU: each one's type and its bytes from its 3-byte
/// start code (a 4-byte code's leading zero is left with the NAL before).
fn nals(au: &[u8]) -> Vec<(u8, std::ops::Range<usize>)> {
    let mut starts = Vec::new();
    let mut i = 0;
    while i + 3 < au.len() {
        if au[i..i + 3] == [0, 0, 1] {
            starts.push(i);
            i += 3;
        } else {
            i += 1;
        }
    }
    starts
        .iter()
        .enumerate()
        .map(|(k, &at)| {
            let end = starts.get(k + 1).map_or(au.len(), |&n| n);
            (au[at + 3] & 0x1f, at..end)
        })
        .collect()
}

/// `--skip-secs`: where feeding starts for a run whose first picture is
/// `first` (display order, one picture per AU): the last AU at or before it
/// that holds an IDR slice, whose display index is its AU index (an IDR
/// ends every earlier picture's reordering). Returns that AU's index and
/// the stream's last SPS and PPS before it, as Annex-B bytes to feed in
/// front of it when the AU carries none of its own; `(0, [])` without such
/// an IDR.
pub fn seek(data: &[u8], aus: &[std::ops::Range<usize>], first: usize) -> (usize, Vec<u8>) {
    let idr = |au: &std::ops::Range<usize>| nals(&data[au.clone()]).iter().any(|n| n.0 == 5);
    let Some(at) = (1..aus.len().min(first + 1)).rev().find(|&k| idr(&aus[k])) else {
        return (0, Vec::new());
    };
    if nals(&data[aus[at].clone()]).iter().any(|n| n.0 == 7) {
        return (at, Vec::new());
    }
    let (mut sps, mut pps) = (None, None);
    for au in &aus[..at] {
        for (ty, r) in nals(&data[au.clone()]) {
            let bytes = data[au.start + r.start..au.start + r.end].to_vec();
            match ty {
                7 => sps = Some(bytes),
                8 => pps = Some(bytes),
                _ => {}
            }
        }
    }
    (at, sps.into_iter().chain(pps).flatten().collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_seek_starts_at_the_last_idr_with_the_parameter_sets_before_it() {
        // AU 0: SPS, PPS, IDR | AU 1: slice | AU 2: IDR alone | AU 3: slice
        let mut data = vec![0, 0, 0, 1, 7, 1, 0, 0, 1, 8, 2, 0, 0, 1, 5, 0x88];
        data.extend_from_slice(&[0, 0, 1, 1, 0x9a]);
        data.extend_from_slice(&[0, 0, 1, 5, 0x88, 3]);
        data.extend_from_slice(&[0, 0, 1, 1, 0x9a, 4]);
        let aus = split(&data);
        assert_eq!(aus.len(), 4);
        assert_eq!(seek(&data, &aus, 0), (0, vec![]));
        assert_eq!(seek(&data, &aus, 1), (0, vec![]));
        let params = vec![0, 0, 1, 7, 1, 0, 0, 1, 8, 2];
        assert_eq!(seek(&data, &aus, 2), (2, params.clone()));
        assert_eq!(seek(&data, &aus, 99), (2, params));
    }

    // AUD, SPS, PPS, IDR slice (first_mb 0) | slice (first_mb 0) | SEI, slice
    const STREAM: [u8; 37] = [
        0, 0, 0, 1, 9, 0xf0, 0, 0, 1, 7, 1, 0, 0, 1, 8, 1, 0, 0, 1, 5, 0x88, 0, 0, 1, 1, 0x9a, 0,
        0, 1, 6, 5, 0, 0, 1, 1, 0x9a, 1,
    ];

    #[test]
    fn access_units_split_on_aud_parameter_sets_and_first_slices() {
        assert_eq!(split(&STREAM), vec![0..21, 21..26, 26..STREAM.len()]);
    }

    /// Fed in pieces of every size from 1 byte, the splitter gives the
    /// whole-stream split, junk before the first start code dropped.
    #[test]
    fn arriving_bytes_split_as_the_whole_stream_does() {
        let mut data = vec![7, 7, 0, 0];
        for _ in 0..5 {
            data.extend_from_slice(&STREAM);
        }
        let want: Vec<Vec<u8>> = split(&data).into_iter().map(|r| data[r].to_vec()).collect();
        for size in 1..=data.len() {
            let mut s = Splitter::default();
            let mut got: Vec<Vec<u8>> = data.chunks(size).flat_map(|c| s.push(c)).collect();
            got.extend(s.finish());
            assert_eq!(got, want, "chunks of {size}");
        }
    }
}
