use crate::{AnnDataOp, ArrayData, data::ArrayChunk, data::array::DataFrameIndex};

use anyhow::{Context, Result, bail};
use flate2::read::MultiGzDecoder;
use itertools::{Itertools, izip, process_results};
use sprs::{CsMatI, SpIndex};
use std::ops::Range;
use std::panic::resume_unwind;
use std::path::Path;
use std::str::FromStr;
use std::{error::Error, fmt, io, mem, thread, vec};
use std::{
    fs::File,
    io::{BufRead, BufReader, Read},
};

/// Rows written at once from a sorted file.
const ROWS_PER_BLOCK: usize = 2000;
/// Text parsed at once by one thread.
const BYTES_PER_THREAD: usize = 1 << 19;
/// Fewer entries are not worth a thread.
const MIN_ENTRIES_PER_THREAD: usize = 100_000;

pub struct MMReader {
    reader: Box<dyn BufRead>,
    obs_names: Option<DataFrameIndex>,
    var_names: Option<DataFrameIndex>,
    sorted: bool,
}

impl MMReader {
    /// Open a Matrix Market file for reading (gzip is detected automatically).
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be opened.
    pub fn from_path<P: AsRef<Path>>(path: P) -> Result<Self> {
        Ok(Self {
            reader: open_file(path)?,
            obs_names: None,
            var_names: None,
            sorted: false,
        })
    }

    /// Read observation names from the first tab-separated column of the file at `path`.
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be read.
    pub fn obs_names<P: AsRef<Path>>(mut self, path: P) -> Result<Self> {
        self.obs_names = Some(read_names(path)?);
        Ok(self)
    }

    /// Read variable names from the first tab-separated column of the file at `path`.
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be read.
    pub fn var_names<P: AsRef<Path>>(mut self, path: P) -> Result<Self> {
        self.var_names = Some(read_names(path)?);
        Ok(self)
    }

    #[must_use]
    pub fn is_sorted(mut self) -> Self {
        self.sorted = true;
        self
    }

    /// Read the matrix and write it to `output`.
    ///
    /// # Errors
    ///
    /// Returns an error if the Matrix Market data is malformed or unsupported, or writing to `output` fails.
    pub fn finish<O: AnnDataOp>(mut self, output: &O) -> Result<()> {
        let header = Header::read(&mut self.reader)?;
        // Row numbers of symmetric matrices are used as columns too.
        let is_small = i32::try_from(header.rows.max(header.cols)).is_ok();
        match (header.data_type, is_small) {
            (DataType::Integer, true) => self.set_x::<i64, i32, _>(&header, output),
            (DataType::Integer, false) => self.set_x::<i64, i64, _>(&header, output),
            (DataType::Real | DataType::Pattern, true) => {
                self.set_x::<f64, i32, _>(&header, output)
            }
            (DataType::Real | DataType::Pattern, false) => {
                self.set_x::<f64, i64, _>(&header, output)
            }
            (DataType::Complex, _) => Err(UnsupportedMatrixMarketFormat.into()),
        }?;
        if let Some(obs_names) = self.obs_names {
            output.set_obs_names(obs_names)?;
        }
        if let Some(var_names) = self.var_names {
            output.set_var_names(var_names)?;
        }
        Ok(())
    }

    fn set_x<T, I, O>(&mut self, header: &Header, output: &O) -> Result<()>
    where
        T: Value,
        I: SpIndex,
        O: AnnDataOp,
        CsMatI<T, I, u64>: ArrayChunk + Into<ArrayData>,
    {
        let mut parts = Parts::<T, I>::new(&mut self.reader, header)?;
        // Mirrored entries belong to other rows, so symmetric matrices are read as a whole.
        if !self.sorted || header.symmetry != SymmetryMode::General {
            let parts = parts.collect::<Result<Vec<_>, _>>()?;
            return output.set_x(to_csr(0..header.rows, header.cols, parts)?);
        }

        let mut part = Entries::default();
        let mut start = 0;
        let blocks = (0..header.rows.max(1)).step_by(ROWS_PER_BLOCK).map(|row| {
            let rows = row..header.rows.min(row + ROWS_PER_BLOCK);
            let mut block = Entries::default();
            loop {
                let rest = &part.rows[start..];
                let is_later = |x: &I| x.index() >= rows.end;
                let end = start + rest.iter().position(is_later).unwrap_or(rest.len());
                block.extend(&part, start..end);
                start = end;
                if end < part.rows.len() {
                    break;
                }
                let Some(next) = parts.next() else { break };
                part = next?;
                start = 0;
            }
            if let Some(row) = block.rows.iter().find(|x| x.index() < rows.start) {
                bail!("MatrixMarket row {} is out of order", row.index() + 1);
            }
            to_csr(rows, header.cols, vec![block])
        });
        // the writer gets an iterator that stops at the first error, which is then returned
        process_results(blocks, |blocks| output.set_x_from_iter(blocks))?
    }
}

/// Reads the first tab-separated column of each line.
fn read_names<P: AsRef<Path>>(path: P) -> Result<DataFrameIndex> {
    Ok(open_file(path)?
        .lines()
        .map_ok(|mut line| {
            line.truncate(line.find('\t').unwrap_or(line.len()));
            line
        })
        .try_collect()?)
}

fn open_file<P: AsRef<Path>>(file: P) -> Result<Box<dyn BufRead>> {
    fn is_gzipped<P: AsRef<Path>>(file: P) -> Result<bool> {
        Ok(MultiGzDecoder::new(File::open(file)?).header().is_some())
    }

    let reader: Box<dyn BufRead> = if is_gzipped(&file)? {
        Box::new(BufReader::new(MultiGzDecoder::new(File::open(file)?)))
    } else {
        Box::new(BufReader::new(File::open(file)?))
    };
    Ok(reader)
}

/*
// TODO: fix dataframe index
pub fn import_csv<P>(
    &self,
    path: P,
    has_header: bool,
    index_column: Option<usize>,
    delimiter: u8,
) -> Result<()>
where
    P: Into<PathBuf>,
{
    let mut df = polars::prelude::CsvReader::from_path(path)?
        .has_header(has_header)
        .with_delimiter(delimiter)
        .finish()?;
    let mut colnames = df.get_column_names_owned();
    if let Some(idx_col) = index_column {
        let series = df.drop_in_place(&colnames.remove(idx_col))?;
        self.set_obs(Some(DataFrame::new(vec![series])?))?;
    }
    if has_header {
        self.set_var(Some(DataFrame::new(vec![Series::new("Index", colnames)])?))?;
    }
    let data: Box<dyn MatrixData> = Box::new(
        df.to_ndarray::<polars::datatypes::Float64Type>()?
            .into_dyn(),
    );
    self.set_x(Some(data))?;
    Ok(())
}
*/

#[derive(Debug)]
pub(crate) enum IoError {
    Io(io::Error),
    BadMatrixMarketFile,
    UnsupportedMatrixMarketFormat,
}

use self::IoError::{BadMatrixMarketFile, UnsupportedMatrixMarketFormat};

impl fmt::Display for IoError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match *self {
            Self::Io(ref err) => err.fmt(f),
            Self::BadMatrixMarketFile | Self::UnsupportedMatrixMarketFormat => {
                write!(f, "Bad matrix market file.")
            }
        }
    }
}

impl Error for IoError {}

impl From<io::Error> for IoError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) enum DataType {
    Integer,
    Real,
    Complex,
    /// No values stored: every listed entry is 1.
    Pattern,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) enum SymmetryMode {
    General,
    Hermitian,
    Symmetric,
    SkewSymmetric,
}

/// Values of the matrix.
trait Value: Copy + Default + FromStr + num::One + Send + Sync {
    /// `None` if the result is too large.
    fn add(self, other: Self) -> Option<Self>;
    fn neg(self) -> Option<Self>;
}

impl Value for i64 {
    fn add(self, other: Self) -> Option<Self> {
        self.checked_add(other)
    }
    fn neg(self) -> Option<Self> {
        self.checked_neg()
    }
}

impl Value for f64 {
    fn add(self, other: Self) -> Option<Self> {
        Some(self + other)
    }
    fn neg(self) -> Option<Self> {
        Some(-self)
    }
}

struct Header {
    data_type: DataType,
    symmetry: SymmetryMode,
    rows: usize,
    cols: usize,
    entries: usize,
}

impl Header {
    fn read(reader: &mut dyn BufRead) -> Result<Self, IoError> {
        // MatrixMarket format specifies lines of at most 1024 chars
        let mut line = String::with_capacity(1024);

        // Parse the header line, all tags are case insensitive.
        reader.read_line(&mut line)?;
        let (symmetry, data_type) = parse_header(&line.to_lowercase())?;
        if data_type == DataType::Complex || symmetry == SymmetryMode::Hermitian {
            // we currently don't support complex
            return Err(UnsupportedMatrixMarketFormat);
        }

        // The header is followed by any number of comment or empty lines, skip
        loop {
            line.clear();
            if reader.read_line(&mut line)? == 0 {
                return Err(BadMatrixMarketFile);
            }
            if !line.starts_with('%') && !line.trim().is_empty() {
                break;
            }
        }
        // rows cols entries
        let sizes: Result<Vec<usize>, _> = line.split_whitespace().map(str::parse).collect();
        let Ok(&[rows, cols, entries]) = sizes.as_deref() else {
            return Err(BadMatrixMarketFile);
        };
        if symmetry != SymmetryMode::General && rows != cols {
            return Err(BadMatrixMarketFile);
        }
        Ok(Self {
            data_type,
            symmetry,
            rows,
            cols,
            entries,
        })
    }
}

/// Entries in the order of the file, with 0-based indices.
#[derive(Default)]
struct Entries<T, I> {
    rows: Vec<I>,
    cols: Vec<I>,
    values: Vec<T>,
    /// Without mirrored entries.
    n_lines: usize,
}

impl<T: Value, I: SpIndex> Entries<T, I> {
    /// One entry per line that is not empty.
    fn parse(text: &[u8], header: &Header) -> Result<Self, IoError> {
        let mut entries = Self::default();
        for line in text.split(|x| *x == b'\n').map(<[u8]>::trim_ascii) {
            if !line.is_empty() {
                entries
                    .parse_line(line, header)
                    .ok_or(BadMatrixMarketFile)?;
            }
        }
        Ok(entries)
    }

    /// Lines are `row col value`, or `row col` for pattern matrices.
    fn parse_line(&mut self, line: &[u8], header: &Header) -> Option<()> {
        let (row, line) = parse_index(line, header.rows)?;
        let (col, line) = parse_index(line, header.cols)?;
        let value = match header.data_type {
            DataType::Pattern => line.is_empty().then(T::one)?,
            _ => str::from_utf8(line).ok()?.parse().ok()?,
        };
        self.push(row, col, value);
        self.n_lines += 1;
        match header.symmetry {
            SymmetryMode::General => {}
            SymmetryMode::SkewSymmetric if row == col => return None,
            SymmetryMode::SkewSymmetric => self.push(col, row, value.neg()?),
            _ if row == col => {}
            SymmetryMode::Symmetric | SymmetryMode::Hermitian => self.push(col, row, value),
        }
        Some(())
    }

    fn push(&mut self, row: usize, col: usize, value: T) {
        self.rows.push(I::from_usize(row));
        self.cols.push(I::from_usize(col));
        self.values.push(value);
    }

    fn extend(&mut self, other: &Self, range: Range<usize>) {
        self.rows.extend_from_slice(&other.rows[range.clone()]);
        self.cols.extend_from_slice(&other.cols[range.clone()]);
        self.values.extend_from_slice(&other.values[range]);
    }
}

/// Parse a 1-based index up to `size`. Returns it 0-based, and the rest of the line.
fn parse_index(line: &[u8], size: usize) -> Option<(usize, &[u8])> {
    let end = line.iter().position(u8::is_ascii_whitespace);
    let (digits, rest) = line.split_at(end.unwrap_or(line.len()));
    let index = digits.iter().try_fold(0_usize, |index, digit| {
        let digit = digit.is_ascii_digit().then(|| usize::from(digit - b'0'))?;
        index.checked_mul(10)?.checked_add(digit)
    })?;
    (1..=size)
        .contains(&index)
        .then(|| (index - 1, rest.trim_ascii_start()))
}

/// Parses the entries with several threads, while the next text is read.
struct Parts<'a, T, I> {
    reader: &'a mut dyn BufRead,
    header: &'a Header,
    n_threads: usize,
    text: Vec<u8>,
    next_text: Vec<u8>,
    /// Start of the line after `text`.
    line: Vec<u8>,
    parsed: vec::IntoIter<Entries<T, I>>,
    n_lines: usize,
}

impl<'a, T: Value, I: SpIndex> Parts<'a, T, I> {
    fn new(reader: &'a mut dyn BufRead, header: &'a Header) -> io::Result<Self> {
        let n_threads = rayon::current_num_threads();
        let (mut text, mut line) = (Vec::new(), Vec::new());
        read_lines(reader, n_threads * BYTES_PER_THREAD, &mut text, &mut line)?;
        Ok(Self {
            reader,
            header,
            n_threads,
            text,
            next_text: Vec::new(),
            line,
            parsed: Vec::new().into_iter(),
            n_lines: 0,
        })
    }

    /// Parse `text`, and replace it with the next one.
    fn parse(&mut self) -> Result<(), IoError> {
        let header = self.header;
        let size = self.n_threads * BYTES_PER_THREAD;
        // Not rayon: its threads do not exist in forked processes.
        let parsed = thread::scope(|scope| {
            let threads: Vec<_> = split_lines(&self.text, BYTES_PER_THREAD)
                .map(|text| scope.spawn(|| Entries::parse(text, header)))
                .collect();
            read_lines(self.reader, size, &mut self.next_text, &mut self.line)?;
            threads
                .into_iter()
                .map(|x| x.join().unwrap_or_else(|panic| resume_unwind(panic)))
                .collect::<Result<Vec<_>, _>>()
        })?;
        mem::swap(&mut self.text, &mut self.next_text);
        self.n_lines += parsed.iter().map(|x| x.n_lines).sum::<usize>();
        self.parsed = parsed.into_iter();
        Ok(())
    }
}

impl<T: Value, I: SpIndex> Iterator for Parts<'_, T, I> {
    type Item = Result<Entries<T, I>, IoError>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if let Some(entries) = self.parsed.next() {
                return Some(Ok(entries));
            }
            if self.text.is_empty() {
                let is_complete =
                    mem::replace(&mut self.n_lines, self.header.entries) == self.header.entries;
                return (!is_complete).then_some(Err(BadMatrixMarketFile));
            }
            if let Err(error) = self.parse() {
                return Some(Err(error));
            }
        }
    }
}

/// Read `line` and about `size` bytes into `text`, up to the end of a line. The rest goes to
/// `line`.
fn read_lines(
    reader: &mut dyn BufRead,
    size: usize,
    text: &mut Vec<u8>,
    line: &mut Vec<u8>,
) -> io::Result<()> {
    text.clear();
    text.append(line);
    loop {
        let n = reader.take(size as u64).read_to_end(text)?;
        if n < size {
            return Ok(());
        }
        if let Some(end) = text.iter().rposition(|x| *x == b'\n') {
            line.extend(text.drain(end + 1..));
            return Ok(());
        }
    }
}

/// Split into parts of at least `size` bytes, except for the last one.
fn split_lines(mut text: &[u8], size: usize) -> impl Iterator<Item = &[u8]> {
    std::iter::from_fn(move || {
        let end = text.iter().skip(size).position(|x| *x == b'\n');
        let part;
        (part, text) = text.split_at(end.map_or(text.len(), |x| size + x + 1));
        (!part.is_empty()).then_some(part)
    })
}

/// Build the matrix of some rows. Duplicates are summed.
fn to_csr<T, I>(
    rows: Range<usize>,
    n_cols: usize,
    parts: Vec<Entries<T, I>>,
) -> Result<CsMatI<T, I, u64>>
where
    T: Value,
    I: SpIndex,
{
    let mut offsets = to_offsets(&rows, &parts)?;
    let n = offsets[rows.len()];

    let (mut cols, mut values) = (Vec::new(), Vec::new());
    let mut unsorted = Vec::new();
    if parts.iter().flat_map(|x| &x.rows).is_sorted() {
        cols.reserve_exact(n);
        values.reserve_exact(n);
        for part in parts {
            cols.extend(part.cols);
            values.extend(part.values);
        }
    } else {
        cols.resize(n, I::zero());
        values.resize(n, T::default());
        unsorted = parts;
    }
    let has_duplicates = thread::scope(|scope| {
        let (mut cols, mut values) = (&mut cols[..], &mut values[..]);
        let size = MIN_ENTRIES_PER_THREAD.max(n.div_ceil(rayon::current_num_threads()));
        let (mut start, mut threads) = (0, Vec::new());
        while start < rows.len() {
            let next = offsets.partition_point(|x| *x <= offsets[start] + size);
            let end = (next - 1).max(start + 1);
            let n = offsets[end] - offsets[start];
            let block = Rows {
                start: rows.start + start,
                offsets: &offsets[start..=end],
                cols: cols.split_off_mut(..n).unwrap_or_default(),
                values: values.split_off_mut(..n).unwrap_or_default(),
            };
            threads.push(scope.spawn(|| block.sort(&unsorted)));
            start = end;
        }
        threads
            .into_iter()
            .any(|x| x.join().unwrap_or_else(|panic| resume_unwind(panic)))
    });
    drop(unsorted);

    if has_duplicates {
        sum_duplicates(&mut offsets, &mut cols, &mut values)?;
    }
    let offsets = offsets.into_iter().map(|x| x as u64).collect();
    Ok(CsMatI::new((rows.len(), n_cols), offsets, cols, values))
}

/// Where each row starts, and the end of the last one.
fn to_offsets<T, I: SpIndex>(rows: &Range<usize>, parts: &[Entries<T, I>]) -> Result<Vec<usize>> {
    // The header can have any number
    let mut offsets = Vec::new();
    let too_large = || format!("no memory for a matrix with {} rows", rows.len());
    let n_offsets = rows.len().checked_add(1).with_context(too_large)?;
    offsets
        .try_reserve_exact(n_offsets)
        .with_context(too_large)?;
    offsets.resize(n_offsets, 0);
    for row in parts.iter().flat_map(|x| &x.rows) {
        offsets[row.index() - rows.start + 1] += 1;
    }
    for i in 0..rows.len() {
        offsets[i + 1] += offsets[i];
    }
    Ok(offsets)
}

/// Each row must be sorted.
fn sum_duplicates<T: Value, I: SpIndex>(
    offsets: &mut [usize],
    cols: &mut Vec<I>,
    values: &mut Vec<T>,
) -> Result<()> {
    let mut n = 0;
    let mut start = 0;
    for end in &mut offsets[1..] {
        let first = n;
        for i in start..*end {
            if n > first && cols[n - 1] == cols[i] {
                let sum = values[n - 1].add(values[i]);
                values[n - 1] = sum.context("the sum of duplicate entries is too large")?;
            } else {
                (cols[n], values[n]) = (cols[i], values[i]);
                n += 1;
            }
        }
        start = mem::replace(end, n);
    }
    cols.truncate(n);
    values.truncate(n);
    Ok(())
}

/// Some rows of the matrix, filled by one thread.
struct Rows<'a, T, I> {
    start: usize,
    offsets: &'a [usize],
    cols: &'a mut [I],
    values: &'a mut [T],
}

impl<T: Value, I: SpIndex> Rows<'_, T, I> {
    /// Copy the entries of these rows, and sort each row. Returns whether there are duplicates.
    fn sort(self, unsorted: &[Entries<T, I>]) -> bool {
        let offsets: Vec<_> = self.offsets.iter().map(|x| x - self.offsets[0]).collect();
        let mut next = offsets[..offsets.len() - 1].to_vec();
        for part in unsorted {
            for (row, col, value) in izip!(&part.rows, &part.cols, &part.values) {
                let row = row.index().wrapping_sub(self.start);
                if let Some(next) = next.get_mut(row) {
                    self.cols[*next] = *col;
                    self.values[*next] = *value;
                    *next += 1;
                }
            }
        }

        let mut has_duplicates = false;
        let mut row = Vec::new();
        for (start, end) in offsets.into_iter().tuple_windows() {
            let (cols, values) = (&mut self.cols[start..end], &mut self.values[start..end]);
            // Most files are in order already.
            if cols.is_sorted_by(|a, b| a < b) {
                continue;
            }
            row.clear();
            row.extend(izip!(&*cols, &*values).map(|(x, y)| (*x, *y)));
            row.sort_by_key(|x| x.0);
            has_duplicates |= row.windows(2).any(|x| x[0].0 == x[1].0);
            for (entry, col, value) in izip!(&row, cols, values) {
                (*col, *value) = *entry;
            }
        }
        has_duplicates
    }
}

fn parse_header(header: &str) -> Result<(SymmetryMode, DataType), IoError> {
    let [banner, "matrix", "coordinate", field, symmetry] =
        header.split_whitespace().collect::<Vec<_>>()[..]
    else {
        return Err(BadMatrixMarketFile);
    };
    if banner != "%%matrixmarket" {
        return Err(BadMatrixMarketFile);
    }
    let data_type = match field {
        "real" | "double" => DataType::Real,
        "integer" | "unsigned-integer" => DataType::Integer,
        "complex" => DataType::Complex,
        "pattern" => DataType::Pattern,
        _ => return Err(BadMatrixMarketFile),
    };
    let sym_mode = match symmetry {
        "general" => SymmetryMode::General,
        "symmetric" => SymmetryMode::Symmetric,
        "skew-symmetric" => SymmetryMode::SkewSymmetric,
        "hermitian" => SymmetryMode::Hermitian,
        _ => return Err(BadMatrixMarketFile),
    };
    // The spec only allows general or symmetric pattern matrices.
    if data_type == DataType::Pattern
        && !matches!(sym_mode, SymmetryMode::General | SymmetryMode::Symmetric)
    {
        return Err(BadMatrixMarketFile);
    }
    Ok((sym_mode, data_type))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ops::Add;

    fn read<T: Value>(mtx: &str) -> Result<CsMatI<T, i32, u64>> {
        let mut reader = mtx.as_bytes();
        let header = Header::read(&mut reader)?;
        let parts = Parts::new(&mut reader, &header)?.collect::<Result<_, _>>()?;
        to_csr(0..header.rows, header.cols, parts)
    }

    #[test]
    fn test_too_large() {
        let mtx = |header: &str, body: &str| {
            format!("%%MatrixMarket matrix coordinate integer {header}\n{body}")
        };
        let error = |mtx: &str| read::<i64>(mtx).unwrap_err().to_string();
        for rows in ["100000000000000", "18446744073709551615"] {
            let error = error(&mtx("general", &format!("{rows} 5 1\n1 1 1\n")));
            assert!(error.contains("no memory"), "{error}");
        }
        let (max, min) = (i64::MAX, i64::MIN);
        let sum = mtx("general", &format!("2 2 2\n1 1 {max}\n1 1 1\n"));
        assert!(error(&sum).contains("too large"));
        error(&mtx("skew-symmetric", &format!("2 2 1\n2 1 {min}\n")));
    }

    fn csr<T: Value + Add<Output = T>>(n: usize, entries: &[(i32, i32, T)]) -> CsMatI<T, i32, u64> {
        let mut matrix = sprs::TriMatI::new((n, n));
        for (row, col, value) in entries {
            matrix.add_triplet(row.index(), col.index(), *value);
        }
        matrix.to_csr()
    }

    #[test]
    fn read_unsorted_mtx() {
        // unsorted entries, mirrored for symmetric, all 1 for pattern (which has no value column)
        let body = "3 3 3\n3 1 2\n1 1 1\n2 2 3\n";
        let pattern_body = "% comment\n\n3 3 3\n3 1\n1 1\n\n2 2";
        for (header, body, data) in [
            ("real symmetric", body, [1.0, 2.0, 3.0, 2.0]),
            ("double symmetric", body, [1.0, 2.0, 3.0, 2.0]),
            ("pattern symmetric", pattern_body, [1.0; 4]),
        ] {
            let mtx = format!("%%MatrixMarket matrix coordinate {header}\n{body}");
            let [a, b, c, d] = data;
            let expected = csr(3, &[(0, 0, a), (0, 2, b), (1, 1, c), (2, 0, d)]);
            assert_eq!(read::<f64>(&mtx).unwrap(), expected, "{header}");
        }

        let skew = "%%MatrixMarket matrix coordinate real skew-symmetric\n2 2 1\n2 1 5.0\n";
        assert_eq!(
            read::<f64>(skew).unwrap(),
            csr(2, &[(1, 0, 5.0), (0, 1, -5.0)])
        );

        // Not exact as a float. Duplicates are summed.
        let big = "%%MatrixMarket matrix coordinate integer general\r\n2 2 3\r\n\
            2 2 9007199254740993\r\n 2\t1  -4\r\n2 2 1\r\n";
        assert_eq!(
            read::<i64>(big).unwrap(),
            csr(2, &[(1, 0, -4), (1, 1, 9_007_199_254_740_994)])
        );
    }

    fn is_bad(result: Result<CsMatI<f64, i32, u64>>) -> bool {
        let error = result.unwrap_err();
        matches!(error.downcast_ref(), Some(BadMatrixMarketFile))
    }

    #[test]
    fn reject_bad_mtx() {
        for bad in [
            "",
            "general\n",
            "general",
            "general\n% comment\n",
            "general\n2 2\n",
            "general\n2 2 x\n",
            // out of bounds
            "general\n2 2 1\n3 1 1.0\n",
            "general\n2 2 1\n0 1 1.0\n",
            "general\n2 2 1\n99999999999999999999999 1 1.0\n",
            // more or fewer entries than in the header
            "general\n2 2 2\n1 1 1.0\n",
            "general\n2 2 1\n1 1 1.0\n1 2 1.0\n",
            // not an entry
            "general\n2 2 1\n1 1\n",
            "general\n2 2 1\n1 1 1.0 2.0\n",
            "general\n2 2 1\n1 1.0 1.0\n",
            "general\n2 2 1\n1 1 x\n",
            // nothing to mirror to
            "symmetric\n2 3 1\n1 1 1.0\n",
            "skew-symmetric\n2 2 1\n1 1 1.0\n",
        ] {
            let mtx = format!("%%MatrixMarket matrix coordinate real {bad}");
            assert!(is_bad(read(&mtx)), "{bad}");
        }
        // the spec forbids skew-symmetric pattern matrices
        let bad = "%%MatrixMarket matrix coordinate pattern skew-symmetric\n2 2 1\n2 1\n";
        assert!(is_bad(read(bad)));
    }

    /// Lines at any position relative to the text parts.
    #[test]
    fn split_text() {
        let text = b"12\n\n345\n6\n\n\n789";
        for size in 1..20 {
            let parts: Vec<_> = split_lines(text, size).collect();
            assert_eq!(parts.concat(), text);
            let (last, others) = parts.split_last().unwrap();
            assert_ne!(last.len(), 0);
            for part in others {
                assert!(part.len() >= size && part.ends_with(b"\n"), "{size}");
            }

            let (mut reader, mut all) = (&text[..], Vec::new());
            let (mut part, mut line) = (Vec::new(), Vec::new());
            loop {
                read_lines(&mut reader, size, &mut part, &mut line).unwrap();
                if part.is_empty() {
                    break;
                }
                assert!(part.ends_with(b"\n") || reader.is_empty());
                all.extend_from_slice(&part);
            }
            assert_eq!(all, text, "{size}");
        }
    }
}
