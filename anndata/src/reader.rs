use crate::{AnnDataOp, ArrayData, data::array::DataFrameIndex};

use anyhow::{Context, Result};
use flate2::read::MultiGzDecoder;
use itertools::process_results;
use sprs::{CsMatI, SpIndex};
use std::marker::PhantomData;
use std::ops::{Add, Neg};
use std::path::Path;
use std::str::FromStr;
use std::{error::Error, fmt, io};
use std::{
    fs::File,
    io::{BufRead, BufReader},
};

const ROWS_PER_BLOCK: usize = 2000;

pub struct MMReader {
    reader: Box<dyn BufRead>,
    obs_names: Option<DataFrameIndex>,
    var_names: Option<DataFrameIndex>,
    sorted: bool,
}

impl MMReader {
    pub fn from_path<P: AsRef<Path>>(path: P) -> Result<Self> {
        Ok(Self {
            reader: open_file(path)?,
            obs_names: None,
            var_names: None,
            sorted: false,
        })
    }

    pub fn obs_names<P: AsRef<Path>>(mut self, path: P) -> Result<Self> {
        let reader = open_file(path)?;
        let obs_names: Result<DataFrameIndex> = reader
            .lines()
            .map(|line| Ok(line?.split('\t').next().unwrap().to_string()))
            .collect();
        self.obs_names = Some(obs_names?);
        Ok(self)
    }

    pub fn var_names<P: AsRef<Path>>(mut self, path: P) -> Result<Self> {
        let reader = open_file(path)?;
        let var_names: Result<DataFrameIndex> = reader
            .lines()
            .map(|line| Ok(line?.split('\t').next().unwrap().to_string()))
            .collect();
        self.var_names = Some(var_names?);
        Ok(self)
    }

    pub fn is_sorted(mut self) -> Self {
        self.sorted = true;
        self
    }

    pub fn finish<O: AnnDataOp>(mut self, output: &O) -> Result<()> {
        let header = Header::read(&mut self.reader)?;
        if header.symmetry == SymmetryMode::Hermitian {
            // support for Hermitian requires complex support
            return Err(UnsupportedMatrixMarketFormat.into());
        }
        // Symmetric: row numbers are used as columns too.
        let is_small = i32::try_from(header.rows.max(header.cols)).is_ok();
        match (header.data_type, is_small) {
            (DataType::Integer, true) => self.set_x::<i64, i32, _>(header, output),
            (DataType::Integer, false) => self.set_x::<i64, i64, _>(header, output),
            (DataType::Real, true) => self.set_x::<f64, i32, _>(header, output),
            (DataType::Real, false) => self.set_x::<f64, i64, _>(header, output),
            // we currently don't support complex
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

    fn set_x<T, I, O>(&mut self, header: Header, output: &O) -> Result<()>
    where
        T: Copy + FromStr + Add<Output = T> + Neg<Output = T>,
        I: SpIndex,
        O: AnnDataOp,
        CsMatI<T, I, u64>: Into<ArrayData>,
    {
        let (rows, cols) = (header.rows, header.cols);
        let entries = Entries::<T> {
            reader: &mut self.reader,
            line: String::new(),
            remaining: header.entries,
            shape: (rows, cols),
            value: PhantomData,
        };
        // Mirrored entries belong to other rows.
        if self.sorted && header.symmetry == SymmetryMode::General {
            let mut entries = entries.peekable();
            let blocks = (0..rows.max(1)).step_by(ROWS_PER_BLOCK).map(|start| {
                let end = rows.min(start + ROWS_PER_BLOCK);
                let mut block = Vec::new();
                while let Some(entry) =
                    entries.next_if(|x| !x.as_ref().is_ok_and(|(row, _, _)| *row >= end))
                {
                    let (row, col, value) = entry?;
                    let row = row
                        .checked_sub(start)
                        .context("the matrix market file is not sorted by row")?;
                    block.push((I::from_usize(row), I::from_usize(col), value));
                }
                anyhow::Ok(to_csr((end - start, cols), block).into())
            });
            process_results(blocks, |blocks| {
                output.set_x_from_iter::<_, ArrayData>(blocks)
            })?
        } else {
            let mut matrix = Vec::with_capacity(header.entries);
            for entry in entries {
                let (row, col, value) = entry?;
                let (row, col) = (I::from_usize(row), I::from_usize(col));
                matrix.push((row, col, value));
                if row != col {
                    match header.symmetry {
                        SymmetryMode::Symmetric => matrix.push((col, row, value)),
                        SymmetryMode::SkewSymmetric => matrix.push((col, row, -value)),
                        SymmetryMode::General | SymmetryMode::Hermitian => {}
                    }
                }
            }
            output.set_x(to_csr((rows, cols), matrix))
        }
    }
}

/// Entries in any order. Duplicates are summed.
fn to_csr<T, I>(shape: (usize, usize), mut entries: Vec<(I, I, T)>) -> CsMatI<T, I, u64>
where
    T: Copy + Add<Output = T>,
    I: SpIndex,
{
    entries.sort_unstable_by_key(|(row, col, _)| (*row, *col));
    let mut indptr = vec![0; shape.0 + 1];
    let mut indices = Vec::with_capacity(entries.len());
    let mut data: Vec<T> = Vec::with_capacity(entries.len());
    let mut previous = None;
    for (row, col, value) in entries {
        if previous == Some((row, col)) {
            let sum = data.last_mut().unwrap();
            *sum = *sum + value;
        } else {
            indptr[row.index() + 1] += 1;
            indices.push(col);
            data.push(value);
            previous = Some((row, col));
        }
    }
    for i in 0..shape.0 {
        indptr[i + 1] += indptr[i];
    }
    CsMatI::new(shape, indptr, indices, data)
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

use self::IoError::*;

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
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) enum SymmetryMode {
    General,
    Hermitian,
    Symmetric,
    SkewSymmetric,
}

struct Header {
    data_type: DataType,
    symmetry: SymmetryMode,
    rows: usize,
    cols: usize,
    entries: usize,
}

impl Header {
    fn read<R: BufRead + ?Sized>(reader: &mut R) -> Result<Self, IoError> {
        // MatrixMarket format specifies lines of at most 1024 chars
        let mut line = String::with_capacity(1024);

        // Parse the header line, all tags are case insensitive.
        reader.read_line(&mut line)?;
        let (symmetry, data_type) = parse_header(&line.to_lowercase())?;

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
        let sizes: Result<Vec<usize>, _> = line.split_whitespace().map(|x| x.parse()).collect();
        let Ok(&[rows, cols, entries]) = sizes.as_deref() else {
            return Err(BadMatrixMarketFile);
        };
        Ok(Self {
            data_type,
            symmetry,
            rows,
            cols,
            entries,
        })
    }
}

struct Entries<'a, T> {
    reader: &'a mut dyn BufRead,
    line: String,
    remaining: usize,
    shape: (usize, usize),
    value: PhantomData<T>,
}

impl<T: FromStr> Entries<'_, T> {
    fn read(&mut self) -> Result<(usize, usize, T), IoError> {
        // skip empty lines (no comment line should appear)
        loop {
            self.line.clear();
            if self.reader.read_line(&mut self.line)? == 0 {
                return Err(BadMatrixMarketFile);
            }
            if !self.line.trim().is_empty() {
                break;
            }
        }
        // Non-zero entries are lines of the form:
        // row col value
        // Again, this is with arbitrary amounts of whitespace
        let mut entry = self.line.split_whitespace();
        // MatrixMarket indices are 1-based
        let mut index = |n: usize| {
            let index = entry.next()?.parse::<usize>().ok()?.checked_sub(1)?;
            (index < n).then_some(index)
        };
        let row = index(self.shape.0).ok_or(BadMatrixMarketFile)?;
        let col = index(self.shape.1).ok_or(BadMatrixMarketFile)?;
        let value = entry.next().and_then(|x| x.parse().ok());
        match (value, entry.next()) {
            (Some(value), None) => Ok((row, col, value)),
            _ => Err(BadMatrixMarketFile),
        }
    }
}

impl<T: FromStr> Iterator for Entries<'_, T> {
    type Item = Result<(usize, usize, T), IoError>;

    fn next(&mut self) -> Option<Self::Item> {
        self.remaining = self.remaining.checked_sub(1)?;
        Some(self.read())
    }
}

fn parse_header(header: &str) -> Result<(SymmetryMode, DataType), IoError> {
    if !header.starts_with("%%matrixmarket matrix coordinate") {
        return Err(BadMatrixMarketFile);
    }
    let data_type = if header.contains("real") {
        DataType::Real
    } else if header.contains("integer") {
        DataType::Integer
    } else if header.contains("complex") {
        DataType::Complex
    } else {
        return Err(BadMatrixMarketFile);
    };
    let sym_mode = if header.contains("general") {
        SymmetryMode::General
    } else if header.contains("skew-symmetric") {
        SymmetryMode::SkewSymmetric
    } else if header.contains("symmetric") {
        SymmetryMode::Symmetric
    } else if header.contains("hermitian") {
        SymmetryMode::Hermitian
    } else {
        return Err(BadMatrixMarketFile);
    };
    Ok((sym_mode, data_type))
}
