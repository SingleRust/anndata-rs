use crate::backend::{AttributeOp, Backend, BackendData, DataContainer, GroupOp, ScalarType};
use crate::data::{ArrayData, array::DynArray, array::utils::ExtendableDataset};
use crate::{ArrayElem, Selectable};

use super::{CsrNonCanonical, DynCsrNonCanonical, DynIndSparseMatrix, DynSparseMatrix};
use crate::backend::get_default_write_config;
use crate::data::data_traits::peek_scalar_type;
use anyhow::{Context, Result, bail, ensure};
use itertools::Itertools;
use ndarray::{Array, ArrayD, ArrayView1, RemoveAxis};
use sprs::{CsMatI, SpIndex};

/// Initial rows of a dataset that is written in blocks.
const GROWING_ROWS: usize = 16384;

pub enum MatrixBuilder<B: Backend> {
    CsrMatrix(CsrMatrixBuilder<B>),
    Array(ArrayBuilder<B>),
}

impl<B: Backend> MatrixBuilder<B> {
    /// Start a dense matrix named `name` in `location`.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to create the dataset.
    pub fn new_dense<G: GroupOp<B>>(location: &G, name: &str, dtype: ScalarType) -> Result<Self> {
        Ok(Self::Array(ArrayBuilder::new(location, name, dtype, 2)?))
    }

    /// Start a sparse (CSR) matrix named `name` in `location`.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to create the group or its datasets.
    pub fn new_sparse<G: GroupOp<B>>(location: &G, name: &str, dtype: ScalarType) -> Result<Self> {
        Ok(Self::CsrMatrix(CsrMatrixBuilder::new(
            location, name, dtype,
        )?))
    }

    /// Append a chunk to the matrix.
    ///
    /// # Errors
    ///
    /// Returns an error if the chunk does not fit the builder (e.g. wrong type or number of columns), or the backend fails to write it.
    pub fn add(&mut self, csr: ArrayData) -> Result<()> {
        match self {
            Self::CsrMatrix(builder) => builder.add(csr),
            Self::Array(builder) => builder.add(csr),
        }
    }

    /// Finish writing and open the result as an array element.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to finalize the data, or the result cannot be opened as an array.
    pub fn finish(self) -> Result<ArrayElem<B>> {
        let container = match self {
            Self::CsrMatrix(builder) => builder.finish(),
            Self::Array(builder) => builder.finish(),
        }?;
        ArrayElem::try_from(container)
    }
}

/// The indices of a sparse matrix that is written in blocks. Like in Python, `i32` if they fit.
enum IndexWriter<B: Backend> {
    /// The type depends on the first block.
    Empty,
    I32(ExtendableDataset<B, i32>, Vec<i32>),
    I64(ExtendableDataset<B, i64>, Vec<i64>),
}

impl<B: Backend> IndexWriter<B> {
    /// All `indices` have to be less than `inner`, which has to stay the same.
    fn add<T: SpIndex>(&mut self, group: &B::Group, inner: usize, indices: &[T]) -> Result<()> {
        fn extend<B: Backend, T: SpIndex, I: BackendData>(
            dataset: &mut ExtendableDataset<B, I>,
            workspace: &mut Vec<I>,
            indices: &[T],
            convert: impl Fn(&T) -> Option<I>,
        ) -> Result<()> {
            workspace.clear();
            workspace.reserve(indices.len());
            for x in indices {
                workspace.push(convert(x).context("sparse index is too large")?);
            }
            dataset.extend(0, ArrayView1::from(&*workspace))
        }

        if let Self::Empty = self {
            let capacity = GROWING_ROWS.into();
            *self = if i32::try_from(inner).is_ok() {
                let dataset = ExtendableDataset::with_capacity(group, "indices", capacity)?;
                Self::I32(dataset, Vec::new())
            } else {
                let dataset = ExtendableDataset::with_capacity(group, "indices", capacity)?;
                Self::I64(dataset, Vec::new())
            };
        }
        match self {
            Self::Empty => Ok(()),
            Self::I32(dataset, workspace) => extend(dataset, workspace, indices, T::to_i32),
            Self::I64(dataset, workspace) => extend(dataset, workspace, indices, T::to_i64),
        }
    }

    fn finish(mut self, group: &B::Group) -> Result<()> {
        self.add::<i32>(group, 0, &[])?;
        match self {
            Self::Empty => {}
            Self::I32(dataset, _) => drop(dataset.finish()?),
            Self::I64(dataset, _) => drop(dataset.finish()?),
        }
        Ok(())
    }
}

pub struct CsrMatrixBuilder<B: Backend> {
    indices: IndexWriter<B>,
    data: ArrayBuilder<B>,
    indptr: Vec<i64>,
    num_rows: usize,
    num_cols: Option<usize>,
    nnz: u64,
    group: B::Group,
}

impl<B: Backend> CsrMatrixBuilder<B> {
    fn new<G: GroupOp<B>>(location: &G, name: &str, dtype: ScalarType) -> Result<Self> {
        let mut group = location.new_group(name)?;
        group.new_json_attrs(&[
            ("encoding-type", "csr_matrix".into()),
            ("encoding-version", "0.1.0".into()),
            ("h5sparse_format", "csr".into()),
        ])?;

        let data = ArrayBuilder::new(&group, "data", dtype, 1)?;
        Ok(Self {
            indices: IndexWriter::Empty,
            data,
            indptr: Vec::new(),
            num_rows: 0,
            num_cols: None,
            nnz: 0,
            group,
        })
    }

    fn add(&mut self, csr: ArrayData) -> Result<()> {
        // Rows with unsorted or duplicate columns are written as they are
        let csr = DynCsrNonCanonical::try_from(csr)?;
        macro_rules! fun {
            ($variant:ident, $mat:expr) => {{
                let (rows, cols) = ($mat.nrows(), $mat.ncols());
                ensure!(
                    *self.num_cols.get_or_insert(cols) == cols,
                    "All matrices must have the same number of columns"
                );
                self.num_rows += rows;
                let (indptr, indices, data) = $mat.disassemble();
                for &x in &indptr[..rows] {
                    self.indptr.push(i64::try_from(x + self.nnz)?);
                }
                self.nnz += indptr[rows];
                self.data.add(Array::from_vec(data).into())?;
                self.indices.add(&self.group, cols, &indices)
            }};
        }
        crate::macros::dyn_map!(csr, DynCsrNonCanonical, fun)
    }

    fn finish(mut self) -> Result<DataContainer<B>> {
        self.indices.finish(&self.group)?;
        self.data.finish()?;
        self.indptr.push(i64::try_from(self.nnz)?);
        self.group
            .new_array_dataset("indptr", self.indptr.into(), get_default_write_config())?;
        self.group.new_attr(
            "shape",
            [self.num_rows as u64, self.num_cols.unwrap_or(0) as u64].as_slice(),
        )?;
        Ok(DataContainer::Group(self.group))
    }
}

pub enum ArrayBuilder<B: Backend> {
    U8(ExtendableDataset<B, u8>),
    U16(ExtendableDataset<B, u16>),
    U32(ExtendableDataset<B, u32>),
    U64(ExtendableDataset<B, u64>),
    I8(ExtendableDataset<B, i8>),
    I16(ExtendableDataset<B, i16>),
    I32(ExtendableDataset<B, i32>),
    I64(ExtendableDataset<B, i64>),
    F32(ExtendableDataset<B, f32>),
    F64(ExtendableDataset<B, f64>),
    Bool(ExtendableDataset<B, bool>),
    String(ExtendableDataset<B, String>),
}

impl<B: Backend> ArrayBuilder<B> {
    fn new<G>(location: &G, name: &str, dtype: ScalarType, ndim: usize) -> Result<Self>
    where
        G: GroupOp<B>,
    {
        let mut capacity = vec![1000; ndim];
        capacity[0] = GROWING_ROWS;
        let capacity = capacity.into();
        macro_rules! fun {
            ($ty:ident) => {
                paste::paste! {
                    Self::[<$ty:camel>](ExtendableDataset::with_capacity(location, name, capacity)?)
                }
            };
        }
        Ok(crate::macros::dyn_match!(dtype, ScalarType, fun))
    }

    fn add(&mut self, array: ArrayData) -> Result<()> {
        macro_rules! fun {
            ($variant:ident, $data:expr) => {
                $data.extend(0, ArrayD::try_from(array)?.view())
            };
        }
        crate::macros::dyn_map!(self, Self, fun)
    }

    fn finish(self) -> Result<DataContainer<B>> {
        macro_rules! fun {
            (String, $data:expr) => {
                ($data.finish()?, "string-array")
            };
            ($variant:ident, $data:expr) => {
                ($data.finish()?, "array")
            };
        }
        let (dataset, encoding_type) = crate::macros::dyn_map!(self, Self, fun);
        let mut container = DataContainer::<B>::Dataset(dataset);
        container.new_json_attrs(&[
            ("encoding-type", encoding_type.into()),
            ("encoding-version", "0.2.0".into()),
        ])?;
        Ok(container)
    }
}

pub trait ArrayChunk: Selectable {
    /// Write the chunks from `iter` as one array named `name` in `location`.
    ///
    /// # Errors
    ///
    /// Returns an error if `iter` is empty, the chunks are not all of the same kind, the kind is unsupported (dataframes), or the backend fails to write.
    fn write_by_chunk<B, G, I>(iter: I, location: &G, name: &str) -> Result<DataContainer<B>>
    where
        I: Iterator<Item = Self>,
        B: Backend,
        G: GroupOp<B>;
}

impl ArrayChunk for ArrayData {
    fn write_by_chunk<B, G, I>(iter: I, location: &G, name: &str) -> Result<DataContainer<B>>
    where
        I: Iterator<Item = Self>,
        B: Backend,
        G: GroupOp<B>,
    {
        let mut iter = iter.peekable();
        match iter.peek().context("input iterator is empty")? {
            ArrayData::Array(_) => iter
                .map(TryInto::try_into)
                .process_results(|x| DynArray::write_by_chunk(x, location, name))?,
            // Chunks of one file can be canonical or not, and both are written the same way.
            ArrayData::CsrMatrix(_) | ArrayData::CsrNonCanonical(_) => iter
                .map(DynCsrNonCanonical::try_from)
                .process_results(|x| DynCsrNonCanonical::write_by_chunk(x, location, name))?,
            ArrayData::CscMatrix(_) => iter
                .map(DynIndSparseMatrix::try_from)
                .process_results(|x| DynIndSparseMatrix::write_by_chunk(x, location, name))?,
            ArrayData::DataFrame(_) => bail!("writing DataFrame chunks is not supported yet"),
        }
    }
}

impl ArrayChunk for DynArray {
    fn write_by_chunk<B, G, I>(iter: I, location: &G, name: &str) -> Result<DataContainer<B>>
    where
        I: Iterator<Item = Self>,
        B: Backend,
        G: GroupOp<B>,
    {
        let mut iter = iter.peekable();
        let dtype = peek_scalar_type(&mut iter)?;
        macro_rules! fun {
            ($ty:ty) => {
                iter.map(TryInto::try_into)
                    .process_results(|x| ArrayD::<$ty>::write_by_chunk(x, location, name))?
            };
        }
        crate::macros::dyn_match!(dtype, ScalarType, fun)
    }
}

impl<D: RemoveAxis, T: BackendData> ArrayChunk for Array<T, D> {
    fn write_by_chunk<B, G, I>(iter: I, location: &G, name: &str) -> Result<DataContainer<B>>
    where
        I: Iterator<Item = Self>,
        B: Backend,
        G: GroupOp<B>,
    {
        let mut iter = iter.peekable();
        let first = iter.peek().context("input iterator is empty")?;
        let mut capacity = first.shape().to_vec();
        capacity[0] = GROWING_ROWS;
        let mut data: ExtendableDataset<B, T> =
            ExtendableDataset::with_capacity(location, name, capacity.into())?;

        iter.try_for_each(|x| data.extend(0, x.view()))?;
        let dataset = data.finish()?;
        let encoding_type = if T::DTYPE == ScalarType::String {
            "string-array"
        } else {
            "array"
        };
        let mut container = DataContainer::<B>::Dataset(dataset);
        container.new_json_attrs(&[
            ("encoding-type", encoding_type.into()),
            ("encoding-version", "0.2.0".into()),
        ])?;
        Ok(container)
    }
}

impl ArrayChunk for DynCsrNonCanonical {
    fn write_by_chunk<B, G, I>(iter: I, location: &G, name: &str) -> Result<DataContainer<B>>
    where
        I: Iterator<Item = Self>,
        B: Backend,
        G: GroupOp<B>,
    {
        let mut iter = iter.peekable();
        let dtype = peek_scalar_type(&mut iter)?;
        macro_rules! fun {
            ($ty:ty) => {
                iter.map(TryInto::try_into).process_results(|x| {
                    CsrNonCanonical::<$ty>::write_by_chunk(x, location, name)
                })?
            };
        }
        crate::macros::dyn_match!(dtype, ScalarType, fun)
    }
}

impl<T: BackendData> ArrayChunk for CsrNonCanonical<T> {
    fn write_by_chunk<B, G, I>(iter: I, location: &G, name: &str) -> Result<DataContainer<B>>
    where
        I: Iterator<Item = Self>,
        B: Backend,
        G: GroupOp<B>,
    {
        let mut writer = CompressedWriter::new(location, name, true)?;
        for csr in iter {
            let (indptr, indices, data) = csr.csr_data();
            writer.add(csr.nrows(), csr.ncols(), indptr, indices, data)?;
        }
        writer.finish()
    }
}

impl ArrayChunk for DynIndSparseMatrix {
    fn write_by_chunk<B, G, I>(iter: I, location: &G, name: &str) -> Result<DataContainer<B>>
    where
        I: Iterator<Item = Self>,
        B: Backend,
        G: GroupOp<B>,
    {
        // Chunks can have any index type, the writer has its own.
        iter.map(DynSparseMatrix::<i64>::try_from)
            .process_results(|x| DynSparseMatrix::write_by_chunk(x, location, name))?
    }
}

impl<T: BackendData + SpIndex + num::Integer + num::FromPrimitive> ArrayChunk
    for DynSparseMatrix<T>
{
    fn write_by_chunk<B, G, I>(iter: I, location: &G, name: &str) -> Result<DataContainer<B>>
    where
        I: Iterator<Item = Self>,
        B: Backend,
        G: GroupOp<B>,
    {
        let mut iter = iter.peekable();
        let dtype = peek_scalar_type(&mut iter)?;
        macro_rules! fun {
            ($ty:ty) => {
                iter.map(TryInto::try_into)
                    .process_results(|x| CsMatI::<$ty, T, u64>::write_by_chunk(x, location, name))?
            };
        }
        crate::macros::dyn_match!(dtype, ScalarType, fun)
    }
}

impl<N: BackendData + std::fmt::Debug, T: BackendData + SpIndex + num::Integer + num::FromPrimitive>
    ArrayChunk for CsMatI<N, T, u64>
{
    fn write_by_chunk<B, G, I>(iter: I, location: &G, name: &str) -> Result<DataContainer<B>>
    where
        I: Iterator<Item = Self>,
        B: Backend,
        G: GroupOp<B>,
    {
        let mut iter = iter.peekable();
        // An empty iterator writes an empty CSR matrix.
        let is_csr = iter.peek().is_none_or(sprs::CsMatBase::is_csr);
        let mut writer = CompressedWriter::new(location, name, is_csr)?;
        for mat in iter {
            if mat.is_csr() != is_csr {
                bail!("All matrices must have the same layout for now!");
            }
            let (outer, inner) = if is_csr {
                (mat.rows(), mat.cols())
            } else {
                (mat.cols(), mat.rows())
            };
            let indptr = mat.indptr();
            writer.add(outer, inner, &indptr.to_proper(), mat.indices(), mat.data())?;
        }
        writer.finish()
    }
}

/// Writes CSR or CSC chunks stacked along the outer (compressed) axis.
struct CompressedWriter<B: Backend, N> {
    group: B::Group,
    is_csr: bool,
    // i64 like anndata, since nnz is only known at the end
    indptr: ExtendableDataset<B, i64>,
    indices: IndexWriter<B>,
    data: ExtendableDataset<B, N>,
    num_outer: usize,
    num_inner: Option<usize>,
    nnz: u64,
    workspace: Vec<i64>,
}

impl<B: Backend, N: BackendData> CompressedWriter<B, N> {
    fn new<G: GroupOp<B>>(location: &G, name: &str, is_csr: bool) -> Result<Self> {
        let format = if is_csr { "csr" } else { "csc" };
        let mut group = location.new_group(name)?;
        group.new_json_attrs(&[
            ("encoding-type", format!("{format}_matrix").into()),
            ("encoding-version", "0.1.0".into()),
            ("h5sparse_format", format.into()),
        ])?;
        Ok(Self {
            indptr: ExtendableDataset::with_capacity(&group, "indptr", GROWING_ROWS.into())?,
            indices: IndexWriter::Empty,
            data: ExtendableDataset::with_capacity(&group, "data", GROWING_ROWS.into())?,
            group,
            is_csr,
            num_outer: 0,
            num_inner: None,
            nnz: 0,
            workspace: Vec::new(),
        })
    }

    /// Append a chunk with `outer` lanes; its `indptr` must start at 0.
    fn add<T: SpIndex>(
        &mut self,
        outer: usize,
        inner: usize,
        indptr: &[u64],
        indices: &[T],
        data: &[N],
    ) -> Result<()> {
        if *self.num_inner.get_or_insert(inner) != inner {
            bail!(
                "All matrices must have the same number of {}",
                if self.is_csr { "columns" } else { "rows" }
            );
        }
        self.num_outer += outer;
        self.workspace.clear();
        for &x in &indptr[..indptr.len() - 1] {
            self.workspace.push(i64::try_from(x + self.nnz)?);
        }
        self.indptr.extend(0, ArrayView1::from(&self.workspace))?;
        self.nnz += indptr.last().copied().unwrap_or(0);
        self.data.extend(0, ArrayView1::from(data))?;
        self.indices.add(&self.group, inner, indices)
    }

    fn finish(mut self) -> Result<DataContainer<B>> {
        self.indptr
            .extend(0, ArrayView1::from(&[i64::try_from(self.nnz)?]))?;
        self.indptr.finish()?;
        self.indices.finish(&self.group)?;
        self.data.finish()?;
        let (outer, inner) = (self.num_outer as u64, self.num_inner.unwrap_or(0) as u64);
        let shape = if self.is_csr {
            [outer, inner]
        } else {
            [inner, outer]
        };
        self.group.new_attr("shape", shape.as_slice())?;
        Ok(DataContainer::Group(self.group))
    }
}
