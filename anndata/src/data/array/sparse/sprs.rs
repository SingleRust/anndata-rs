use std::collections::HashMap;
use std::ops::Range;

use anyhow::{Context, bail, ensure};
use itertools::Itertools;
use ndarray::Ix1;
use num::ToPrimitive;
use rayon::prelude::*;
use sprs::{CompressedStorage, CsMatI, SpIndex};

use crate::data::utils::to_usize;
use crate::{
    HasShape, Readable, ReadableArray, Selectable, Writable, WritableArray,
    backend::{
        AttributeOp, Backend, BackendData, DataContainer, DataType, DatasetOp, GroupOp,
        advise_huge_pages, block_ranges, cast_block_rows, get_default_write_config, run_isolated,
    },
    data::{
        ArrayData, CsrNonCanonical, Element, MetaData, SelectInfo, SelectInfoBounds,
        SelectInfoElem, SelectInfoElemBounds, Shape, Stackable,
    },
};

pub(super) fn read_indices<
    B: Backend,
    D: DatasetOp<B>,
    T: BackendData + SpIndex + num::FromPrimitive,
>(
    dataset: &D,
) -> anyhow::Result<Vec<T>> {
    read_indices_slice(dataset, SelectInfo::full_slice(1).as_ref())
}

/// Read an integer dataset as `T`, casting if it is stored with another integer type.
pub(super) fn read_indices_slice<
    B: Backend,
    D: DatasetOp<B>,
    T: BackendData + SpIndex + num::FromPrimitive,
    S: AsRef<SelectInfoElem>,
>(
    dataset: &D,
    selection: &[S],
) -> anyhow::Result<Vec<T>> {
    let dtype = dataset.dtype()?;
    ensure!(
        dtype.is_integer(),
        "Unsupported index type {dtype}, expected integers"
    );
    Ok(dataset
        .read_array_slice_cast::<T, Ix1, _>(selection)?
        .into_raw_vec_and_offset()
        .0)
}

/// Same for ranges, one after the other.
fn read_indices_ranges<
    B: Backend,
    D: DatasetOp<B> + Sync,
    T: BackendData + SpIndex + num::FromPrimitive,
>(
    dataset: &D,
    ranges: &[Range<usize>],
) -> anyhow::Result<Vec<T>> {
    let dtype = dataset.dtype()?;
    ensure!(
        dtype.is_integer(),
        "Unsupported index type {dtype}, expected integers"
    );
    dataset.read_ranges_cast(ranges)
}

/// Smaller matrices are checked on the calling thread.
const MIN_PARALLEL_NNZ: usize = 128 * 1024;

struct CompressedParts<N, T> {
    storage: CompressedStorage,
    shape: (usize, usize),
    indptr: Vec<u64>,
    indices: Vec<T>,
    data: Vec<N>,
}

impl<N, T: SpIndex> CompressedParts<N, T> {
    /// Lengths of the minor and major axis.
    fn dims(&self) -> (usize, usize) {
        match self.storage {
            CompressedStorage::CSR => (self.shape.1, self.shape.0),
            CompressedStorage::CSC => (self.shape.0, self.shape.1),
        }
    }

    /// Check everything but the indices.
    fn check_offsets(&self) -> anyhow::Result<()> {
        let (_, outer) = self.dims();
        let (indptr, indices) = (&self.indptr, &self.indices);

        if self.data.len() != indices.len() {
            bail!("data and indices have different sizes");
        }
        let expected_indptr_len = outer
            .checked_add(1)
            .context("sparse matrix outer dimension is too large")?;
        if indptr.len() != expected_indptr_len {
            bail!("indptr length does not match sparse matrix shape");
        }
        // Like scipy: `read_select` treats indptr values as absolute positions in data.
        if indptr[0] != 0 {
            bail!("indptr must start at 0");
        }
        if !indptr.windows(2).all(|x| x[0] <= x[1]) {
            bail!("indptr values are not sorted");
        }
        if usize::try_from(indptr[indptr.len() - 1]) != Ok(indices.len()) {
            bail!("indices length and indptr nnz do not match");
        }
        Ok(())
    }

    /// Check everything `sprs` relies on.
    #[expect(clippy::needless_bitwise_bool, reason = "vectorised")]
    fn check(&self) -> anyhow::Result<()> {
        self.check_offsets()?;
        let (inner, _) = self.dims();
        let (indptr, indices) = (&self.indptr, &self.indices);
        if T::try_from_usize(inner).is_none() {
            bail!("index type is not large enough for this matrix");
        }

        let check_run = |range: &[u64]| {
            let run = &indices[to_usize(range[0])..to_usize(range[1])];
            let (Some(first), Some(last)) = (run.first(), run.last()) else {
                return Ok(());
            };
            // No early exit, so that it is vectorised.
            let sorted = run
                .iter()
                .zip(&run[1..])
                .fold(true, |ok, (a, b)| ok & (a < b));
            if !sorted {
                bail!("sparse matrix indices are not sorted");
            }
            // Sorted, so the ends are enough.
            let in_range = |x: &T| x.try_index().is_some_and(|x| x < inner);
            if !in_range(first) || !in_range(last) {
                bail!("index value is out of range for the sparse matrix inner dimension");
            }
            Ok(())
        };
        if indices.len() < MIN_PARALLEL_NNZ {
            indptr.windows(2).try_for_each(check_run)
        } else {
            run_isolated(|| indptr.par_windows(2).try_for_each(check_run))
        }
    }

    /// Validate and convert. Returns the arrays if not canonical.
    fn try_into_matrix(self) -> Result<CsMatI<N, T, u64>, (Self, anyhow::Error)> {
        if let Err(err) = self.check() {
            return Err((self, err));
        }
        // SAFETY: `check` covers the same rules as sprs' own validation.
        Ok(unsafe {
            CsMatI::new_unchecked(
                self.storage,
                self.shape,
                self.indptr,
                self.indices,
                self.data,
            )
        })
    }
}

impl<N: BackendData, T: BackendData + SpIndex> CompressedParts<N, T> {
    /// Validate and convert. Unsorted CSC is sorted, as there is no type for it.
    fn into_matrix(mut self) -> anyhow::Result<CsMatI<N, T, u64>> {
        self = match self.try_into_matrix() {
            Ok(matrix) => return Ok(matrix),
            Err((parts, _)) if parts.storage == CompressedStorage::CSC => parts,
            Err((_, error)) => return Err(error),
        };
        self.check_offsets()?;
        for range in self.indptr.windows(2) {
            let range = to_usize(range[0])..to_usize(range[1]);
            let indices = &mut self.indices[range.clone()];
            if !indices.is_sorted() {
                let data = &mut self.data[range];
                let mut run: Vec<_> = indices.iter().copied().zip(data.iter().cloned()).collect();
                run.sort_by_key(|x| x.0);
                for ((index, value), new) in indices.iter_mut().zip(data).zip(run) {
                    (*index, *value) = new;
                }
            }
        }
        self.try_into_matrix().map_err(|(_, e)| e)
    }

    /// For CSR with unsorted or duplicate indices. Anything else is an error.
    #[expect(clippy::needless_bitwise_bool, reason = "vectorised")]
    fn into_noncanonical(self) -> anyhow::Result<CsrNonCanonical<N>> {
        const BLOCK: usize = 64 * 1024;
        self.check_offsets()?;
        let (rows, cols) = self.shape;
        let mut indices = vec![0u64; self.indices.len()];
        advise_huge_pages(&indices);
        let widen = |(wide, narrow): (&mut [u64], &[T])| {
            wide.iter_mut().zip(narrow).fold(true, |ok, (wide, x)| {
                let x = x.try_index().unwrap_or(usize::MAX);
                *wide = x as u64;
                ok & (x < cols)
            })
        };
        let in_range = if indices.len() < MIN_PARALLEL_NNZ {
            widen((&mut indices, &self.indices))
        } else {
            run_isolated(|| {
                let wide = indices.par_chunks_mut(BLOCK);
                wide.zip(self.indices.par_chunks(BLOCK)).all(widen)
            })
        };
        if !in_range {
            bail!("cannot read csr matrix: column index is out of range");
        }
        Ok(CsrNonCanonical::new_unchecked(
            rows,
            cols,
            self.indptr,
            indices,
            self.data,
        ))
    }
}

impl<N, T: SpIndex> HasShape for CsMatI<N, T, u64> {
    fn shape(&self) -> Shape {
        let rows = self.rows();
        let cols = self.cols();
        vec![rows, cols].into()
    }
}

impl<N: BackendData, T: BackendData + SpIndex> Element for CsMatI<N, T, u64> {
    fn data_type(&self) -> crate::backend::DataType {
        let (dtype, index_dtype) = (N::DTYPE, T::DTYPE);
        if self.is_csr() {
            DataType::CsrMatrix { dtype, index_dtype }
        } else {
            DataType::CscMatrix { dtype, index_dtype }
        }
    }

    fn metadata(&self) -> crate::data::MetaData {
        let mut metadata = HashMap::new();

        metadata.insert("shape".to_string(), HasShape::shape(self).into());
        let mtx_type = if self.is_csc() {
            "csc_matrix"
        } else {
            "csr_matrix"
        };
        MetaData::new(mtx_type, "0.1.0", Some(metadata))
    }
}

/// Upper bound on the dense minor-axis lookup table, in entries. Caps the
/// transient allocation at 16 MiB; wider minor axes fall back to hashing.
const MAX_DENSE_MINOR_LOOKUP: usize = 1 << 22;

/// Sentinel marking a minor index that is not part of the selection.
const NOT_SELECTED: u32 = u32::MAX;

/// Maps an original minor-axis index onto its position(s) in the selection.
enum MinorLookup {
    /// Dense table indexed directly by the original minor index. Only built for
    /// duplicate-free selections, so each source index yields at most one
    /// output position and no inner container is needed.
    Dense(Vec<u32>),
    /// Fallback for selections that repeat an index, and for minor axes too
    /// wide to justify a dense table.
    Sparse(HashMap<usize, smallvec::SmallVec<[usize; 1]>>),
}

impl MinorLookup {
    /// Builds the lookup, preferring the dense table when it is both bounded in
    /// size and small enough to be amortised over the nonzeros being scanned.
    fn build(bounds: &SelectInfoElemBounds, minor_dim: usize, nnz_scanned: usize) -> Self {
        let sel_len = bounds.len();
        let dense_is_worthwhile = minor_dim <= MAX_DENSE_MINOR_LOOKUP
            && sel_len < NOT_SELECTED as usize
            && minor_dim <= 4 * nnz_scanned.max(sel_len).max(1024);

        if dense_is_worthwhile {
            let mut table = vec![NOT_SELECTED; minor_dim];
            let mut duplicated = false;
            for (pos, idx) in bounds.iter().enumerate() {
                if table[idx] != NOT_SELECTED {
                    duplicated = true;
                    break;
                }
                #[allow(clippy::cast_possible_truncation, reason = "sel_len < NOT_SELECTED")]
                {
                    table[idx] = pos as u32;
                }
            }
            if !duplicated {
                return Self::Dense(table);
            }
        }

        let mut map: HashMap<usize, smallvec::SmallVec<[usize; 1]>> = HashMap::new();
        for (pos, idx) in bounds.iter().enumerate() {
            map.entry(idx).or_default().push(pos);
        }
        Self::Sparse(map)
    }
}

/// Estimates how many nonzeros a minor-axis selection will keep, assuming they
/// are spread evenly across the axis.
///
/// Used only to size the output buffers: without it they grow from empty and
/// pay a reallocation and copy at every doubling. The estimate is deliberately
/// capped at `nnz_scanned` — the true upper bound for a duplicate-free
/// selection — so a skewed matrix cannot inflate the allocation.
fn estimate_output_nnz(nnz_scanned: usize, sel_len: usize, minor_dim: usize) -> usize {
    if minor_dim == 0 || sel_len == 0 {
        return 0;
    }
    let expected = (nnz_scanned as u128 * sel_len as u128 / minor_dim as u128) as usize;
    // An eighth of headroom absorbs mild non-uniformity without a second grow.
    expected
        .saturating_add(expected / 8)
        .saturating_add(64)
        .min(nnz_scanned)
}

/// Releases estimate-driven over-allocation once the true size is known.
///
/// [`estimate_output_nnz`] assumes an even spread; a skewed matrix can leave a
/// selection result holding materially more memory than it uses, and these
/// buffers are handed straight to the caller. Only shrinks when the slack is
/// both proportionally and absolutely large, so the common well-estimated case
/// does not pay for a reallocation.
fn shrink_if_slack<T>(vec: &mut Vec<T>) {
    const MIN_SLACK_BYTES: usize = 1 << 20;
    let slack = vec.capacity() - vec.len();
    if slack > vec.len() / 4 && slack * size_of::<T>() > MIN_SLACK_BYTES {
        vec.shrink_to_fit();
    }
}

/// Debug-only structural check on the arrays produced by [`select_compressed`].
///
/// The release path constructs the matrix without validation because selection
/// preserves the invariants of a well-formed input; this keeps the test suite
/// honest about that claim without paying for it in release builds.
#[cfg(debug_assertions)]
fn assert_valid_compressed<T: SpIndex + ToPrimitive>(
    indptr: &[u64],
    indices: &[T],
    n_major: usize,
    minor_dim: usize,
) {
    assert_eq!(
        indptr.len(),
        n_major + 1,
        "indptr length must be n_major + 1"
    );
    assert_eq!(indptr[0], 0, "indptr must start at 0");
    assert_eq!(
        to_usize(*indptr.last().expect("indptr length was checked")),
        indices.len(),
        "indptr must end at nnz"
    );
    for slot in 0..n_major {
        let (start, end) = (to_usize(indptr[slot]), to_usize(indptr[slot + 1]));
        assert!(start <= end, "indptr must be non-decreasing");
        let mut prev: Option<usize> = None;
        for idx in &indices[start..end] {
            let idx = idx.to_usize().expect("validated indices fit into usize");
            assert!(idx < minor_dim, "minor index out of bounds");
            if let Some(p) = prev {
                assert!(p < idx, "minor indices must be strictly increasing");
            }
            prev = Some(idx);
        }
    }
}

/// Source nonzero ranges of the selected major slots, in output order.
fn slot_ranges<'a>(
    indptr: &'a [u64],
    major_bounds: &'a SelectInfoElemBounds,
) -> impl Iterator<Item = Range<usize>> + 'a {
    (0..major_bounds.len()).map(move |i| {
        let slot = major_bounds.index(i);
        to_usize(indptr[slot])..to_usize(indptr[slot + 1])
    })
}

/// Builds the output arrays, calling `emit` once per selected slot to append
/// that slot's entries; `capacity` sizes the index and data buffers.
fn build_compressed<T, N>(
    indptr: &[u64],
    major_bounds: &SelectInfoElemBounds,
    capacity: usize,
    mut emit: impl FnMut(Range<usize>, &mut Vec<T>, &mut Vec<N>),
) -> (Vec<u64>, Vec<T>, Vec<N>) {
    let mut new_indptr = Vec::with_capacity(major_bounds.len() + 1);
    new_indptr.push(0u64);
    let mut new_indices = Vec::with_capacity(capacity);
    let mut new_data = Vec::with_capacity(capacity);
    for range in slot_ranges(indptr, major_bounds) {
        emit(range, &mut new_indices, &mut new_data);
        new_indptr.push(new_indices.len() as u64);
    }
    shrink_if_slack(&mut new_indices);
    shrink_if_slack(&mut new_data);
    (new_indptr, new_indices, new_data)
}

/// Sorts the entries of a slot by position. Marking the positions and reading them in order
/// takes no comparisons, so it is several times faster for slots with many entries.
struct PositionSorter {
    /// A bit for each position, all 0 between slots.
    marks: Vec<u64>,
    /// Where the value of a marked position is.
    sources: Vec<usize>,
}

impl PositionSorter {
    fn new(n_positions: usize) -> Self {
        Self {
            marks: vec![0; n_positions.div_ceil(64)],
            sources: vec![0; n_positions],
        }
    }

    fn sort(&mut self, entries: &mut [(usize, usize)]) {
        // All marks have to be read
        if entries.len() < self.marks.len() / 8 {
            entries.sort_unstable();
            return;
        }
        let mut is_unique = true;
        for &(position, source) in entries.iter() {
            let (mark, bit) = (&mut self.marks[position / 64], 1 << (position % 64));
            is_unique &= *mark & bit == 0;
            *mark |= bit;
            self.sources[position] = source;
        }
        if !is_unique {
            self.marks.fill(0);
            entries.sort_unstable();
            return;
        }
        let mut entries = entries.iter_mut();
        for (i, mark) in self.marks.iter_mut().enumerate() {
            let mut bits = std::mem::take(mark);
            while bits != 0 {
                let position = i * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let entry = entries.next().expect("as many entries as marks");
                *entry = (position, self.sources[position]);
            }
        }
    }
}

/// Selects along the minor axis through a lookup from an original minor
/// index to its output position(s).
///
/// Generic over `positions` so each [`MinorLookup`] variant gets its own
/// monomorphised loop. A monotonic selection (without `sorter`) emits already-sorted
/// runs; otherwise each slot is gathered into a workspace and sorted.
fn select_by_lookup<N, T, I>(
    indptr: &[u64],
    indices: &[T],
    data: &[N],
    major_bounds: &SelectInfoElemBounds,
    capacity: usize,
    mut sorter: Option<PositionSorter>,
    positions: impl Fn(usize) -> I,
) -> (Vec<u64>, Vec<T>, Vec<N>)
where
    N: Clone,
    T: SpIndex,
    I: IntoIterator<Item = usize>,
{
    // With the position in `data`
    let mut workspace: Vec<(usize, usize)> = Vec::new();
    build_compressed(
        indptr,
        major_bounds,
        capacity,
        |range, new_indices, new_data| {
            if let Some(sorter) = &mut sorter {
                workspace.clear();
                for j in range {
                    let positions = positions(indices[j].index()).into_iter();
                    workspace.extend(positions.map(|pos| (pos, j)));
                }
                sorter.sort(&mut workspace);
                new_indices.extend(workspace.iter().map(|x| -> T { SpIndex::from_usize(x.0) }));
                new_data.extend(workspace.iter().map(|x| data[x.1].clone()));
            } else {
                for j in range {
                    for pos in positions(indices[j].index()) {
                        new_indices.push(SpIndex::from_usize(pos));
                        new_data.push(data[j].clone());
                    }
                }
            }
        },
    )
}

/// Selects along the major (outer) and minor (inner) axes of a compressed
/// matrix, returning the raw arrays for the result.
///
/// Shared by the CSR and CSC branches of [`Selectable`]: the two differ only in
/// which of rows/columns plays the major role. Output slots keep their source
/// ordering, so a structurally valid input yields a structurally valid result.
///
/// `minor_sorted` says whether minor indices are sorted within each slot.
/// Non-canonical matrices pass `false`, which skips the binary-search path.
pub(super) fn select_compressed<N, T>(
    indptr: &[u64],
    indices: &[T],
    data: &[N],
    minor_dim: usize,
    major_bounds: &SelectInfoElemBounds,
    minor_bounds: &SelectInfoElemBounds,
    minor_sorted: bool,
) -> (Vec<u64>, Vec<T>, Vec<N>)
where
    N: Clone,
    T: SpIndex,
{
    // Exact nonzero count across the selected slots. Doubles as the allocation
    // size for whole-slot selections and as the amortisation budget for the
    // dense lookup table.
    let nnz_scanned: usize = slot_ranges(indptr, major_bounds).map(|r| r.len()).sum();

    // Whole slots: copy each selected run verbatim.
    if minor_bounds.is_full(minor_dim) {
        return build_compressed(
            indptr,
            major_bounds,
            nnz_scanned,
            |range, new_indices, new_data| {
                new_indices.extend_from_slice(&indices[range.clone()]);
                new_data.extend_from_slice(&data[range]);
            },
        );
    }

    // Contiguous ascending range: the minor indices within a slot are sorted, so
    // binary search bounds the run instead of testing every nonzero.
    if let SelectInfoElemBounds::Slice(range) = minor_bounds
        && range.step == 1
        && minor_sorted
    {
        let (lo, hi) = (range.start, range.end);
        let estimate = estimate_output_nnz(nnz_scanned, hi.saturating_sub(lo), minor_dim);
        return build_compressed(
            indptr,
            major_bounds,
            estimate,
            |slot, new_indices, new_data| {
                let run = &indices[slot.clone()];
                let from = slot.start + run.partition_point(|x| x.index() < lo);
                let to = slot.start + run.partition_point(|x| x.index() < hi);
                new_indices.extend(
                    indices[from..to]
                        .iter()
                        .map(|x| -> T { SpIndex::from_usize(x.index() - lo) }),
                );
                new_data.extend_from_slice(&data[from..to]);
            },
        );
    }

    let estimate = estimate_output_nnz(nnz_scanned, minor_bounds.len(), minor_dim);
    let sorted = minor_bounds.is_monotonic();
    let sorter = (!sorted).then(|| PositionSorter::new(minor_bounds.len()));
    match MinorLookup::build(minor_bounds, minor_dim, nnz_scanned) {
        // Duplicate-free, so at most one output per source nonzero.
        MinorLookup::Dense(table) => select_by_lookup(
            indptr,
            indices,
            data,
            major_bounds,
            estimate,
            sorter,
            |idx| {
                let pos = table[idx];
                (pos != NOT_SELECTED).then_some(pos as usize)
            },
        ),
        MinorLookup::Sparse(map) => select_by_lookup(
            indptr,
            indices,
            data,
            major_bounds,
            estimate,
            sorter,
            |idx| map.get(&idx).into_iter().flatten().copied(),
        ),
    }
}

impl<N: BackendData, T: BackendData + SpIndex + ToPrimitive + num::Integer + num::FromPrimitive>
    Selectable for CsMatI<N, T, u64>
{
    fn select(&self, info: &SelectInfoBounds) -> Self {
        let rows = self.rows();
        let cols = self.cols();
        let (row_bounds, col_bounds) = (&info.as_ref()[0], &info.as_ref()[1]);
        let indptr = self.indptr();
        let indptr = indptr.to_proper();
        let shape = (row_bounds.len(), col_bounds.len());

        // The major axis is rows for CSR and columns for CSC; the selection
        // logic is otherwise identical.
        let (storage, minor_dim, major_bounds, minor_bounds) = if self.is_csr() {
            (CompressedStorage::CSR, cols, row_bounds, col_bounds)
        } else {
            (CompressedStorage::CSC, rows, col_bounds, row_bounds)
        };

        let (new_indptr, new_indices, new_data) = select_compressed(
            &indptr,
            self.indices(),
            self.data(),
            minor_dim,
            major_bounds,
            minor_bounds,
            true,
        );

        #[cfg(debug_assertions)]
        assert_valid_compressed(
            &new_indptr,
            &new_indices,
            major_bounds.len(),
            minor_bounds.len(),
        );

        // SAFETY: `self` is a well-formed compressed matrix, and selection
        // preserves that: slots keep their ascending minor order (restored by
        // sorting when the selection is not monotonic), distinct selection
        // positions map to distinct output indices, and every emitted index is
        // a selection position and so below `minor_bounds.len()`. Checked in
        // debug builds by `assert_valid_compressed` above.
        unsafe { CsMatI::new_unchecked(storage, shape, new_indptr, new_indices, new_data) }
    }
}

impl<N: BackendData + std::fmt::Debug, T: BackendData + SpIndex + num::Integer + num::FromPrimitive>
    Stackable for CsMatI<N, T, u64>
{
    fn vstack<I: Iterator<Item = Self>>(mut iter: I) -> anyhow::Result<Self> {
        fn check<N, T: SpIndex>(m: &CsMatI<N, T, u64>, n_cols: usize) -> anyhow::Result<()> {
            ensure!(m.is_csr(), "vstack is only implemented for CSR matrices");
            ensure!(
                m.cols() == n_cols,
                "Cannot vstack matrices with different number of columns"
            );
            ensure!(
                m.indptr().as_slice().is_some(),
                "vstack can only handle contiguous indptr"
            );
            Ok(())
        }

        let first = iter.next().context("Empty iterator")?;
        let (mut n_rows, n_cols) = first.shape();
        check(&first, n_cols)?;
        let (mut indptr, mut indices, mut data) = first.into_raw_storage();
        for m in iter {
            check(&m, n_cols)?;
            n_rows += m.rows();
            let start = indices.len() as u64;
            let (new_indptr, new_indices, new_data) = m.into_raw_storage();
            indptr.extend(new_indptr[1..].iter().map(|x| start + x));
            indices.extend_from_slice(&new_indices);
            data.extend_from_slice(&new_data);
        }
        // SAFETY: the rows of valid matrices with as many columns.
        Ok(unsafe {
            CsMatI::new_unchecked(
                CompressedStorage::CSR,
                (n_rows, n_cols),
                indptr,
                indices,
                data,
            )
        })
    }
}

impl<N: BackendData, T: BackendData + SpIndex> Writable for CsMatI<N, T, u64> {
    fn write<B: crate::Backend, G: crate::backend::GroupOp<B>>(
        &self,
        location: &G,
        name: &str,
    ) -> anyhow::Result<crate::backend::DataContainer<B>> {
        let mut group = location.new_group(name)?;

        self.metadata().save(&mut group)?;
        group.new_array_dataset("data", self.data().into(), get_default_write_config())?;

        write_indptr_indices::<B, _>(
            &group,
            self.indptr()
                .as_slice()
                .context("can only write contiguous indptr")?,
            self.indices(),
            self.rows().max(self.cols()),
        )?;
        Ok(crate::backend::DataContainer::Group(group))
    }
}

/// Write `indptr` and `indices` with one dtype, narrowed like scipy's `get_index_dtype`:
/// `i32` if the largest dimension and `nnz` fit in it, `i64` otherwise.
pub(super) fn write_indptr_indices<B: Backend, I: BackendData + SpIndex>(
    group: &B::Group,
    indptr: &[u64],
    indices: &[I],
    max_dim: usize,
) -> anyhow::Result<()> {
    let fits = |n: usize| i32::try_from(n).is_ok();
    let nnz = indptr.last().map_or(0, |&n| n.index());
    if fits(max_dim) && fits(nnz) {
        write_as::<B, _, i32>(group, "indptr", indptr)?;
        write_as::<B, _, i32>(group, "indices", indices)
    } else {
        write_as::<B, _, i64>(group, "indptr", indptr)?;
        write_as::<B, _, i64>(group, "indices", indices)
    }
}

/// Write `data` as `J`, without a copy if it already is. The caller checks that it fits.
fn write_as<B: Backend, I: BackendData + SpIndex, J: BackendData + num::FromPrimitive>(
    group: &B::Group,
    name: &str,
    data: &[I],
) -> anyhow::Result<()> {
    let config = get_default_write_config();
    if I::DTYPE == J::DTYPE {
        group.new_array_dataset(name, data.into(), config)?;
        return Ok(());
    }
    // Convert one storage block (a Zarr shard) at a time, so only a block is ever copied.
    let config = config.for_shape(&[data.len()]);
    let dataset = group.new_empty_dataset::<J>(name, &data.len().into(), config)?;
    let block = cast_block_rows(dataset.write_block_shape(), 1);
    for range in block_ranges(0..data.len(), block) {
        let chunk: Vec<J> = data[range.clone()]
            .iter()
            .map(|x| J::from_usize(x.index()).context("index does not fit into the narrowed dtype"))
            .try_collect()?;
        dataset.write_array_slice(
            ndarray::Array1::from(chunk).into(),
            &[SelectInfoElem::from(range)],
        )?;
    }
    Ok(())
}

fn read_parts<B: Backend, N: BackendData, T: BackendData + SpIndex + num::FromPrimitive>(
    container: &DataContainer<B>,
) -> anyhow::Result<CompressedParts<N, T>> {
    let group = container.as_group()?;
    let encoding: String = group.get_attr("encoding-type")?;
    let storage = match encoding.as_str() {
        "csr_matrix" => CompressedStorage::CSR,
        "csc_matrix" => CompressedStorage::CSC,
        _ => bail!("Cannot read CSMatI from container of type {encoding}"),
    };

    let shape: Vec<u64> = group.get_attr("shape")?;
    if shape.len() != 2 {
        bail!("sparse matrix shape must have length 2");
    }
    let data_ds = group.open_dataset("data")?;
    let indptr_ds = group.open_dataset("indptr")?;
    let indices_ds = group.open_dataset("indices")?;

    let (data, (indptr, indices)) = run_isolated(|| {
        rayon::join(
            || data_ds.read_array_cast::<N, Ix1>(),
            || {
                rayon::join(
                    || read_indices::<B, _, u64>(&indptr_ds),
                    || read_indices::<B, _, T>(&indices_ds),
                )
            },
        )
    });
    Ok(CompressedParts {
        storage,
        shape: (to_usize(shape[0]), to_usize(shape[1])),
        indptr: indptr?,
        indices: indices?,
        data: data?.into_raw_vec_and_offset().0,
    })
}

impl<N: BackendData, T: BackendData + SpIndex + num::FromPrimitive> Readable for CsMatI<N, T, u64> {
    fn read<B: crate::Backend>(container: &crate::backend::DataContainer<B>) -> anyhow::Result<Self>
    where
        Self: Sized,
    {
        read_parts::<B, N, T>(container)?.into_matrix()
    }
}

/// Read a CSR matrix, non-canonical if indices are unsorted or duplicate.
pub(crate) fn read_csr_any<B, N, T>(container: &DataContainer<B>) -> anyhow::Result<ArrayData>
where
    B: Backend,
    N: BackendData,
    T: BackendData + SpIndex + num::FromPrimitive,
    CsMatI<N, T, u64>: Into<ArrayData>,
    CsrNonCanonical<N>: Into<ArrayData>,
{
    match read_parts::<B, N, T>(container)?.try_into_matrix() {
        Ok(matrix) => Ok(matrix.into()),
        Err((parts, _)) => Ok(parts.into_noncanonical()?.into()),
    }
}

/// Same for a selection. Only selected rows are checked.
pub(crate) fn read_select_csr_any<B, N, T, S>(
    container: &DataContainer<B>,
    shape: &Shape,
    info: &[S],
) -> anyhow::Result<ArrayData>
where
    B: Backend,
    N: BackendData,
    T: BackendData + SpIndex + ToPrimitive + num::Integer + num::FromPrimitive,
    S: AsRef<SelectInfoElem>,
    CsMatI<N, T, u64>: Into<ArrayData>,
    CsrNonCanonical<N>: Into<ArrayData>,
{
    let full = SelectInfoElem::full();
    let rows = info.first().map_or(&full, AsRef::as_ref);
    let columns = info.get(1).map_or(&full, AsRef::as_ref);
    if rows.is_full() && columns.is_full() {
        return read_csr_any::<B, N, T>(container);
    }
    let rows = SelectInfoElemBounds::new(rows, shape[0])?;
    let parts = read_major::<B, N, T>(
        container,
        CompressedStorage::CSR,
        (shape[0], shape[1]),
        &rows,
    )?;
    let select = [&full, columns];
    Ok(match parts.try_into_matrix() {
        Ok(matrix) if columns.is_full() => matrix.into(),
        Ok(matrix) => matrix.try_select(&select)?.into(),
        Err((parts, _)) => {
            let matrix = parts.into_noncanonical()?;
            if columns.is_full() {
                matrix.into()
            } else {
                matrix.try_select(&select)?.into()
            }
        }
    })
}

/// Read selected rows (CSR) or columns (CSC).
fn read_major<B: Backend, N: BackendData, T: BackendData + SpIndex + num::FromPrimitive>(
    container: &DataContainer<B>,
    storage: CompressedStorage,
    shape: (usize, usize),
    selected: &SelectInfoElemBounds<'_>,
) -> anyhow::Result<CompressedParts<N, T>> {
    let group = container.as_group()?;
    let indptr_ds = group.open_dataset("indptr")?;
    let data_ds = group.open_dataset("data")?;
    let indices_ds = group.open_dataset("indices")?;

    let n_selected = selected.len();
    let mut rows = selected.to_ranges();
    for x in &mut rows {
        x.end += 1;
    }
    let offsets: Vec<u64> = read_indices_ranges::<B, _, _>(&indptr_ds, &rows)?;

    // Invalid offsets are caught later.
    let mut indptr = Vec::with_capacity(n_selected + 1);
    indptr.push(0);
    let mut nonzeros = Vec::with_capacity(rows.len());
    let (mut rest, mut nnz) = (offsets.as_slice(), 0_u64);
    for rows in rows {
        let (run, others) = rest
            .split_at_checked(rows.len())
            .context("missing indptr values")?;
        rest = others;
        let (&first, &last) = run.first().zip(run.last()).context("empty indptr")?;
        if last < first {
            bail!("indptr values are not sorted");
        }
        let offsets = run[1..].iter();
        indptr.extend(offsets.map(|x| nnz.wrapping_add(x.wrapping_sub(first))));
        nonzeros.push(to_usize(first)..to_usize(last));
        nnz += last - first;
    }

    let read_data = || data_ds.read_ranges_cast::<N>(&nonzeros);
    let read_indices = || read_indices_ranges::<B, _, T>(&indices_ds, &nonzeros);
    let (data, indices) = if to_usize(nnz) < B::MIN_PARALLEL_READ {
        (read_data(), read_indices())
    } else {
        run_isolated(|| rayon::join(read_data, read_indices))
    };
    let (data, indices) = (data?, indices?);

    let shape = match storage {
        CompressedStorage::CSR => (n_selected, shape.1),
        CompressedStorage::CSC => (shape.0, n_selected),
    };
    Ok(CompressedParts {
        storage,
        shape,
        indptr,
        indices,
        data,
    })
}

impl<N: BackendData, T: BackendData + SpIndex + ToPrimitive + num::Integer + num::FromPrimitive>
    ReadableArray for CsMatI<N, T, u64>
{
    fn get_shape<B: crate::Backend>(
        container: &crate::backend::DataContainer<B>,
    ) -> anyhow::Result<Shape> {
        Ok(container
            .as_group()?
            .get_attr::<Vec<usize>>("shape")?
            .into_iter()
            .collect())
    }

    fn read_select<B, S>(
        container: &crate::backend::DataContainer<B>,
        info: &[S],
    ) -> anyhow::Result<Self>
    where
        B: crate::Backend,
        S: AsRef<crate::data::SelectInfoElem>,
        Self: Sized,
    {
        let data_type = container.encoding_type()?;
        let (DataType::CsrMatrix { .. } | DataType::CscMatrix { .. }) = data_type else {
            bail!("Cannot read sparse matrix from group.")
        };

        let selection = [
            info.first()
                .map_or_else(SelectInfoElem::full, |x| x.as_ref().clone()),
            info.get(1)
                .map_or_else(SelectInfoElem::full, |x| x.as_ref().clone()),
        ];

        if selection.iter().all(SelectInfoElem::is_full) {
            return Self::read(container);
        }

        let shape = Self::get_shape(container)?;
        let (storage, major_axis) = if let DataType::CsrMatrix { .. } = data_type {
            (CompressedStorage::CSR, 0)
        } else {
            (CompressedStorage::CSC, 1)
        };
        let minor_axis = 1 - major_axis;
        let major_bounds = SelectInfoElemBounds::new(&selection[major_axis], shape[major_axis])?;
        let res = read_major::<B, N, T>(container, storage, (shape[0], shape[1]), &major_bounds)?
            .into_matrix()?;

        if selection[minor_axis].is_full() {
            Ok(res)
        } else {
            let mut minor_only = [SelectInfoElem::full(), SelectInfoElem::full()];
            minor_only[minor_axis] = selection[minor_axis].clone();
            res.try_select(&minor_only)
        }
    }
}

impl<N: BackendData, T: BackendData + SpIndex> WritableArray for &CsMatI<N, T, u64> {}
impl<N: BackendData, T: BackendData + SpIndex> WritableArray for CsMatI<N, T, u64> {}

impl<N: BackendData, T: BackendData + SpIndex> crate::data::data_traits::Indexable
    for CsMatI<N, T, u64>
{
    fn get(&self, index: &[usize]) -> Option<crate::data::DynScalar> {
        self.get(index[0], index[1]).map(BackendData::as_dyn)
    }
}

impl<N: BackendData + ToPrimitive, T: BackendData + SpIndex>
    crate::data::data_traits::ArrayArithmetic for CsMatI<N, T, u64>
{
    fn sum(&self) -> f64 {
        self.data()
            .iter()
            .map(|x| x.to_f64().expect("primitive numbers always convert to f64"))
            .sum()
    }

    fn sum_axis(&self, axis: usize) -> anyhow::Result<ndarray::ArrayD<f64>> {
        if axis > 1 {
            bail!("Axis {axis} out of bounds for 2D matrix");
        }
        // summing over the inner axis gives one value per outer lane, and vice versa
        let by_outer = (axis == 1) == self.is_csr();
        let mut sums = vec![0.0; if axis == 0 { self.cols() } else { self.rows() }];
        for (i, lane) in self.outer_iterator().enumerate() {
            for (j, val) in lane.iter() {
                sums[if by_outer { i } else { j }] += val
                    .to_f64()
                    .expect("primitive numbers always convert to f64");
            }
        }
        Ok(ndarray::Array1::from_vec(sums).into_dyn())
    }

    fn min(&self) -> f64 {
        self.data()
            .iter()
            .map(|x| x.to_f64().expect("primitive numbers always convert to f64"))
            .fold(f64::INFINITY, f64::min)
    }

    fn max(&self) -> f64 {
        self.data()
            .iter()
            .map(|x| x.to_f64().expect("primitive numbers always convert to f64"))
            .fold(f64::NEG_INFINITY, f64::max)
    }
}

#[cfg(test)]
#[allow(clippy::cast_precision_loss, reason = "arbitrary test data")]
mod sparse_tests {
    use super::*;
    use crate::data::CsrNonCanonical;
    use sprs::{CsMatI, TriMatI};

    #[test]
    fn test_vstack() {
        let m1: CsMatI<f64, u32, u64> =
            CsMatI::new((2, 3), vec![0, 1, 2], vec![0, 1], vec![1.0, 2.0]);
        let m2: CsMatI<f64, u32, u64> = CsMatI::new((1, 3), vec![0, 1], vec![2], vec![3.0]);

        let stacked = CsMatI::vstack(vec![m1.clone(), m2.clone()].into_iter()).unwrap();
        assert_eq!(stacked.rows(), 3);
        assert_eq!(stacked.cols(), 3);
        assert_eq!(stacked.nnz(), 3);
        assert_eq!(stacked.indptr().as_slice().unwrap(), &[0, 1, 2, 3]);
        assert_eq!(stacked.indices(), &[0, 1, 2]);
        assert_eq!(stacked.data(), &[1.0, 2.0, 3.0]);

        // Verify values
        for i in 0..2 {
            for j in 0..3 {
                assert_eq!(stacked.get(i, j), m1.get(i, j));
            }
        }
        for j in 0..3 {
            assert_eq!(stacked.get(2, j), m2.get(0, j));
        }
    }

    /// Deterministic test matrix with a mix of dense and empty rows.
    fn sample_csr(rows: usize, cols: usize) -> CsMatI<f64, i32, u64> {
        let mut indptr = vec![0u64];
        let mut indices = Vec::new();
        let mut data = Vec::new();
        for r in 0..rows {
            // Row 3 is deliberately empty; the rest use a shifting stride.
            if r % 4 != 3 {
                let mut row: Vec<usize> = (0..cols).filter(|c| (c + r) % 3 == 0).collect();
                row.sort_unstable();
                for c in row {
                    indices.push(i32::try_from(c).unwrap());
                    data.push((r * cols + c) as f64 + 0.5);
                }
            }
            indptr.push(indices.len() as u64);
        }
        CsMatI::new((rows, cols), indptr, indices, data)
    }

    /// Reference selection via a dense materialisation of the matrix.
    fn dense_select(m: &CsMatI<f64, i32, u64>, rows: &[usize], cols: &[usize]) -> Vec<Vec<f64>> {
        rows.iter()
            .map(|&r| {
                cols.iter()
                    .map(|&c| m.get(r, c).copied().unwrap_or(0.0))
                    .collect()
            })
            .collect()
    }

    fn assert_matches_dense(
        selected: &CsMatI<f64, i32, u64>,
        expected: &[Vec<f64>],
        n_cols: usize,
    ) {
        assert_eq!(selected.rows(), expected.len());
        assert_eq!(selected.cols(), n_cols);
        for (r, row) in expected.iter().enumerate() {
            for (c, &want) in row.iter().enumerate() {
                let got = selected.get(r, c).copied().unwrap_or(0.0);
                assert_eq!(got, want, "mismatch at ({r}, {c})");
            }
        }
    }

    /// Exercises every branch of `select_compressed` against a dense reference:
    /// full minor axis, contiguous range, monotonic gather, reversed
    /// (non-monotonic) gather, and a selection repeating an index.
    /// Also runs each case on a non-canonical copy whose rows are unsorted.
    #[test]
    fn test_select_matches_dense_reference() {
        let m = sample_csr(12, 9);
        let rows: Vec<usize> = vec![0, 1, 3, 5, 8, 11];

        let idx = |cols: Vec<usize>| (SelectInfoElem::Index(cols.clone()), cols);
        let cases: Vec<(&str, (SelectInfoElem, Vec<usize>))> = vec![
            ("full minor axis", idx((0..9).collect())),
            ("full slice", (SelectInfoElem::full(), (0..9).collect())),
            ("contiguous range", idx((2..7).collect())),
            (
                "contiguous slice",
                (SelectInfoElem::from(2..7), (2..7).collect()),
            ),
            ("monotonic gather", idx(vec![0, 2, 5, 8])),
            ("reversed", idx(vec![8, 5, 2, 0])),
            ("duplicated", idx(vec![1, 1, 4, 4, 4])),
            ("single column", idx(vec![6])),
            ("empty", idx(vec![])),
        ];

        // Reverse each row so minor indices are unsorted within their slot.
        let (indptr, mut indices, mut data) = m.clone().into_raw_storage();
        for w in indptr.windows(2) {
            let slot = to_usize(w[0])..to_usize(w[1]);
            indices[slot.clone()].reverse();
            data[slot].reverse();
        }
        let nc = CsrNonCanonical::from_csr_data(12, 9, indptr, indices, data).unwrap();

        for (label, (sel, cols)) in cases {
            let info = [SelectInfoElem::Index(rows.clone()), sel];
            let expected = dense_select(&m, &rows, &cols);

            let selected = m.try_select(&info).unwrap();
            assert_eq!(selected.cols(), cols.len(), "{label}: column count");
            assert_matches_dense(&selected, &expected, cols.len());

            let selected = TriMatI::from(&nc.try_select(&info).unwrap()).to_csr::<u64>();
            assert_matches_dense(&selected, &expected, cols.len());
        }
    }

    /// Short and long rows, which are sorted in different ways, also with values for the same place.
    #[test]
    fn test_select_in_another_order() {
        const N_COLS: usize = 3000;
        let mut state = 1_usize;
        let mut random = |n: usize| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) % n
        };
        for has_duplicates in [false, true] {
            let mut rows: Vec<Vec<(usize, usize)>> = Vec::new();
            for n in [0, 1, 4, 5, 6, 7, 100, 2000, 3, 1000] {
                let columns = (0..n).map(|_| random(N_COLS));
                let columns: Vec<_> = if has_duplicates {
                    columns.collect()
                } else {
                    let columns: std::collections::BTreeSet<_> = columns.collect();
                    columns.into_iter().collect()
                };
                rows.push(columns.into_iter().map(|x| (x, random(1000))).collect());
            }
            let ends = rows.iter().scan(0, |n, x| {
                *n += x.len() as u64;
                Some(*n)
            });
            let matrix = CsrNonCanonical::from_csr_data(
                rows.len(),
                N_COLS,
                std::iter::once(0).chain(ends).collect(),
                rows.iter().flatten().map(|x| x.0 as u64).collect(),
                rows.iter().flatten().map(|x| x.1).collect(),
            )
            .unwrap();
            let mut order: Vec<usize> = (0..N_COLS).collect();
            for i in (1..N_COLS).rev() {
                order.swap(i, random(i + 1));
            }
            for n_selected in [N_COLS, 700] {
                let order = &order[..n_selected];
                let found = matrix
                    .try_select(&[SelectInfoElem::full(), SelectInfoElem::from(order.to_vec())])
                    .unwrap();
                let (indptr, indices, values) = found.csr_data();
                for (i, row) in rows.iter().enumerate() {
                    let position =
                        |x: &(usize, usize)| Some((order.iter().position(|i| *i == x.0)?, x.1));
                    let mut expected: Vec<_> = row.iter().filter_map(position).collect();
                    expected.sort_by_key(|x| x.0);
                    let range = to_usize(indptr[i])..to_usize(indptr[i + 1]);
                    let indices = indices[range.clone()].iter().map(|x| to_usize(*x));
                    let found: Vec<_> = indices.zip(values[range].iter().copied()).collect();
                    assert_eq!(found, expected, "row {i}");
                }
            }
        }
    }

    /// A contiguous minor-axis slice takes the binary-search path; confirm it
    /// agrees with the equivalent explicit index list.
    #[test]
    fn test_select_contiguous_slice_matches_index_list() {
        let m = sample_csr(10, 12);
        let rows: Vec<usize> = vec![0, 2, 4, 6];
        let by_slice = m
            .try_select(&[
                SelectInfoElem::Index(rows.clone()),
                SelectInfoElem::from(3..9),
            ])
            .unwrap();
        let by_index = m
            .try_select(&[
                SelectInfoElem::Index(rows),
                SelectInfoElem::Index((3..9).collect()),
            ])
            .unwrap();
        assert_eq!(by_slice.indptr().as_slice(), by_index.indptr().as_slice());
        assert_eq!(by_slice.indices(), by_index.indices());
        assert_eq!(by_slice.data(), by_index.data());
    }

    /// CSC selection goes through the same routine with the axes swapped.
    #[test]
    fn test_select_csc_matches_csr() {
        let csr = sample_csr(10, 8);
        let csc = csr.to_other_storage();
        assert!(csc.is_csc());

        let rows: Vec<usize> = vec![1, 2, 6, 9];
        let cols: Vec<usize> = vec![5, 1, 7];
        let info = [
            SelectInfoElem::Index(rows.clone()),
            SelectInfoElem::Index(cols.clone()),
        ];

        let from_csr = csr.try_select(&info).unwrap();
        let from_csc = csc.try_select(&info).unwrap();
        assert!(from_csc.is_csc());
        assert_eq!(from_csc.shape(), from_csr.shape());

        let expected = dense_select(&csr, &rows, &cols);
        assert_matches_dense(&from_csr, &expected, cols.len());
        for (r, row) in expected.iter().enumerate() {
            for (c, &want) in row.iter().enumerate() {
                assert_eq!(from_csc.get(r, c).copied().unwrap_or(0.0), want);
            }
        }
    }

    /// The dense lookup is skipped when the minor axis dwarfs the work; the
    /// hashing fallback must produce identical output.
    #[test]
    fn test_select_wide_minor_axis_uses_fallback() {
        // 2 rows, a very wide minor axis, and only a handful of nonzeros, so
        // `MinorLookup::build` rejects the dense table.
        let cols = 50_000_000usize;
        let indptr = vec![0u64, 2, 3];
        let indices: Vec<i64> = vec![10, 40_000_000, 25_000_000];
        let data = vec![1.0f64, 2.0, 3.0];
        let m: CsMatI<f64, i64, u64> = CsMatI::new((2, cols), indptr, indices, data);

        let selected = m
            .try_select(&[
                SelectInfoElem::full(),
                SelectInfoElem::Index(vec![25_000_000, 10, 40_000_000]),
            ])
            .unwrap();
        assert_eq!(selected.shape(), (2, 3));
        assert_eq!(selected.get(0, 1).copied().unwrap_or(0.0), 1.0);
        assert_eq!(selected.get(0, 2).copied().unwrap_or(0.0), 2.0);
        assert_eq!(selected.get(1, 0).copied().unwrap_or(0.0), 3.0);

        // Non-canonical selection must not allocate per minor index either
        // (e.g. a genome-wide base matrix with ~3e9 columns).
        let cols = 1usize << 40;
        let nc = CsrNonCanonical::from_csr_data(
            2,
            cols,
            vec![0, 3, 4],
            vec![1i64 << 39, 10, 10, 25_000_000],
            vec![1.0f64, 2.0, 3.0, 4.0],
        )
        .unwrap();
        let full = nc.try_select(&[SelectInfoElem::Index(vec![1, 0]), SelectInfoElem::full()]);
        let (indptr, indices, data) = full.unwrap().disassemble();
        assert_eq!(indptr, [0, 1, 4]);
        assert_eq!(indices, [25_000_000, 1 << 39, 10, 10]);
        assert_eq!(data, [4.0, 1.0, 2.0, 3.0]);

        let gathered = nc
            .try_select(&[
                SelectInfoElem::full(),
                SelectInfoElem::Index(vec![10, 1 << 39]),
            ])
            .unwrap();
        let gathered = TriMatI::from(&gathered).to_csr::<u64>();
        assert_eq!(gathered.shape(), (2, 2));
        assert_eq!(gathered.nnz(), 2);
        assert_eq!(gathered.get(0, 0).copied(), Some(5.0)); // duplicates summed
        assert_eq!(gathered.get(0, 1).copied(), Some(1.0));
    }
}
