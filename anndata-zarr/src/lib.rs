use anndata::{
    backend::*,
    data::{DynArray, DynCowArray, SelectInfoBounds, SelectInfoElem, SelectInfoElemBounds, Shape},
};

use anyhow::{Result, bail};
use ndarray::{Array, ArrayD, ArrayView, CowArray, Dimension, IxDyn, SliceInfoElem};
use object_store::ObjectStore;
use std::num::NonZeroU64;
use std::{
    borrow::Cow,
    ops::{Deref, Index},
    path::{Path, PathBuf},
};
use std::{
    sync::{Arc, Mutex},
    vec,
};
use url::Url;
use zarrs::array::{
    ArrayShardedReadableExt, ArraySubset, ChunkShape, CodecOptions, Element, ElementOwned,
    FillValue, data_type,
};
use zarrs::filesystem::FilesystemStore;
use zarrs::group::Group;
use zarrs::metadata::FillValueMetadata;
use zarrs::metadata::v2::{ArrayMetadataV2, DataTypeMetadataV2, GroupMetadataV2, MetadataV2};
use zarrs::storage::{ReadableWritableListableStorageTraits, StoreKey, StorePrefix};
use zarrs_object_store::AsyncObjectStore;
use zarrs_storage::storage_adapter::async_to_sync::{
    AsyncToSyncBlockOn, AsyncToSyncStorageAdapter,
};

static RUNTIME: PerProcess<tokio::runtime::Runtime> = PerProcess::new();

struct TokioBlockOn;
impl AsyncToSyncBlockOn for TokioBlockOn {
    fn block_on<F: std::future::Future>(&self, future: F) -> F::Output {
        let new = || {
            tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
                .expect("Failed to create tokio runtime")
        };
        RUNTIME.get_or_init(new).block_on(future)
    }
}

/// The Zarr backend.
///
/// - Paths: local, `s3://`, `https://`.
/// - S3 and Azure settings: `AWS_*` and `AZURE_*` environment variables.
pub struct Zarr;

type Storage = Arc<dyn ReadableWritableListableStorageTraits>;

#[derive(Clone, Copy)]
enum Format {
    V2,
    V3,
}

#[derive(Clone)]
pub struct ZarrStore {
    inner: Storage,
    path: PathBuf,
    /// Set by `prepare_change`.
    format: Arc<Mutex<Option<Format>>>,
}

impl ZarrStore {
    fn new((inner, path): (Storage, PathBuf), format: Option<Format>) -> Self {
        let format = Arc::new(Mutex::new(format));
        Self {
            inner,
            path,
            format,
        }
    }

    /// Call before any change except to array values. Returns the format for new items.
    ///
    /// - Removes consolidated metadata, which Python trusts even if outdated.
    fn prepare_change(&self) -> Result<Format> {
        let mut format = self.format.lock().unwrap();
        if let Some(format) = *format {
            return Ok(format);
        }
        let v3 = StoreKey::new("zarr.json")?;
        let found = if let Some(root) = self.inner.get(&v3)? {
            let mut root: Value = serde_json::from_slice(&root)?;
            let fields = root.as_object_mut();
            if fields.is_some_and(|x| x.remove("consolidated_metadata").is_some()) {
                self.inner
                    .set(&v3, serde_json::to_vec_pretty(&root)?.into())?;
            }
            Format::V3
        } else if self.inner.get(&StoreKey::new(".zgroup")?)?.is_some() {
            Format::V2
        } else {
            Format::V3
        };
        self.inner.erase(&StoreKey::new(".zmetadata")?)?;
        *format = Some(found);
        Ok(found)
    }

    fn new_group_at(&self, path: &str) -> Result<ZarrGroup> {
        let group = match self.prepare_change()? {
            Format::V2 => {
                let metadata = GroupMetadataV2::new().into();
                Group::new_with_metadata(self.inner.clone(), path, metadata)?
            }
            Format::V3 => zarrs::group::GroupBuilder::new().build(self.inner.clone(), path)?,
        };
        group.store_metadata()?;
        Ok(ZarrGroup {
            group,
            store: self.clone(),
        })
    }

    fn new_dataset_at<T: BackendData>(
        &self,
        path: &str,
        shape: &Shape,
        config: WriteConfig,
    ) -> Result<ZarrDataset> {
        let format = self.prepare_change()?;
        let array = new_empty_array::<T>(self.inner.clone(), path, shape, config, format)?;
        array.store_metadata()?;
        let cache = zarrs::array::ArrayShardedReadableExtCache::new(&array);
        Ok(ZarrDataset {
            dataset: array,
            cache,
            store: self.clone(),
        })
    }
}

impl Deref for ZarrStore {
    type Target = Storage;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

pub struct ZarrGroup {
    group: Group<dyn ReadableWritableListableStorageTraits>,
    store: ZarrStore,
}

pub struct ZarrDataset {
    dataset: zarrs::array::Array<dyn ReadableWritableListableStorageTraits>,
    cache: zarrs::array::ArrayShardedReadableExtCache,
    store: ZarrStore,
}

/// Each chunk is a file or object.
fn items_per_chunk(dtype: ScalarType) -> usize {
    match dtype {
        ScalarType::String => 65_536,
        _ => 262_144,
    }
}

/// Equal parts of up to `items` items and 512 columns.
fn chunk_shape(shape: &[usize], mut items: usize) -> Vec<usize> {
    let mut chunk = vec![1; shape.len()];
    for (axis, &n) in shape.iter().enumerate().rev() {
        let max = if axis == 0 { items } else { items.min(512) };
        chunk[axis] = n.div_ceil(n.div_ceil(max).max(1)).max(1);
        items = (items / chunk[axis]).max(1);
    }
    chunk
}

fn is_remote(path: &Path) -> bool {
    let schemes = ["s3://", "http://", "https://"];
    path.to_str()
        .is_some_and(|x| schemes.iter().any(|y| x.starts_with(y)))
}

/// `AWS_*` and `AZURE_*` variables: credentials, region, endpoint.
fn remote_options() -> impl Iterator<Item = (String, String)> {
    std::env::vars_os()
        .filter_map(|(k, v)| Some((k.into_string().ok()?, v.into_string().ok()?)))
        .filter(|(k, _)| k.starts_with("AWS_") || k.starts_with("AZURE_"))
}

/// Delete an old store, but no other objects: the path can be a whole bucket.
fn clear_remote(store: &ZarrStore) -> Result<()> {
    for name in store.list()? {
        if store.exists(&name)? {
            store.delete(&name)?;
        }
    }
    for name in [".zgroup", ".zattrs", ".zmetadata"] {
        store.erase(&StoreKey::new(name)?)?;
    }
    Ok(())
}

fn get_storage<P: AsRef<Path>>(path: P) -> Result<(Storage, PathBuf)> {
    let path_str = path
        .as_ref()
        .to_str()
        .ok_or_else(|| anyhow::anyhow!("Invalid path"))?;
    if is_remote(path.as_ref()) {
        let url = Url::parse(path_str)?;
        let (store, prefix) = object_store::parse_url_opts(&url, remote_options())?;
        let rooted_store: Arc<dyn ObjectStore> =
            Arc::new(object_store::prefix::PrefixStore::new(store, prefix));
        let async_zarr_store = Arc::new(AsyncObjectStore::new(rooted_store));
        let sync_zarr_store = Arc::new(AsyncToSyncStorageAdapter::new(
            async_zarr_store,
            TokioBlockOn,
        ));
        Ok((sync_zarr_store, path.as_ref().to_path_buf()))
    } else {
        let inner = Arc::new(FilesystemStore::new(path.as_ref())?);
        Ok((inner, path.as_ref().to_path_buf()))
    }
}

impl Backend for Zarr {
    const NAME: &'static str = "zarr";

    type Store = ZarrStore;

    type Group = ZarrGroup;

    /// datasets contain arrays.
    type Dataset = ZarrDataset;

    fn new<P: AsRef<Path>>(path: P) -> Result<Self::Store> {
        let remote = is_remote(path.as_ref());
        if !remote && path.as_ref().try_exists()? {
            let metadata = std::fs::metadata(&path)?;
            if metadata.is_file() {
                std::fs::remove_file(&path)?;
            } else {
                std::fs::remove_dir_all(&path)?;
            }
        }

        let store = ZarrStore::new(get_storage(path)?, Some(Format::V3));
        if remote {
            clear_remote(&store)?;
        }
        store.new_group_at("/")?;
        Ok(store)
    }

    /// Opens a file as read-only, file must exist.
    fn open<P: AsRef<Path>>(path: P) -> Result<Self::Store> {
        Ok(ZarrStore::new(get_storage(path)?, None))
    }

    /// Opens a file as read/write, file must exist.
    fn open_rw<P: AsRef<Path>>(path: P) -> Result<Self::Store> {
        Ok(ZarrStore::new(get_storage(path)?, None))
    }

    fn chunk_shape(shape: &Shape, dtype: ScalarType) -> Shape {
        chunk_shape(shape.as_ref(), items_per_chunk(dtype)).into()
    }

    fn chunk_shape_for_blocks(block: &Shape, dtype: ScalarType) -> Shape {
        let items = items_per_chunk(dtype);
        let (&rows, columns) = block.as_ref().split_first().unwrap();
        if columns.is_empty() {
            return items.into();
        }
        // Whole blocks, to write each chunk only once
        let mut chunk = vec![rows.max(1)];
        chunk.extend(chunk_shape(columns, items.div_ceil(chunk[0])));
        chunk.into()
    }
}

impl StoreOp<Zarr> for ZarrStore {
    /// Returns the file path.
    fn filename(&self) -> PathBuf {
        self.path.clone()
    }

    /// Close the file.
    fn close(self) -> Result<()> {
        drop(self);
        Ok(())
    }
}

impl GroupOp<Zarr> for ZarrStore {
    /// List all groups and datasets in this group.
    fn list(&self) -> Result<Vec<String>> {
        let result = self.list_dir(&StorePrefix::root())?;
        Ok(result
            .prefixes()
            .iter()
            .map(|x| {
                x.as_str()
                    .trim_start_matches("/")
                    .trim_end_matches("/")
                    .to_string()
            })
            .collect())
    }

    /// Create a new group.
    fn new_group(&self, name: &str) -> Result<<Zarr as Backend>::Group> {
        self.new_group_at(&canoincalize_path(name))
    }

    /// Open an existing group.
    fn open_group(&self, name: &str) -> Result<<Zarr as Backend>::Group> {
        let group = zarrs::group::Group::open(self.inner.clone(), &canoincalize_path(name))?;
        Ok(ZarrGroup {
            group,
            store: self.clone(),
        })
    }

    /// Create an empty dataset holding an array value.
    fn new_empty_dataset<T: BackendData>(
        &self,
        name: &str,
        shape: &Shape,
        config: WriteConfig,
    ) -> Result<<Zarr as Backend>::Dataset> {
        self.new_dataset_at::<T>(&canoincalize_path(name), shape, config)
    }

    fn open_dataset(&self, name: &str) -> Result<<Zarr as Backend>::Dataset> {
        let array = zarrs::array::Array::open(self.inner.clone(), &canoincalize_path(name))?;
        let cache = zarrs::array::ArrayShardedReadableExtCache::new(&array);
        Ok(ZarrDataset {
            dataset: array,
            cache,
            store: self.clone(),
        })
    }

    /// Delete a group or dataset.
    fn delete(&self, name: &str) -> Result<()> {
        self.prepare_change()?;
        self.inner.erase_prefix(&str_to_prefix(name))?;
        Ok(())
    }

    /// Check if a group or dataset exists.
    fn exists(&self, name: &str) -> Result<bool> {
        let path = format!("/{name}");
        Ok(zarrs::node::node_exists(
            &self.inner,
            &path.as_str().try_into()?,
        )?)
    }
}

impl GroupOp<Zarr> for ZarrGroup {
    fn list(&self) -> Result<Vec<String>> {
        let current_path = str_to_prefix(self.group.path().as_str());
        let result = self
            .store
            .list_dir(&current_path.as_str().try_into()?)?
            .prefixes()
            .iter()
            .map(|x| {
                x.as_str()
                    .strip_prefix(current_path.as_str())
                    .unwrap()
                    .strip_suffix("/")
                    .unwrap()
                    .to_owned()
            })
            .collect();
        Ok(result)
    }

    /// Create a new group.
    fn new_group(&self, name: &str) -> Result<<Zarr as Backend>::Group> {
        let path = self.group.path().as_path().join(name);
        self.store.new_group_at(path.to_str().unwrap())
    }

    /// Open an existing group.
    fn open_group(&self, name: &str) -> Result<<Zarr as Backend>::Group> {
        let path = self.group.path().as_path().join(name);
        let group = zarrs::group::Group::open(self.store.inner.clone(), path.to_str().unwrap())?;
        Ok(ZarrGroup {
            group,
            store: self.store.clone(),
        })
    }

    /// Create an empty dataset holding an array value.
    fn new_empty_dataset<T: BackendData>(
        &self,
        name: &str,
        shape: &Shape,
        config: WriteConfig,
    ) -> Result<<Zarr as Backend>::Dataset> {
        let path = self.group.path().as_path().join(name);
        self.store
            .new_dataset_at::<T>(path.to_str().unwrap(), shape, config)
    }

    fn open_dataset(&self, name: &str) -> Result<<Zarr as Backend>::Dataset> {
        let path = self.group.path().as_path().join(name);
        let array = zarrs::array::Array::open(self.store.inner.clone(), path.to_str().unwrap())?;
        let cache = zarrs::array::ArrayShardedReadableExtCache::new(&array);
        Ok(ZarrDataset {
            dataset: array,
            cache,
            store: self.store.clone(),
        })
    }

    /// Delete a group or dataset.
    fn delete(&self, name: &str) -> Result<()> {
        let path = format!("{}/{}", self.group.path().as_str(), name);
        self.store.prepare_change()?;
        self.store.erase_prefix(&str_to_prefix(&path))?;
        Ok(())
    }

    /// Check if a group or dataset exists.
    fn exists(&self, name: &str) -> Result<bool> {
        let path = self
            .group
            .path()
            .as_path()
            .join(name)
            .as_os_str()
            .to_str()
            .unwrap()
            .try_into()?;
        Ok(zarrs::node::node_exists(&self.store.inner, &path)?)
    }
}

impl AttributeOp<Zarr> for ZarrGroup {
    /// Returns the Root.
    fn store(&self) -> Result<<Zarr as Backend>::Store> {
        Ok(self.store.clone())
    }

    /// Returns the path of the location relative to the file root.
    fn path(&self) -> PathBuf {
        self.group.path().as_path().to_path_buf()
    }

    /// Write an attribute at a given location.
    fn new_json_attr(&mut self, name: &str, value: &Value) -> Result<()> {
        self.store.prepare_change()?;
        // Could be from before the change.
        self.group.set_consolidated_metadata(None);
        self.group
            .attributes_mut()
            .insert(name.to_string(), value.clone());
        self.group.store_metadata()?;
        Ok(())
    }

    /// Get an attribute at a given location.
    fn get_json_attr(&self, name: &str) -> Result<Value> {
        self.group
            .attributes()
            .get(name)
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("Attribute {name} not found"))
    }
}

impl DatasetOp<Zarr> for ZarrDataset {
    fn dtype(&self) -> Result<ScalarType> {
        let name = format!("{:?}", self.dataset.data_type());
        let name = name.to_lowercase();
        if name.contains("uint8") {
            Ok(ScalarType::U8)
        } else if name.contains("uint16") {
            Ok(ScalarType::U16)
        } else if name.contains("uint32") {
            Ok(ScalarType::U32)
        } else if name.contains("uint64") {
            Ok(ScalarType::U64)
        } else if name.contains("int8") {
            Ok(ScalarType::I8)
        } else if name.contains("int16") {
            Ok(ScalarType::I16)
        } else if name.contains("int32") {
            Ok(ScalarType::I32)
        } else if name.contains("int64") {
            Ok(ScalarType::I64)
        } else if name.contains("float32") {
            Ok(ScalarType::F32)
        } else if name.contains("float64") {
            Ok(ScalarType::F64)
        } else if name.contains("bool") {
            Ok(ScalarType::Bool)
        } else if name.contains("string") || is_fixed_width_text(self) {
            Ok(ScalarType::String)
        } else {
            bail!("Unsupported data type: {name}")
        }
    }

    fn shape(&self) -> Shape {
        self.dataset.shape().iter().map(|x| *x as usize).collect()
    }

    fn reshape(&mut self, shape: &Shape) -> Result<()> {
        self.store.prepare_change()?;
        self.dataset
            .set_shape(shape.as_ref().iter().map(|x| *x as u64).collect())?;
        self.dataset.store_metadata()?;
        Ok(())
    }

    fn read_array_slice<T, S, D>(&self, selection: &[S]) -> Result<Array<T, D>>
    where
        T: BackendData,
        S: AsRef<SelectInfoElem>,
        D: Dimension,
    {
        fn read_arr<T, S, D>(dataset: &ZarrDataset, selection: &[S]) -> Result<Array<T, D>>
        where
            T: ElementOwned + Send + 'static,
            S: AsRef<SelectInfoElem>,
            D: Dimension,
        {
            let selection_bounds = SelectInfoBounds::new(&selection, &dataset.shape());
            if let Some(subset) = to_array_subset(selection_bounds.clone()) {
                Ok(retrieve(dataset, &subset)?.into_dimensionality::<D>()?)
            } else {
                // Read the entire array and then select the slice.
                let arr =
                    retrieve(dataset, &dataset.dataset.subset_all())?.into_dimensionality::<D>()?;
                Ok(select(arr.view(), selection))
            }
        }

        let array: DynArray = match T::DTYPE {
            ScalarType::U8 => read_arr::<u8, _, D>(self, selection)?.into(),
            ScalarType::U16 => read_arr::<u16, _, D>(self, selection)?.into(),
            ScalarType::U32 => read_arr::<u32, _, D>(self, selection)?.into(),
            ScalarType::U64 => read_arr::<u64, _, D>(self, selection)?.into(),
            ScalarType::I8 => read_arr::<i8, _, D>(self, selection)?.into(),
            ScalarType::I16 => read_arr::<i16, _, D>(self, selection)?.into(),
            ScalarType::I32 => read_arr::<i32, _, D>(self, selection)?.into(),
            ScalarType::I64 => read_arr::<i64, _, D>(self, selection)?.into(),
            ScalarType::F32 => read_arr::<f32, _, D>(self, selection)?.into(),
            ScalarType::F64 => read_arr::<f64, _, D>(self, selection)?.into(),
            ScalarType::Bool => read_arr::<bool, _, D>(self, selection)?.into(),
            ScalarType::String if is_fixed_width_text(self) => {
                read_arr::<Vec<char>, _, D>(self, selection)?
                    .mapv_into_any(String::from_iter)
                    .into()
            }
            ScalarType::String => read_arr::<String, _, D>(self, selection)?.into(),
        };
        Ok(BackendData::from_dyn_arr(array)?.into_dimensionality::<D>()?)
    }

    fn write_array_slice<S, T, D>(&self, arr: CowArray<'_, T, D>, selection: &[S]) -> Result<()>
    where
        T: BackendData,
        S: AsRef<SelectInfoElem>,
        D: Dimension,
    {
        fn write_array_impl<T, S>(
            container: &ZarrDataset,
            arr: CowArray<'_, T, IxDyn>,
            selection: &[S],
        ) -> Result<()>
        where
            T: Element + 'static,
            S: AsRef<SelectInfoElem>,
        {
            let selection_bounds = SelectInfoBounds::new(&selection, &container.shape());
            let starts: Vec<_> = selection_bounds
                .iter()
                .flat_map(|x| {
                    if let SelectInfoElemBounds::Slice(slice) = x {
                        if slice.step == 1 {
                            Some(slice.start as u64)
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                })
                .collect();
            if starts.len() == selection_bounds.ndim() {
                let arr = arr.as_standard_layout().into_owned();
                let subset = ArraySubset::new_with_start_shape(
                    starts,
                    arr.shape().iter().map(|&x| x as u64).collect(),
                )?;
                container.dataset.store_array_subset(&subset, arr)?;
            } else {
                panic!("Not implemented");
            }
            Ok(())
        }

        match BackendData::into_dyn_arr(arr.into_dyn()) {
            DynCowArray::U8(x) => write_array_impl(self, x, selection),
            DynCowArray::U16(x) => write_array_impl(self, x, selection),
            DynCowArray::U32(x) => write_array_impl(self, x, selection),
            DynCowArray::U64(x) => write_array_impl(self, x, selection),
            DynCowArray::I8(x) => write_array_impl(self, x, selection),
            DynCowArray::I16(x) => write_array_impl(self, x, selection),
            DynCowArray::I32(x) => write_array_impl(self, x, selection),
            DynCowArray::I64(x) => write_array_impl(self, x, selection),
            DynCowArray::F32(x) => write_array_impl(self, x, selection),
            DynCowArray::F64(x) => write_array_impl(self, x, selection),
            DynCowArray::Bool(x) => write_array_impl(self, x, selection),
            DynCowArray::String(x) => write_array_impl(self, x, selection),
        }
    }
}

impl AttributeOp<Zarr> for ZarrDataset {
    /// Returns the Root.
    fn store(&self) -> Result<<Zarr as Backend>::Store> {
        Ok(self.store.clone())
    }

    /// Returns the path of the location relative to the file root.
    fn path(&self) -> PathBuf {
        self.dataset.path().as_path().to_path_buf()
    }

    /// Write an attribute at a given location.
    fn new_json_attr(&mut self, name: &str, value: &Value) -> Result<()> {
        self.store.prepare_change()?;
        self.dataset
            .attributes_mut()
            .insert(name.to_string(), value.clone());
        self.dataset.store_metadata()?;
        Ok(())
    }

    /// Get an attribute at a given location.
    fn get_json_attr(&self, name: &str) -> Result<Value> {
        self.dataset
            .attributes()
            .get(name)
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("Attribute {name} not found"))
    }
}

fn select<'a, S, T, D>(arr: ArrayView<'a, T, D>, info: &[S]) -> Array<T, D>
where
    S: AsRef<SelectInfoElem>,
    T: Clone,
    D: Dimension,
{
    let arr = arr.into_dyn();
    let slices = info
        .as_ref()
        .iter()
        .map(|x| match x.as_ref() {
            SelectInfoElem::Slice(slice) => Some(SliceInfoElem::from(*slice)),
            _ => None,
        })
        .collect::<Option<Vec<_>>>();
    if let Some(slices) = slices {
        arr.slice(slices.as_slice()).into_owned()
    } else {
        let shape = arr.shape();
        let select: Vec<_> = info
            .as_ref()
            .iter()
            .zip(shape)
            .map(|(x, n)| SelectInfoElemBounds::new(x.as_ref(), *n))
            .collect();
        let new_shape = select.iter().map(|x| x.len()).collect::<Vec<_>>();
        ArrayD::from_shape_fn(new_shape, |idx| {
            let new_idx: Vec<_> = (0..idx.ndim()).map(|i| select[i].index(idx[i])).collect();
            arr.index(new_idx.as_slice()).clone()
        })
    }
    .into_dimensionality::<D>()
    .unwrap()
}

fn str_to_prefix(s: &str) -> StorePrefix {
    if s.is_empty() {
        StorePrefix::root()
    } else {
        let s = s.trim_matches('/').to_string();
        StorePrefix::new((s + "/").as_str()).unwrap()
    }
}

fn canoincalize_path<'a>(path: &'a str) -> Cow<'a, str> {
    if path.starts_with("/") {
        path.into()
    } else {
        format!("/{path}").into()
    }
}

/// Numpy text such as `<U5`, written by Python anndata up to 0.11.
fn is_fixed_width_text(dataset: &ZarrDataset) -> bool {
    dataset
        .dataset
        .data_type()
        .is::<data_type::FixedLengthUTF32DataType>()
}

fn retrieve<T: ElementOwned + Send + 'static>(
    dataset: &ZarrDataset,
    subset: &ArraySubset,
) -> Result<ArrayD<T>> {
    Ok(run_isolated(|| {
        dataset.dataset.retrieve_array_subset_sharded_opt(
            &dataset.cache,
            subset,
            &CodecOptions::default(),
        )
    })?)
}

fn to_array_subset(info: SelectInfoBounds) -> Option<ArraySubset> {
    let ranges = info
        .iter()
        .map(|x| {
            if let SelectInfoElemBounds::Slice(slice) = x {
                if slice.step == 1 {
                    Some(slice.start as u64..slice.end as u64)
                } else {
                    None
                }
            } else {
                None
            }
        })
        .collect::<Option<Vec<_>>>()?;
    Some(ArraySubset::new_with_ranges(&ranges))
}

fn new_empty_array<T: BackendData>(
    store: Storage,
    path: &str,
    shape: &Shape,
    config: WriteConfig,
    format: Format,
) -> Result<zarrs::array::Array<dyn ReadableWritableListableStorageTraits>> {
    let nan = || FillValueMetadata::from("NaN");
    // Type and fill value for v3, then for v2.
    let (datatype, fill, name, fill_v2): (zarrs::array::DataType, FillValue, _, _) = match T::DTYPE
    {
        ScalarType::U8 => (data_type::uint8(), 0u8.into(), "|u1", 0.into()),
        ScalarType::U16 => (data_type::uint16(), 0u16.into(), "<u2", 0.into()),
        ScalarType::U32 => (data_type::uint32(), 0u32.into(), "<u4", 0.into()),
        ScalarType::U64 => (data_type::uint64(), 0u64.into(), "<u8", 0.into()),
        ScalarType::I8 => (data_type::int8(), 0i8.into(), "|i1", 0.into()),
        ScalarType::I16 => (data_type::int16(), 0i16.into(), "<i2", 0.into()),
        ScalarType::I32 => (data_type::int32(), 0i32.into(), "<i4", 0.into()),
        ScalarType::I64 => (data_type::int64(), 0i64.into(), "<i8", 0.into()),
        ScalarType::F32 => (
            data_type::float32(),
            zarrs::array::ZARR_NAN_F32.into(),
            "<f4",
            nan(),
        ),
        ScalarType::F64 => (
            data_type::float64(),
            zarrs::array::ZARR_NAN_F64.into(),
            "<f8",
            nan(),
        ),
        ScalarType::Bool => (data_type::bool(), false.into(), "|b1", false.into()),
        ScalarType::String => (data_type::string(), "".into(), "|O", "".into()),
    };

    let shape_ref = shape.as_ref();
    let chunk_size: Vec<u64> = match config.block_size {
        Some(ref s) => s.as_ref().iter().map(|x| (*x).max(1) as u64).collect(),
        _ => {
            let chunk = chunk_shape(shape_ref, items_per_chunk(T::DTYPE));
            chunk.into_iter().map(|x| x as u64).collect()
        }
    };

    let chunk_shape: ChunkShape = chunk_size
        .iter()
        .map(|&x| NonZeroU64::new(x).unwrap())
        .collect::<Vec<_>>();
    let shape = shape_ref.iter().map(|x| *x as u64).collect::<Vec<_>>();

    Ok(match format {
        Format::V2 => {
            let filters: Option<Vec<MetadataV2>> = match T::DTYPE {
                ScalarType::String => serde_json::from_str(r#"[{"id": "vlen-utf8"}]"#)?,
                _ => None,
            };
            let dtype = DataTypeMetadataV2::Simple(name.to_string());
            let metadata = ArrayMetadataV2::new(shape, chunk_shape, dtype, fill_v2, None, filters);
            zarrs::array::Array::new_with_metadata(store, path, metadata.into())?
        }
        Format::V3 => zarrs::array::ArrayBuilder::new(shape, chunk_shape, datatype, fill)
            .build(store, path)?,
    })
}

/// test module
#[cfg(test)]
mod tests {
    use super::*;
    use anndata::s;
    use ndarray::{Array2, Axis, Ix2, array, concatenate};
    use ndarray_rand::RandomExt;
    use ndarray_rand::rand_distr::Uniform;
    use std::path::PathBuf;
    use tempfile::tempdir;

    pub fn with_tmp_dir<T, F: FnMut(PathBuf) -> T>(mut func: F) -> T {
        let dir = tempdir().unwrap();
        let path = dir.path().to_path_buf();
        func(path)
    }

    fn with_tmp_path<T, F: Fn(PathBuf) -> T>(func: F) -> T {
        with_tmp_dir(|dir| func(dir.join("temp")))
    }

    #[test]
    fn test_basic() -> Result<()> {
        with_tmp_path(|path| {
            let store = Zarr::new(&path)?;
            store.open_group("/")?;

            store.new_scalar_dataset("data", &4)?;
            store.open_dataset("data")?;

            let group = store.new_group("group")?;
            assert!(store.exists("group")?);

            let subgroup = group.new_group("group")?;
            assert!(group.exists("group")?);

            let subsubgroup = subgroup.new_group("group")?;
            assert!(subgroup.exists("group")?);

            let data = subsubgroup.new_scalar_dataset("group", &4)?;
            assert!(subsubgroup.exists("group")?);
            subsubgroup.open_dataset("group")?;

            {
                let store = Zarr::open(&path)?;
                DataContainer::open(&store, "group")?;
            }

            assert_eq!(group.path(), PathBuf::from("/group"));
            assert_eq!(subgroup.path(), PathBuf::from("/group/group"));
            assert_eq!(subsubgroup.path(), PathBuf::from("/group/group/group"));
            assert_eq!(data.path(), PathBuf::from("/group/group/group/group"));
            Ok(())
        })
    }

    #[test]
    fn test_write_empty() -> Result<()> {
        with_tmp_path(|path| {
            let store = Zarr::new(&path)?;
            let group = store.new_group("group")?;
            let config = WriteConfig {
                ..Default::default()
            };

            let empty: Array2<i64> = array![[]];
            let dataset = group.new_array_dataset("test", empty.view().into(), config)?;
            assert_eq!(empty, dataset.read_array::<i64, Ix2>()?);
            Ok(())
        })
    }

    #[test]
    fn test_write_slice() -> Result<()> {
        let store = Zarr::new("test_zarr")?;
        let config = WriteConfig {
            block_size: Some(vec![2, 2].as_slice().into()),
            ..Default::default()
        };

        let group = store.new_group("group")?;
        let mut dataset =
            group.new_empty_dataset::<i32>("test", &[20, 50].as_slice().into(), config)?;

        let arr = Array::random((10, 10), Uniform::new(0, 100).unwrap());
        dataset.write_array_slice(arr.view().into(), s![5..15, 10..20].as_ref())?;
        assert_eq!(
            arr,
            dataset.read_array_slice::<i32, _, _>(s![5..15, 10..20].as_ref())?
        );

        // Repeatitive writes
        let arr = Array::random((20, 50), Uniform::new(0, 100).unwrap());
        dataset.write_array_slice(arr.view().into(), s![.., ..].as_ref())?;
        dataset.write_array_slice(arr.view().into(), s![.., ..].as_ref())?;

        // Out-of-bounds writes should fail
        //assert!(dataset.write_array_slice(&arr, s![20..40, ..].as_ref()).is_err());

        // Reshape and write
        dataset.reshape(&[40, 50].as_slice().into())?;
        dataset.write_array_slice(arr.view().into(), s![20..40, ..].as_ref())?;

        // Read back is OK
        let merged = concatenate(Axis(0), &[arr.view(), arr.view()])?;
        assert_eq!(merged, dataset.read_array::<i32, _>()?);

        // Shrinking is OK
        dataset.reshape(&[20, 50].as_slice().into())?;
        assert_eq!(arr, dataset.read_array::<i32, _>()?);

        dataset.reshape(&[50, 50].as_slice().into())?;
        assert_eq!(
            [50, 50],
            store
                .open_group("group")?
                .open_dataset("test")?
                .shape()
                .as_ref(),
        );

        assert_eq!(vec!["group"], store.list()?);
        assert_eq!(vec!["test"], group.list()?);

        assert!(store.exists("group")?);
        assert!(group.exists("test")?);

        store.delete("group")?;
        assert!(!store.exists("group")?);
        assert!(!group.exists("test")?);

        Ok(())
    }

    fn write_files(root: &Path, files: &[(&str, &[u8])]) {
        for (name, content) in files {
            let path = root.join(name);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, content).unwrap();
        }
    }

    fn metadata_files(root: &Path) -> Vec<String> {
        let mut files = vec![];
        let mut dirs = vec![root.to_path_buf()];
        while let Some(dir) = dirs.pop() {
            for entry in std::fs::read_dir(dir).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    dirs.push(path);
                } else {
                    let path = path.strip_prefix(root).unwrap().to_str().unwrap();
                    let name = path.rsplit('/').next().unwrap();
                    if name == "zarr.json" || name.starts_with(".z") {
                        files.push(path.to_string());
                    }
                }
            }
        }
        files.sort();
        files
    }

    /// Make every kind of change.
    fn edit(path: &Path) -> Result<()> {
        let store = Zarr::open_rw(path)?;
        store.delete("old")?;
        let mut group = store.new_group("group")?;
        group.new_attr("name", "é")?;
        macro_rules! check {
            ($($name:ident: $arr:expr),*) => { $(
                let arr: Array<$name, _> = $arr;
                let config = get_default_write_config();
                let mut data =
                    group.new_array_dataset(stringify!($name), arr.view().into(), config)?;
                data.new_attr("encoding-type", "array")?;
                let data = Zarr::open(path)?.open_group("group")?.open_dataset(stringify!($name))?;
                assert_eq!(arr, data.read_array::<$name, _>()?);
            )* };
        }
        check!(
            u8: array![[1, 2], [3, 4]], u16: array![1], u32: array![1], u64: array![u64::MAX],
            i8: array![-1], i16: array![-1], i32: array![-1, 2, 3], i64: array![i64::MIN],
            f32: array![0.5, 0.], f64: array![-0.5], bool: array![true, false],
            String: array!["a".to_string(), String::new(), "naïve".to_string()]
        );
        group.new_scalar_dataset("scalar", &"text".to_string())?;
        let mut data = group.open_dataset("i32")?;
        data.reshape(&[4].as_slice().into())?;
        assert_eq!(array![-1, 2, 3, 0], data.read_array::<i32, _>()?);
        let name: String = Zarr::open(path)?.open_group("group")?.get_attr("name")?;
        assert_eq!(name, "é");
        Ok(())
    }

    /// - Consolidated metadata is removed.
    /// - New items are v2 as well.
    #[test]
    fn test_edit_version_2() -> Result<()> {
        let group = br#"{"zarr_format": 2}"#;
        let array = br#"{"zarr_format": 2, "shape": [2], "chunks": [2], "dtype": "<i4",
            "compressor": null, "fill_value": 0, "order": "C", "filters": null}"#;
        with_tmp_path(|path| {
            write_files(
                &path,
                &[
                    (".zgroup", group),
                    (".zattrs", br#"{"encoding-type": "anndata"}"#),
                    (".zmetadata", br#"{"metadata": {}}"#),
                    ("old/.zarray", array),
                    ("old/0", &[1, 0, 0, 0, 2, 0, 0, 0]),
                    ("kept/.zarray", array),
                    ("kept/0", &[1, 0, 0, 0, 2, 0, 0, 0]),
                ],
            );
            let store = Zarr::open(&path)?;
            assert_eq!(
                array![1, 2],
                store.open_dataset("old")?.read_array::<i32, _>()?
            );
            assert!(path.join(".zmetadata").exists(), "reading changes nothing");

            edit(&path)?;
            let files = metadata_files(&path);
            assert!(files.iter().all(|x| !x.ends_with("zarr.json")), "{files:?}");
            assert!(files.contains(&"group/String/.zarray".to_string()));
            assert!(
                files
                    .iter()
                    .all(|x| x != ".zmetadata" && !x.starts_with("old"))
            );
            assert_eq!(
                array![1, 2],
                store.open_dataset("kept")?.read_array::<i32, _>()?
            );
            let root: String = store.open_group("/")?.get_attr("encoding-type")?;
            assert_eq!(root, "anndata");
            Ok(())
        })
    }

    #[test]
    fn test_edit_version_3() -> Result<()> {
        with_tmp_path(|path| {
            let store = Zarr::new(&path)?;
            store.new_scalar_dataset("old", &4)?;
            let root = br#"{"zarr_format": 3, "node_type": "group", "attributes": {"a": "b"},
                "consolidated_metadata": {"kind": "inline", "must_understand": false, "metadata": {}}}"#;
            write_files(&path, &[("zarr.json", root)]);
            let is_consolidated = || {
                let root = std::fs::read_to_string(path.join("zarr.json")).unwrap();
                root.contains("consolidated")
            };

            let mut group = Zarr::open(&path)?.open_group("/")?;
            assert!(is_consolidated(), "reading changes nothing");
            edit(&path)?;
            assert!(!is_consolidated());
            assert!(
                metadata_files(&path)
                    .iter()
                    .all(|x| x.ends_with("zarr.json"))
            );

            // Opened before the change.
            group.new_attr("c", "d")?;
            assert!(!is_consolidated());
            let group = Zarr::open(&path)?.open_group("/")?;
            let (a, c): (String, String) = (group.get_attr("a")?, group.get_attr("c")?);
            assert_eq!((a.as_str(), c.as_str()), ("b", "d"));
            Ok(())
        })
    }

    #[test]
    fn test_each_change_removes_consolidated_metadata() -> Result<()> {
        type Change = fn(&ZarrStore) -> Result<()>;
        let changes: [Change; 8] = [
            |x| x.new_group("new").map(|_| ()),
            |x| x.open_group("g")?.new_group("new").map(|_| ()),
            |x| x.new_scalar_dataset("new", &1).map(|_| ()),
            |x| x.open_group("g")?.new_scalar_dataset("new", &1).map(|_| ()),
            |x| x.delete("g"),
            |x| x.open_group("g")?.delete("x"),
            |x| x.open_group("g")?.new_attr("a", 1),
            |x| x.open_group("g")?.open_dataset("x")?.new_attr("a", 1),
        ];
        let reshape: Change = |x| {
            let mut data = x.open_group("g")?.open_dataset("x")?;
            data.reshape(&[9].as_slice().into())
        };
        for change in changes.into_iter().chain([reshape]) {
            with_tmp_path(|path| {
                let group = Zarr::new(&path)?.new_group("g")?;
                group.new_array_dataset("x", array![1, 2].into(), get_default_write_config())?;
                write_files(&path, &[(".zmetadata", b"{}")]);
                change(&Zarr::open_rw(&path)?)?;
                assert!(!path.join(".zmetadata").exists());
                anyhow::Ok(())
            })?;
        }
        Ok(())
    }

    /// Python anndata up to 0.11 writes single strings like this.
    #[test]
    fn test_fixed_width_text() -> Result<()> {
        let text = |x: &str, big_endian: bool| -> Vec<u8> {
            let chars = x.chars().map(u32::from);
            chars
                .flat_map(|x| {
                    if big_endian {
                        x.to_be_bytes()
                    } else {
                        x.to_le_bytes()
                    }
                })
                .collect()
        };
        let array = |shape: &str, dtype: &str| {
            format!(
                r#"{{"zarr_format": 2, "shape": {shape}, "chunks": {shape}, "dtype": "{dtype}",
                "compressor": null, "fill_value": "", "order": "C", "filters": null}}"#
            )
        };
        with_tmp_path(|path| {
            write_files(
                &path,
                &[
                    (".zgroup", br#"{"zarr_format": 2}"#),
                    ("scalar/.zarray", array("[]", "<U7").as_bytes()),
                    ("scalar/0", &text("naïve ☃", false)),
                    ("array/.zarray", array("[3]", "<U2").as_bytes()),
                    ("array/0", &text("ab\0\0é\0", false)),
                    ("big/.zarray", array("[1]", ">U2").as_bytes()),
                    ("big/0", &text("né", true)),
                ],
            );
            let store = Zarr::open(&path)?;
            let scalar = store.open_dataset("scalar")?;
            assert_eq!(scalar.dtype()?, ScalarType::String);
            assert_eq!(scalar.read_scalar::<String>()?, "naïve ☃");
            let data = store.open_dataset("array")?;
            let expected = ["ab", "", "é"].map(String::from);
            assert_eq!(ndarray::arr1(&expected), data.read_array::<String, _>()?);
            assert_eq!(
                ndarray::arr1(&expected[1..]),
                data.read_array_slice::<String, _, _>(s![1..].as_ref())?
            );
            let big = store.open_dataset("big")?.read_array::<String, _>()?;
            assert_eq!(array!["né".to_string()], big);
            Ok(())
        })
    }

    #[test]
    fn test_chunk_shape() {
        let cases: [(&[usize], &[usize]); 11] = [
            (&[], &[]),
            (&[0], &[1]),
            (&[100], &[100]),
            (&[262_144], &[262_144]),
            (&[262_145], &[131_073]),
            (&[100_000_000], &[261_781]),
            (&[300, 7], &[300, 7]),
            (&[0, 7], &[1, 7]),
            (&[1_000_000, 50], &[5_236, 50]),
            (&[100_000, 2_000], &[524, 500]),
            (&[1_000, 1_000, 1_000], &[1, 500, 500]),
        ];
        for (shape, expected) in cases {
            assert_eq!(chunk_shape(shape, 262_144), expected, "{shape:?}");
        }
        let blocks = |shape: &[usize]| Zarr::chunk_shape_for_blocks(&shape.into(), ScalarType::F32);
        assert_eq!(blocks(&[1_000]).as_ref(), [262_144]);
        assert_eq!(blocks(&[1_000, 1_000]).as_ref(), [1_000, 250]);
        assert_eq!(blocks(&[10, 1_000]).as_ref(), [10, 1_000]);
    }

    #[test]
    fn test_zlib() -> Result<()> {
        let array = br#"{"zarr_format": 2, "shape": [2], "chunks": [2], "dtype": "<i4",
            "compressor": {"id": "zlib", "level": 5}, "fill_value": 0, "order": "C",
            "filters": null}"#;
        // Python: `zlib.compress(np.array([1, 2], "<i4").tobytes(), 5)`
        let data = [120, 94, 99, 100, 96, 96, 96, 2, 98, 0, 0, 24, 0, 4];
        with_tmp_path(|path| {
            write_files(&path, &[("x/.zarray", array), ("x/0", &data)]);
            let data = Zarr::open(&path)?.open_dataset("x")?;
            assert_eq!(array![1, 2], data.read_array::<i32, _>()?);
            Ok(())
        })
    }

    /// Forked processes need a new runtime for remote files.
    #[cfg(target_os = "linux")]
    #[test]
    fn test_runtime_in_forked_process() {
        let run = || TokioBlockOn.block_on(async { tokio::spawn(async { 3 }).await.unwrap() });
        assert_eq!(run(), 3);
        let works_in_fork = || {
            // SAFETY: the child exits below.
            let child = unsafe { libc::fork() };
            assert!(child >= 0, "failed to fork");
            if child == 0 {
                // SAFETY: ends the process, after 5 s at the latest.
                unsafe {
                    libc::alarm(5);
                    libc::_exit(i32::from(run() != 3))
                }
            }
            let mut status = 0;
            // SAFETY: `child` was started above.
            unsafe { libc::waitpid(child, &mut status, 0) };
            status == 0
        };
        // Retry: std's lock for starting threads may be held during the fork.
        assert!((0..5).any(|_| works_in_fork()), "the forked process hangs");
    }
}
