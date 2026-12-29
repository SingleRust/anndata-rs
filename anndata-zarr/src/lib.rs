mod decode;
mod draft;
mod local;
mod pick;
mod read_only;
mod remote;

use anndata::{
    backend::*,
    data::{DynArray, DynCowArray, SelectInfoBounds, SelectInfoElem, SelectInfoElemBounds, Shape},
};
pub use draft::ZarrDraft;

use crate::{local::LocalStore, read_only::ReadOnly, remote::RemoteStore};
use anndata::data::utils::to_usize;
use anyhow::{Context, Result, bail, ensure};
use ndarray::{Array, ArrayView, Axis, CowArray, Dimension, IxDyn};
use object_store::ObjectStore;
use std::{
    borrow::Cow,
    num::NonZeroU64,
    ops::{Deref, Range},
    path::{Path, PathBuf},
};
use std::{
    sync::{Arc, Mutex},
    vec,
};
use url::Url;
use zarrs::array::{
    BytesToBytesCodecTraits, ZARR_NAN_F32, ZARR_NAN_F64,
    codec::{
        SubchunkWriteOrder,
        bytes_to_bytes::{
            blosc::{BloscCodec, BloscCompressionLevel, BloscCompressor, BloscShuffleMode},
            gzip::GzipCodec,
            zstd::ZstdCodec,
        },
    },
    data_type::{
        BoolDataType, Float32DataType, Float64DataType, Int8DataType, Int16DataType, Int32DataType,
        Int64DataType, StringDataType, UInt8DataType, UInt16DataType, UInt32DataType,
        UInt64DataType,
    },
};
use zarrs::group::Group;
use zarrs::{array::ElementOwned, storage::ReadableWritableListableStorageTraits};
use zarrs::{
    array::{
        ArrayShardedReadableExt, ArraySubset, Element, FillValue, codec::ShardingCodecBuilder,
        data_type,
    },
    storage::{StoreKey, StorePrefix},
};
use zarrs_storage::storage_adapter::async_to_sync::AsyncToSyncBlockOn;

/// The Zarr backend.
///
/// - Paths: local, `s3://`, `https://`.
/// - S3 and Azure settings: `AWS_*` and `AZURE_*` environment variables.
/// - Remote stores keep loaded parts for up to a minute, and can miss changes by other
///   programs for that long.
pub struct Zarr;

#[derive(Clone)]
pub struct ZarrStore {
    changes: Arc<Mutex<edit::Changes>>,
    inner: Arc<dyn ReadableWritableListableStorageTraits>,
    path: PathBuf,
    remote: Option<Arc<RemoteStore>>,
    read_only: bool,
}

impl Deref for ZarrStore {
    type Target = Arc<dyn ReadableWritableListableStorageTraits>;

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

impl Backend for Zarr {
    const NAME: &'static str = "zarr";
    /// Whole chunks are decoded for a few items.
    const MIN_PARALLEL_READ: usize = 1 << 14;

    type Store = ZarrStore;

    type Group = ZarrGroup;

    /// datasets contain arrays.
    type Dataset = ZarrDataset;

    type Draft = ZarrDraft;

    /// Replaces an existing store or file, but no other folders.
    fn new<P: AsRef<Path>>(path: P) -> Result<Self::Store> {
        let remote = is_remote(path.as_ref());
        if !remote && path.as_ref().try_exists()? {
            Self::check_replaceable(path.as_ref())?;
            if path.as_ref().is_file() {
                std::fs::remove_file(&path)?;
            } else {
                std::fs::remove_dir_all(&path)?;
            }
        }

        let store = ZarrStore::open(path)?;
        if let Some(remote) = &store.remote {
            clear_remote(&store, remote)?;
        }
        zarrs::group::GroupBuilder::new()
            .build(store.inner.clone(), "/")?
            .store_metadata()?;
        store.reset_changes();
        Ok(store)
    }

    /// Opens a store as read-only, it must exist.
    fn open<P: AsRef<Path>>(path: P) -> Result<Self::Store> {
        let mut store = ZarrStore::open_existing(path, false)?;
        store.inner = Arc::new(ReadOnly(store.inner));
        store.read_only = true;
        Ok(store)
    }

    /// Opens a store as read/write, it must exist.
    fn open_rw<P: AsRef<Path>>(path: P) -> Result<Self::Store> {
        ZarrStore::open_existing(path, true)
    }

    fn is_local(path: &Path) -> bool {
        !is_remote(path)
    }

    /// Also not what is part of the format.
    fn check_name(name: &str) -> Result<()> {
        let is_metadata = METADATA.contains(&name) || name == ".zmetadata";
        let is_path = name.contains(['/', '\\', '\0']);
        let is_empty = name.trim_matches('.').is_empty();
        if is_empty || is_metadata || is_path || name.starts_with("__") {
            let text = format!("{name:?} cannot be the name of an element in a zarr store");
            bail!(Unsupported(text));
        }
        Ok(())
    }

    fn check_column_name(name: &str) -> Result<()> {
        name.split(['/', '\\']).try_for_each(Self::check_name)
    }

    fn check_replaceable(path: &Path) -> Result<()> {
        ensure!(
            path.is_file() || is_store(path) || std::fs::read_dir(path)?.next().is_none(),
            "{} is a folder with other files, not a zarr store",
            path.display()
        );
        Ok(())
    }
}

/// Without these there is no element.
const METADATA: [&str; 4] = ["zarr.json", ".zarray", ".zgroup", ".zattrs"];

fn is_metadata(key: &StoreKey) -> bool {
    METADATA.contains(&key.as_str().rsplit('/').next().unwrap_or_default())
}

/// Whether a local folder is a zarr store.
fn is_store(path: &Path) -> bool {
    let mut names = METADATA.iter().chain([&".zmetadata"]);
    names.any(|x| path.join(x).is_file())
}

/// Forked processes have no threads, so they get a new one.
struct ProcessRuntime(PerProcess<tokio::runtime::Runtime>);

impl Deref for ProcessRuntime {
    type Target = tokio::runtime::Runtime;

    fn deref(&self) -> &Self::Target {
        self.0.get_or_init(|| {
            tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
                .expect("Failed to create tokio runtime")
        })
    }
}

static RUNTIME: ProcessRuntime = ProcessRuntime(PerProcess::new());

struct TokioBlockOn;
impl AsyncToSyncBlockOn for TokioBlockOn {
    fn block_on<F: std::future::Future>(&self, future: F) -> F::Output {
        RUNTIME.block_on(future)
    }
}

/// Also as `s3:/...`, from `pathlib.Path("s3://...")`.
const REMOTE: [&str; 3] = ["s3:/", "http:/", "https:/"];

/// Whether `path` is a URL that [`Zarr`] can open.
#[must_use]
pub fn is_remote(path: &Path) -> bool {
    path.to_str()
        .is_some_and(|x| REMOTE.iter().any(|start| x.starts_with(start)))
}

fn to_url(path: &Path) -> Result<String> {
    let path = path.to_str().context("Invalid path")?;
    let (scheme, rest) = path.split_once(":/").context("not a URL")?;
    Ok(format!("{scheme}://{}", rest.trim_start_matches('/')))
}

/// `AWS_*` and `AZURE_*` variables: credentials, region, endpoint.
fn remote_options(url: &Url) -> impl Iterator<Item = (String, String)> {
    let is_http = url.scheme() == "http";
    // The default is 30 s for a whole request, too short for shards on slow connections
    let own = [("timeout", "300 s"), ("allow_http", "true")];
    let own = own.map(|(k, v)| (k.to_owned(), v.to_owned()));
    let own = own.into_iter().take(if is_http { 2 } else { 1 });
    let variables = std::env::vars_os()
        .filter_map(|(k, v)| Some((k.into_string().ok()?, v.into_string().ok()?)))
        .filter(|(k, _)| k.starts_with("AWS_") || k.starts_with("AZURE_"));
    own.chain(variables)
}

/// Delete an old store, but no other objects: the path can be a whole bucket.
fn clear_remote(store: &ZarrStore, remote: &RemoteStore) -> Result<()> {
    let children = store.list_dir(&StorePrefix::root())?;
    let names = children.prefixes().iter();
    let names = names.map(|x| x.as_str().trim_matches('/').to_owned());
    let names: Vec<_> = names.collect();
    remote.load_metadata(&names)?;
    let mut elements = Vec::new();
    for name in &names {
        if draft::is_draft(name) || store.exists(name)? {
            elements.push(name);
        }
    }
    ensure!(
        elements.is_empty() || store.exists("")? || remote.is_unfinished()?,
        "{} is a folder with other zarr stores, not a zarr store",
        store.path.display()
    );
    store.erase(&StoreKey::new(".zmetadata")?)?;
    for name in elements {
        remote.delete(&str_to_prefix(name)?)?;
    }
    // Last: if this stops, it can be repeated
    for name in METADATA {
        store.erase(&StoreKey::new(name)?)?;
    }
    Ok(())
}

impl ZarrStore {
    /// Open a local directory or a remote (`s3://`, `http(s)://`) store.
    fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let mut path = path.as_ref().to_path_buf();
        ensure!(
            is_remote(&path) || !path.to_str().is_some_and(|x| x.contains("://")),
            "unsupported URL: {}",
            path.display()
        );
        let mut remote = None;
        let inner: Arc<dyn ReadableWritableListableStorageTraits> = if is_remote(&path) {
            path = to_url(&path)?.into();
            let url = Url::parse(path.to_str().context("Invalid path")?)?;
            let (store, prefix) = object_store::parse_url_opts(&url, remote_options(&url))?;
            let rooted_store: Arc<dyn ObjectStore> =
                Arc::new(object_store::prefix::PrefixStore::new(store, prefix));
            let scheme = object_store::ObjectStoreScheme::parse(&url)?.0;
            let can_list = scheme != object_store::ObjectStoreScheme::Http;
            let store = Arc::new(RemoteStore::new(rooted_store, can_list));
            remote = Some(store.clone());
            store
        } else {
            Arc::new(LocalStore::new(&path)?)
        };
        Ok(Self {
            changes: Arc::default(),
            inner,
            path,
            remote,
            read_only: false,
        })
    }
}

impl ZarrStore {
    fn open_existing<P: AsRef<Path>>(path: P, is_writable: bool) -> Result<Self> {
        let path = path.as_ref();
        let store = Self::open(path)?;
        // Remote: see `check_exists`
        if store.remote.is_none() && !path.is_dir() {
            let old = find_old(path);
            let old = old.map(|x| format!(". What was there is in {}", x.display()));
            bail!(
                "no zarr store at {}{}",
                path.display(),
                old.unwrap_or_default()
            );
        }
        match &store.remote {
            None => draft::finish(path, is_writable)?,
            Some(remote) => draft::finish_remote(&store, remote, is_writable)?,
        }
        Ok(store)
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

    /// Not on opening: takes a request.
    fn check_exists(&self) -> Result<()> {
        let is_found = self.remote.is_none() || self.exists("")?;
        ensure!(is_found, "no zarr store at {}", self.path.display());
        Ok(())
    }

    fn is_read_only(&self) -> bool {
        self.read_only
    }

    fn new_draft(&self, _only: Option<&str>) -> Result<ZarrDraft> {
        ZarrDraft::new(self)
    }

    fn commits_by_renaming(&self) -> bool {
        self.remote.is_none()
    }

    fn hide(&self, path: &str) -> Result<()> {
        let Some(remote) = &self.remote else {
            return Ok(());
        };
        if !path.is_empty() {
            draft::finish_failed(self)?;
            self.check_metadata();
            self.prepare_change(edit::parent(path))?;
        }
        Ok(remote.hide(path)?)
    }

    fn show(&self, path: &str, is_complete: bool) -> Result<()> {
        let remote = self.remote.as_ref();
        remote.map_or(Ok(()), |x| Ok(x.show(path, is_complete)?))
    }
}

impl GroupOp<Zarr> for ZarrStore {
    /// List all groups and datasets in this group.
    fn list(&self) -> Result<Vec<String>> {
        let result = self.list_dir(&StorePrefix::root())?;
        Ok(result
            .prefixes()
            .iter()
            .map(|x| x.as_str().trim_matches('/').to_string())
            .filter(|x| !draft::is_draft(x))
            .collect())
    }

    /// Create a new group.
    fn new_group(&self, name: &str) -> Result<<Zarr as Backend>::Group> {
        Ok(ZarrGroup {
            group: self.create_group(&canoincalize_path(name))?,
            store: self.clone(),
        })
    }

    /// Open an existing group.
    fn open_group(&self, name: &str) -> Result<<Zarr as Backend>::Group, IoError> {
        let group = open_group(self.inner.clone(), &canoincalize_path(name))?;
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
        create_dataset::<T>(self, &canoincalize_path(name), shape, config, false)
    }

    fn new_growing_dataset<T: BackendData>(
        &self,
        name: &str,
        shape: &Shape,
        config: WriteConfig,
    ) -> Result<<Zarr as Backend>::Dataset> {
        create_dataset::<T>(self, &canoincalize_path(name), shape, config, true)
    }

    fn open_dataset(&self, name: &str) -> Result<<Zarr as Backend>::Dataset, IoError> {
        let array = open_array(self.inner.clone(), &canoincalize_path(name))?;
        let cache = zarrs::array::ArrayShardedReadableExtCache::new(&array);
        Ok(ZarrDataset {
            dataset: array,
            cache,
            store: self.clone(),
        })
    }

    /// Delete a group or dataset.
    fn delete(&self, name: &str) -> Result<()> {
        draft::delete(self, name.trim_matches('/'))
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

impl ZarrGroup {
    /// The store path of the child node `name`. Python also takes `\` as `/`.
    fn child_path(&self, name: &str) -> Result<String> {
        Zarr::check_column_name(name)?;
        let path = self.group.path().as_path().join(name.replace('\\', "/"));
        Ok(path.to_str().context("non-UTF-8 path")?.to_owned())
    }
}

impl GroupOp<Zarr> for ZarrGroup {
    fn list(&self) -> Result<Vec<String>> {
        let current_path = str_to_prefix(self.group.path().as_str())?;
        self.store
            .list_dir(&current_path.as_str().try_into()?)?
            .prefixes()
            .iter()
            .map(|x| {
                x.as_str()
                    .strip_prefix(current_path.as_str())
                    .and_then(|x| x.strip_suffix("/"))
                    .map(str::to_owned)
                    .with_context(|| format!("unexpected child prefix {x}"))
            })
            .collect()
    }

    /// Create a new group.
    fn new_group(&self, name: &str) -> Result<<Zarr as Backend>::Group> {
        Ok(ZarrGroup {
            group: self.store.create_group(&self.child_path(name)?)?,
            store: self.store.clone(),
        })
    }

    /// Open an existing group.
    fn open_group(&self, name: &str) -> Result<<Zarr as Backend>::Group, IoError> {
        let group = open_group(self.store.inner.clone(), &self.child_path(name)?)?;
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
        create_dataset::<T>(&self.store, &self.child_path(name)?, shape, config, false)
    }

    fn new_growing_dataset<T: BackendData>(
        &self,
        name: &str,
        shape: &Shape,
        config: WriteConfig,
    ) -> Result<<Zarr as Backend>::Dataset> {
        create_dataset::<T>(&self.store, &self.child_path(name)?, shape, config, true)
    }

    fn open_dataset(&self, name: &str) -> Result<<Zarr as Backend>::Dataset, IoError> {
        let array = open_array(self.store.inner.clone(), &self.child_path(name)?)?;
        let cache = zarrs::array::ArrayShardedReadableExtCache::new(&array);
        Ok(ZarrDataset {
            dataset: array,
            cache,
            store: self.store.clone(),
        })
    }

    /// Delete a group or dataset.
    fn delete(&self, name: &str) -> Result<()> {
        let path = self.child_path(name)?;
        draft::delete(&self.store, path.trim_matches('/'))
    }

    /// Check if a group or dataset exists.
    fn exists(&self, name: &str) -> Result<bool> {
        let path = self.child_path(name)?.as_str().try_into()?;
        Ok(zarrs::node::node_exists(&self.store.inner, &path)?)
    }

    fn prepare_select<S: AsRef<SelectInfoElem>>(&self, selection: &[S]) -> Result<()> {
        match &self.store.remote {
            Some(remote) => self.load_selection(remote, selection),
            None => Ok(()),
        }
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
        self.new_json_attrs(&[(name, value.clone())])
    }

    /// All attributes are in one file.
    fn new_json_attrs(&mut self, attrs: &[(&str, Value)]) -> Result<()> {
        self.store.prepare_change(self.group.path().as_str())?;
        // Could be from before a change
        self.group.set_consolidated_metadata(None);
        let attrs = attrs.iter().map(|(k, v)| ((*k).to_owned(), v.clone()));
        self.group.attributes_mut().extend(attrs);
        self.group.store_metadata()?;
        Ok(())
    }

    fn get_json_attr(&self, name: &str) -> Result<Value> {
        Ok(self
            .group
            .attributes()
            .get(name)
            .with_context(|| format!("Attribute {name} not found"))?
            .clone())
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
        self.new_json_attrs(&[(name, value.clone())])
    }

    fn new_json_attrs(&mut self, attrs: &[(&str, Value)]) -> Result<()> {
        self.store
            .prepare_change(edit::parent(self.dataset.path().as_str()))?;
        let attrs = attrs.iter().map(|(k, v)| ((*k).to_owned(), v.clone()));
        self.dataset.attributes_mut().extend(attrs);
        self.dataset.store_metadata()?;
        Ok(())
    }

    fn get_json_attr(&self, name: &str) -> Result<Value> {
        Ok(self
            .dataset
            .attributes()
            .get(name)
            .with_context(|| format!("Attribute {name} not found"))?
            .clone())
    }
}

impl DatasetOp<Zarr> for ZarrDataset {
    fn dtype(&self) -> Result<ScalarType> {
        if self.dataset.data_type().is::<UInt8DataType>() {
            Ok(ScalarType::U8)
        } else if self.dataset.data_type().is::<UInt16DataType>() {
            Ok(ScalarType::U16)
        } else if self.dataset.data_type().is::<UInt32DataType>() {
            Ok(ScalarType::U32)
        } else if self.dataset.data_type().is::<UInt64DataType>() {
            Ok(ScalarType::U64)
        } else if self.dataset.data_type().is::<Int8DataType>() {
            Ok(ScalarType::I8)
        } else if self.dataset.data_type().is::<Int16DataType>() {
            Ok(ScalarType::I16)
        } else if self.dataset.data_type().is::<Int32DataType>() {
            Ok(ScalarType::I32)
        } else if self.dataset.data_type().is::<Int64DataType>() {
            Ok(ScalarType::I64)
        } else if self.dataset.data_type().is::<Float32DataType>() {
            Ok(ScalarType::F32)
        } else if self.dataset.data_type().is::<Float64DataType>() {
            Ok(ScalarType::F64)
        } else if self.dataset.data_type().is::<BoolDataType>() {
            Ok(ScalarType::Bool)
        } else if self.dataset.data_type().is::<StringDataType>() {
            Ok(ScalarType::String)
        } else {
            let dtype = format!("{:?}", self.dataset.data_type());
            bail!(Unsupported(format!("unsupported data type: {dtype}")))
        }
    }

    fn shape(&self) -> Shape {
        self.dataset.shape().iter().map(|x| to_usize(*x)).collect()
    }

    fn write_block_shape(&self) -> Option<Shape> {
        // With sharding, the chunk grid is the shard grid, and a shard is rewritten whole.
        let origin = vec![0; self.dataset.dimensionality()];
        let shape = self.dataset.chunk_shape(&origin).ok()?;
        Some(shape.iter().map(|x| to_usize(x.get())).collect())
    }

    fn reshape(&mut self, shape: &Shape) -> Result<()> {
        self.store
            .prepare_change(edit::parent(self.dataset.path().as_str()))?;
        self.dataset
            .set_shape(shape.as_ref().iter().map(|x| *x as u64).collect())?;
        self.dataset.store_metadata()?;
        // The intenion of the caching API is no mutation after creation:
        // https://ossci.zulipchat.com/#narrow/channel/423692-Zarr/topic/zarrs.20.60ArrayShardedReadableExtCache.60.20.2B.20.60set_shape.60/with/595519775
        self.cache.clear();
        Ok(())
    }

    fn read_array_slice<T: BackendData, S, D>(&self, selection: &[S]) -> Result<Array<T, D>>
    where
        S: AsRef<SelectInfoElem>,
        D: Dimension,
    {
        fn read_arr<T, S, D>(dataset: &ZarrDataset, selection: &[S]) -> Result<Array<T, D>>
        where
            T: ElementOwned + BackendData + Default,
            S: AsRef<SelectInfoElem>,
            D: Dimension,
        {
            let sel = SelectInfoBounds::new(&selection, &dataset.shape())?;
            // `zarrs` decodes the chunks using rayon
            let retrieve = |subset: &ArraySubset| {
                run_isolated(|| {
                    dataset
                        .dataset
                        .retrieve_array_subset_sharded_opt::<ndarray::ArrayD<T>>(
                            &dataset.cache,
                            subset,
                            &zarrs::array::CodecOptions::default(),
                        )
                })
            };
            if let Some(array) = dataset.read_picked(&sel)? {
                Ok(array.into_dimensionality::<D>()?)
            } else if let Some(subset) = to_array_subset(&sel) {
                Ok(retrieve(&subset)?.into_dimensionality::<D>()?)
            } else {
                // Read the entire array and then select the slice.
                let arr = retrieve(&dataset.dataset.subset_all())?.into_dimensionality::<D>()?;
                select(arr.view(), selection)
            }
        }

        let bounds = SelectInfoBounds::new(&selection, &self.shape())?;
        check_memory::<T>(&bounds.out_shape())?;
        if let Some(remote) = &self.store.remote
            && let Some(array) = self.read_remote(remote, selection)?
        {
            return Ok(array);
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
            ScalarType::String => read_arr::<String, _, D>(self, selection)?.into(),
        };
        Ok(T::from_dyn_arr(array)?.into_dimensionality::<D>()?)
    }

    fn read_ranges_cast<T: BackendData>(&self, ranges: &[Range<usize>]) -> Result<Vec<T>> {
        if let Some(remote) = &self.store.remote {
            remote.check_process()?;
        }
        if ranges.len() > 1
            && let Some(items) = self.read_picked_ranges(ranges)?
        {
            return Ok(items);
        }
        read_each_range(self, ranges)
    }

    fn write_array_slice<S, T, D>(&self, arr: CowArray<'_, T, D>, selection: &[S]) -> Result<()>
    where
        T: BackendData,
        S: AsRef<SelectInfoElem>,
        D: Dimension,
    {
        fn write_array_impl<T, S>(
            container: &ZarrDataset,
            arr: &CowArray<'_, T, IxDyn>,
            selection: &[S],
        ) -> Result<()>
        where
            T: Element + Sync + 'static,
            S: AsRef<SelectInfoElem>,
        {
            let selection = SelectInfoBounds::new(&selection, &container.shape())?;
            let starts: Vec<_> = selection
                .iter()
                .filter_map(|x| {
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
            if starts.len() == selection.ndim() {
                container.cache.clear();
                let arr = arr.as_standard_layout();
                let subset = ArraySubset::new_with_start_shape(
                    starts,
                    arr.shape().iter().map(|x| *x as u64).collect(),
                )?;
                let items = arr.as_slice().context("array is not contiguous")?;
                // `zarrs` encodes the chunks using rayon
                run_isolated(|| container.dataset.store_array_subset(&subset, items))?;
            } else {
                bail!("writing to a non-contiguous selection is not supported yet");
            }
            Ok(())
        }

        match BackendData::into_dyn_arr(arr.into_dyn()) {
            DynCowArray::U8(x) => write_array_impl(self, &x, selection),
            DynCowArray::U16(x) => write_array_impl(self, &x, selection),
            DynCowArray::U32(x) => write_array_impl(self, &x, selection),
            DynCowArray::U64(x) => write_array_impl(self, &x, selection),
            DynCowArray::I8(x) => write_array_impl(self, &x, selection),
            DynCowArray::I16(x) => write_array_impl(self, &x, selection),
            DynCowArray::I32(x) => write_array_impl(self, &x, selection),
            DynCowArray::I64(x) => write_array_impl(self, &x, selection),
            DynCowArray::F32(x) => write_array_impl(self, &x, selection),
            DynCowArray::F64(x) => write_array_impl(self, &x, selection),
            DynCowArray::Bool(x) => write_array_impl(self, &x, selection),
            DynCowArray::String(x) => write_array_impl(self, &x, selection),
        }
    }
}

fn select<S, T, D>(arr: ArrayView<'_, T, D>, info: &[S]) -> Result<Array<T, D>>
where
    S: AsRef<SelectInfoElem>,
    T: Clone,
    D: Dimension,
{
    let mut view = arr.into_dyn();
    let bounds = SelectInfoBounds::new(&info, &view.shape().into())?;
    // Slice the view, then copy only once per indexed axis
    let mut picks = Vec::new();
    for (axis, x) in bounds.iter().enumerate() {
        match x {
            &SelectInfoElemBounds::Slice(s) => view.slice_axis_inplace(
                Axis(axis),
                ndarray::Slice::new(s.start.cast_signed(), Some(s.end.cast_signed()), s.step),
            ),
            SelectInfoElemBounds::Index(idx) => picks.push((axis, *idx)),
        }
    }
    let mut picks = picks.into_iter();
    let mut out = match picks.next() {
        Some((axis, idx)) => view.select(Axis(axis), idx),
        None => view.to_owned(),
    };
    for (axis, idx) in picks {
        out = out.select(Axis(axis), idx);
    }
    Ok(out.into_dimensionality::<D>()?)
}

fn str_to_prefix(s: &str) -> Result<StorePrefix> {
    if s.is_empty() {
        Ok(StorePrefix::root())
    } else {
        let s = s.trim_matches('/').to_string();
        Ok(StorePrefix::new((s + "/").as_str())?)
    }
}

fn open_group(
    store: Arc<dyn ReadableWritableListableStorageTraits>,
    path: &str,
) -> Result<Group<dyn ReadableWritableListableStorageTraits>, IoError> {
    Group::open(store, path).map_err(|e| match e {
        zarrs::group::GroupCreateError::MissingMetadata => IoError::NotFound(path.to_owned()),
        e => IoError::Other(e.into()),
    })
}

fn open_array(
    store: Arc<dyn ReadableWritableListableStorageTraits>,
    path: &str,
) -> Result<zarrs::array::Array<dyn ReadableWritableListableStorageTraits>, IoError> {
    use zarrs::array::ArrayCreateError::{MissingMetadata, StorageError as Storage};
    use zarrs_storage::StorageError;
    zarrs::array::Array::open(store, path).map_err(|e| match e {
        MissingMetadata => IoError::NotFound(path.to_owned()),
        Storage(StorageError::InvalidMetadata(..)) => {
            IoError::Other(Unsupported(e.to_string()).into())
        }
        Storage(_) => IoError::Other(e.into()),
        e => IoError::Other(Unsupported(e.to_string()).into()),
    })
}

fn canoincalize_path(path: &str) -> Cow<'_, str> {
    if path.starts_with('/') {
        path.into()
    } else {
        format!("/{path}").into()
    }
}

fn to_array_subset(info: &SelectInfoBounds) -> Option<ArraySubset> {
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

/// a direct port of <https://github.com/zarr-developers/zarr-python/blob/cdb5846c33fdc217c4ac743a5cdb3e5c54b1868c/src/zarr/core/chunk_grids.py#L831-L865>
/// for a fixed shard shape
fn compute_shard_shape(
    chunk_size: &[u64],
    element_size: u64,
    shape: &[u64],
    max_bytes: u64,
) -> Vec<u64> {
    let bytes_per_chunk = chunk_size.iter().product::<u64>() * element_size;
    if bytes_per_chunk > max_bytes {
        return chunk_size.to_vec();
    }
    let num_axes = chunk_size.len().try_into().expect("too many axes");
    let mut chunks_per_shard = 1u64;
    while (bytes_per_chunk * (chunks_per_shard + 1).pow(num_axes)) <= max_bytes
        && chunk_size
            .iter()
            .zip(shape.iter())
            .all(|(c, s)| (c * (chunks_per_shard + 1)) <= *s)
    {
        chunks_per_shard += 1;
    }
    // Unlike Python: no second shard that is mostly padding, if one more chunk covers the array
    let next = chunks_per_shard + 1;
    if chunk_size.iter().zip(shape).all(|(c, s)| c * next >= *s)
        && bytes_per_chunk * next.pow(num_axes) <= max_bytes
        && chunk_size
            .iter()
            .zip(shape)
            .any(|(c, s)| c * chunks_per_shard < *s)
    {
        chunks_per_shard = next;
    }
    let shard: Vec<u64> = chunk_size.iter().map(|c| c * chunks_per_shard).collect();
    grow_narrow_shard(&shard, chunk_size, element_size, shape, max_bytes).unwrap_or(shard)
}

/// Unlike Python: a narrow matrix, such as 1 million cells and 50 components, is not one file
/// per chunk. `None`: the array is wide, or the shard is large already.
fn grow_narrow_shard(
    shard: &[u64],
    chunk_size: &[u64],
    element_size: u64,
    shape: &[u64],
    max_bytes: u64,
) -> Option<Vec<u64>> {
    let max_bytes = max_bytes.min(REMOTE_SHARD_BYTES);
    let long = (0..shape.len()).max_by_key(|i| shape[*i].div_ceil(shard[*i]))?;
    let mut grown = shard.to_vec();
    grown[long] = chunk_size[long];
    for i in (0..shape.len()).filter(|i| *i != long) {
        if grown[i] < shape[i] {
            grown[i] += chunk_size[i];
        }
        if grown[i] < shape[i] {
            return None;
        }
    }
    let bytes = grown.iter().product::<u64>() * element_size;
    let n = shape[long]
        .div_ceil(chunk_size[long])
        .min(max_bytes / bytes);
    grown[long] *= n;
    (grown[long] > shard[long]).then_some(grown)
}

/// As in Python.
const SHARD_BYTES: u64 = 1_000_000_000;
/// Each shard is one request.
const REMOTE_SHARD_BYTES: u64 = 64 << 20;

/// Level 3 takes up to 1.5 times as long, for files of the same size.
const AUTO: Compression = Compression::Zst(1);

/// Whether to sort the data by the place of its bytes before it is compressed.
///
/// Sparse indices then take 25% less space and half the time. Decimals and matrices can take
/// twice the space.
fn is_shuffled(dtype: ScalarType, n_axes: usize) -> bool {
    use ScalarType::{I16, I32, I64, U16, U32, U64};
    n_axes == 1 && matches!(dtype, I16 | I32 | I64 | U16 | U32 | U64)
}

/// See `edit::compressor` for version 2.
fn compression(
    config: Option<Compression>,
    is_shuffled: bool,
    item_size: Option<usize>,
) -> Result<Vec<Arc<dyn BytesToBytesCodecTraits>>> {
    let blosc = |kind, level| -> Result<Arc<dyn BytesToBytesCodecTraits>> {
        let level = BloscCompressionLevel::try_from(level);
        let level = level.ok().context("invalid compression level")?;
        let shuffle = if is_shuffled {
            BloscShuffleMode::Shuffle
        } else {
            BloscShuffleMode::NoShuffle
        };
        let codec = BloscCodec::new(kind, level, None, shuffle, item_size.or(Some(1)))?;
        Ok(Arc::new(codec))
    };
    let codec = match config {
        None => return Ok(Vec::new()),
        Some(Compression::Auto) => return compression(Some(AUTO), is_shuffled, item_size),
        Some(Compression::Zst(level)) if is_shuffled => {
            blosc(BloscCompressor::Zstd, Compression::blosc_level(level))?
        }
        Some(Compression::Zst(level)) => Arc::new(ZstdCodec::new(level.into(), false)),
        Some(Compression::Lz4(level)) => blosc(BloscCompressor::LZ4, level.clamp(1, 9))?,
        Some(Compression::Gzip(level)) => Arc::new(GzipCodec::new(level.clamp(1, 9).into())?),
    };
    Ok(vec![codec])
}

/// Shard shape for an array that grows along the first axis: as wide as the array.
fn compute_growing_shard_shape(chunk_size: &[u64], element_size: u64, shape: &[u64]) -> Vec<u64> {
    const TARGET_SHARD_SIZE: u64 = 8 << 20;
    let mut shard: Vec<u64> = chunk_size
        .iter()
        .zip(shape)
        .map(|(c, s)| s.next_multiple_of(*c).max(*c))
        .collect();
    shard[0] = chunk_size[0];
    let bytes = shard.iter().product::<u64>() * element_size;
    shard[0] *= (TARGET_SHARD_SIZE / bytes).max(1);
    shard
}

fn create_dataset<T: BackendData>(
    store: &ZarrStore,
    path: &str,
    shape: &Shape,
    config: WriteConfig,
    is_growing: bool,
) -> Result<ZarrDataset> {
    let name = path.trim_matches('/');
    let is_in_draft = name.split('/').next().is_some_and(draft::is_draft);
    let is_old = || store.remote.is_some() || store.path.join(name).exists();
    if !name.is_empty() && !is_in_draft && is_old() {
        // Old chunks would become part of the new array
        draft::delete(store, name)?;
    }
    let dataset = match store.prepare_change(edit::parent(path))? {
        edit::Version::V2 => edit::new_array::<T>(store, path, shape, &config, is_growing)?,
        edit::Version::V3 => {
            let shard_bytes = if store.remote.is_some() {
                REMOTE_SHARD_BYTES
            } else {
                SHARD_BYTES
            };
            let store = store.inner.clone();
            new_empty_dataset_helper::<T, _>(store, path, shape, config, is_growing, shard_bytes)?
        }
    };
    dataset.store_metadata()?;
    let cache = zarrs::array::ArrayShardedReadableExtCache::new(&dataset);
    Ok(ZarrDataset {
        dataset,
        cache,
        store: store.clone(),
    })
}

fn new_empty_dataset_helper<T: BackendData, S: ?Sized>(
    store: Arc<S>,
    path: &str,
    shape: &Shape,
    config: WriteConfig,
    is_growing: bool,
    shard_bytes: u64,
) -> Result<zarrs::array::Array<S>> {
    let (datatype, fill) = match T::DTYPE {
        ScalarType::U8 => (data_type::uint8(), FillValue::from(0u8)),
        ScalarType::U16 => (data_type::uint16(), FillValue::from(0u16)),
        ScalarType::U32 => (data_type::uint32(), FillValue::from(0u32)),
        ScalarType::U64 => (data_type::uint64(), FillValue::from(0u64)),
        ScalarType::I8 => (data_type::int8(), FillValue::from(0i8)),
        ScalarType::I16 => (data_type::int16(), FillValue::from(0i16)),
        ScalarType::I32 => (data_type::int32(), FillValue::from(0i32)),
        ScalarType::I64 => (data_type::int64(), FillValue::from(0i64)),
        ScalarType::F32 => (data_type::float32(), FillValue::from(ZARR_NAN_F32)),
        ScalarType::F64 => (data_type::float64(), FillValue::from(ZARR_NAN_F64)),
        ScalarType::Bool => (data_type::bool(), FillValue::from(false)),
        ScalarType::String => (data_type::string(), FillValue::from("")),
    };

    let shape = shape.as_ref();
    let is_shuffled = is_shuffled(T::DTYPE, shape.len());
    let compression = compression(config.compression, is_shuffled, datatype.fixed_size())?;
    let chunk_size: Vec<u64> = match config.block_size {
        Some(s) => s
            .as_ref()
            .iter()
            .map(|x| (*x).max(1) as u64)
            .collect::<Vec<_>>(),
        _ => {
            if shape.len() == 1 {
                vec![shape[0].clamp(1, 16384) as u64]
            } else {
                shape.iter().map(|&x| x.clamp(1, 128) as u64).collect()
            }
        }
    };

    let mut use_sharding = true;
    if datatype == data_type::string() || shape.is_empty() {
        // Strings are not sharded, they are stored as a single chunk.
        // Scalars are also not sharded
        use_sharding = false;
    }

    let array = if let Some(fixed_size) = datatype.fixed_size()
        && use_sharding
    {
        let element_size = u64::try_from(fixed_size)?;
        let shape: Vec<_> = shape.iter().map(|x| *x as u64).collect();
        let shard_shape = if is_growing {
            compute_growing_shard_shape(&chunk_size, element_size, &shape)
        } else {
            compute_shard_shape(&chunk_size, element_size, &shape, shard_bytes)
        };

        let mut sharding_codec_builder = ShardingCodecBuilder::new(
            chunk_size
                .iter()
                .map(|e| NonZeroU64::try_from(*e))
                .collect::<Result<Vec<NonZeroU64>, _>>()?,
            &datatype,
        );
        sharding_codec_builder.bytes_to_bytes_codecs(compression);
        // For 1D arrays, use lexicographic ordering to improve performance for contiguous reads.
        // TODO: morton ordering for 2D, possibly: https://github.com/zarrs/zarrs/pull/364
        let mut sharding_codec = sharding_codec_builder.build();
        if shape.len() == 1 {
            sharding_codec = sharding_codec.with_subchunk_write_order(SubchunkWriteOrder::C);
        }
        zarrs::array::ArrayBuilder::new(shape, shard_shape.as_slice(), datatype, fill)
            .array_to_bytes_codec(Arc::new(sharding_codec))
            .build(store, path)?
    } else {
        zarrs::array::ArrayBuilder::new(
            shape.iter().map(|x| *x as u64).collect::<Vec<_>>(),
            chunk_size.as_slice(),
            datatype,
            fill,
        )
        .bytes_to_bytes_codecs(compression)
        .build(store, path)?
    };

    Ok(array)
}

mod edit;

/// test module
#[cfg(test)]
mod tests {
    use super::*;
    use anndata::backend::DataContainer;
    use anndata::s;
    use ndarray::{Array2, Axis, Ix2, array, concatenate};
    use ndarray_rand::RandomExt;
    use ndarray_rand::rand_distr::Uniform;
    use std::path::PathBuf;
    use tempfile::tempdir;
    use zarrs::array::ArrayShardedExt;

    pub fn with_tmp_dir<T, F: FnMut(PathBuf) -> T>(mut func: F) -> T {
        let dir = tempdir().unwrap();
        let path = dir.path().to_path_buf();
        func(path)
    }

    fn with_tmp_path<T, F: Fn(PathBuf) -> T>(func: F) -> T {
        with_tmp_dir(|dir| func(dir.join("temp")))
    }

    #[test]
    fn test_basic_ops() -> Result<()> {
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

    /// Python: `zlib.compress(np.array([1, 2], "<i4").tobytes(), 5)`
    #[test]
    fn test_zlib() -> Result<()> {
        let data = [120, 94, 99, 100, 96, 96, 96, 2, 98, 0, 0, 24, 0, 4];
        let v2 = r#"{"zarr_format": 2, "shape": [2], "chunks": [2], "dtype": "<i4",
            "compressor": {"id": "zlib", "level": 5}, "fill_value": 0, "order": "C",
            "filters": null}"#;
        let v3 = r#"{"zarr_format": 3, "node_type": "array", "shape": [2], "data_type": "int32",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}},
                {"name": "numcodecs.zlib", "configuration": {"level": 5}}],
            "fill_value": 0, "attributes": {}, "storage_transformers": []}"#;
        for (metadata, content, chunk) in [(".zarray", v2, "0"), ("zarr.json", v3, "c/0")] {
            with_tmp_path(|path| {
                std::fs::create_dir_all(path.join("x/c"))?;
                std::fs::write(path.join("x").join(metadata), content)?;
                std::fs::write(path.join("x").join(chunk), data)?;
                let data = Zarr::open(&path)?.open_dataset("x")?;
                assert_eq!(data.read_array::<i32, _>()?, array![1, 2]);
                anyhow::Ok(())
            })?;
        }
        Ok(())
    }

    #[test]
    fn test_read_only() -> Result<()> {
        with_tmp_path(|path| {
            assert!(Zarr::open(&path).is_err());
            assert!(Zarr::open_rw(&path).is_err());
            assert!(!path.exists());

            let store = Zarr::new(&path)?;
            let data = array![1, 2, 3].into_dyn();
            store.new_array_dataset("x", data.view().into(), WriteConfig::default())?;
            store.new_group("g")?.new_attr("a", 1)?;

            let store = Zarr::open(&path)?;
            let mut x = store.open_dataset("x")?;
            assert_eq!(x.read_array::<i32, IxDyn>()?, data);
            let all = [SelectInfoElem::full()];
            assert!(x.write_array_slice(data.view().into(), &all).is_err());
            assert!(x.reshape(&vec![5].into()).is_err());
            assert!(x.new_attr("a", 2).is_err());
            assert!(store.open_group("g")?.new_attr("a", 2).is_err());
            assert!(store.new_group("h").is_err());
            assert!(store.new_scalar_dataset("y", &1).is_err());
            assert!(store.delete("x").is_err());

            let store = Zarr::open_rw(&path)?;
            let x = store.open_dataset("x")?;
            assert_eq!(x.read_array::<i32, IxDyn>()?, data);
            assert_eq!(store.open_group("g")?.get_attr::<i32>("a")?, 1);
            x.write_array_slice((&data + 1).view().into(), &all)?;
            assert_eq!(x.read_array::<i32, IxDyn>()?, &data + 1);
            Ok(())
        })
    }

    #[test]
    fn test_new_keeps_other_folders() -> Result<()> {
        with_tmp_path(|path| {
            std::fs::create_dir_all(path.join("results"))?;
            std::fs::write(path.join("results/notes.txt"), "text")?;
            assert!(Zarr::new(&path).is_err());
            assert!(Zarr::new(path.join("results")).is_err());
            assert!(path.join("results/notes.txt").exists());

            // Stores, files and empty folders are replaced
            let store = path.join("store");
            std::fs::create_dir_all(&store)?;
            Zarr::new(&store)?.new_scalar_dataset("x", &1)?;
            assert!(!Zarr::new(&store)?.exists("x")?);
            std::fs::write(path.join("file"), "text")?;
            Zarr::new(path.join("file"))?;
            Ok(())
        })
    }

    #[test]
    fn test_urls() -> Result<()> {
        assert_eq!(to_url(Path::new("s3:/a/b"))?, "s3://a/b");
        assert_eq!(to_url(Path::new("s3://a/b"))?, "s3://a/b");
        assert_eq!(to_url(Path::new("http:/a:1/b"))?, "http://a:1/b");
        assert!(Zarr::new("ftp://a/b").is_err());
        assert!(!is_remote(Path::new("s3/a")));
        Ok(())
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
        with_tmp_path(|path| {
            let store = Zarr::new(path)?;
            let config = WriteConfig {
                block_size: Some(vec![2, 2].as_slice().into()),
                ..Default::default()
            };

            let group = store.new_group("group")?;
            let mut dataset =
                group.new_empty_dataset::<i32>("test", &[20, 50].as_slice().into(), config)?;

            // Repeated writes force cache clearance
            let arr = Array::random((10, 10), Uniform::new(0, 100).unwrap());
            dataset.write_array_slice(arr.view().into(), s![5..15, 10..20].as_ref())?;
            assert_eq!(
                arr,
                dataset.read_array_slice::<i32, _, _>(s![5..15, 10..20].as_ref())?
            );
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
        })
    }

    #[test]
    fn test_sharding_even() -> Result<()> {
        with_tmp_path(|path| {
            let store = Zarr::new(path)?;
            let config = WriteConfig {
                block_size: Some(vec![2, 2].as_slice().into()),
                ..Default::default()
            };

            let group = store.new_group("group")?;
            let dataset =
                group.new_empty_dataset::<i32>("test", &[50, 50].as_slice().into(), config)?;
            assert!(dataset.dataset.is_sharded());

            // At (50, 50), the shard shape is the same as the shard size because the chunking is (2, 2), which fits perfectly into the shard,
            // and each shard at (50, 50) is under a GB, so the shard shape will match the array shape.
            // Thus the chunk grid shape will be (1, 1) i.e., the ceiling of the array shape divided by shard shape.
            // zarrs considers the chunk grid to be the grid of outer chunks i.e., shards.
            let arr = Array::from_shape_vec(vec![50, 50], vec![0; 50 * 50])
                .unwrap()
                .into_dimensionality::<ndarray::Ix2>()
                .unwrap();
            dataset.write_array_slice(arr.view().into(), s![.., ..].as_ref())?;
            assert_eq!(dataset.dataset.chunk_grid_shape().to_vec(), vec![1, 1]);
            Ok(())
        })
    }

    #[test]
    fn test_sharding_covers_array() {
        let shape =
            |chunk: &[u64], shape: &[u64]| compute_shard_shape(chunk, 4, shape, SHARD_BYTES);
        assert_eq!(shape(&[2, 2], &[55, 55]), [56, 56]);
        assert_eq!(shape(&[2, 2], &[55, 110]), [56, 110]);
        assert_eq!(shape(&[16384], &[24_665_818]), [16384 * 1506]);
        assert_eq!(shape(&[16384], &[16384 * 3]), [16384 * 3]);
        assert_eq!(shape(&[16384], &[16384]), [16384]);
        assert_eq!(shape(&[3], &[2]), [3]);
        // At most 1 GB
        assert_eq!(shape(&[100_000_000], &[250_000_000]), [200_000_000]);
        assert_eq!(shape(&[1 << 30], &[1 << 31]), [1 << 30]);
        // Narrow
        assert_eq!(shape(&[128, 50], &[50_000, 50]), [50_048, 50]);
        assert_eq!(shape(&[128, 50], &[1_000_000, 50]), [128 * 2621, 50]);
        assert_eq!(shape(&[128, 128], &[50_000, 200]), [50_048, 256]);
        assert_eq!(shape(&[30, 128], &[30, 5_000]), [30, 5_120]);
        assert_eq!(shape(&[128, 128], &[1_000_000, 2_000]), [8_192, 2_048]);
        // Wide
        assert_eq!(shape(&[128, 128], &[50_000, 5_000]), [4_992, 4_992]);
    }

    #[test]
    fn test_sharding_uneven() -> Result<()> {
        with_tmp_path(|path| {
            let store = Zarr::new(path)?;
            let config = WriteConfig {
                block_size: Some(vec![2, 2].as_slice().into()),
                ..Default::default()
            };
            let shape = [55, 110].as_slice().into();
            let array = Array2::from_shape_fn((55, 110), |(i, j)| i32::try_from(i * j).unwrap());
            for (shard_bytes, grid, shard) in [
                (SHARD_BYTES, [1, 1], [56, 110]),
                // Shards of (54, 54), with a rest along each axis
                (54 * 54 * 4, [2, 3], [54, 54]),
            ] {
                let inner = store.inner.clone();
                let new = new_empty_dataset_helper::<i32, _>;
                let new = new(inner, "/x", &shape, config.clone(), false, shard_bytes)?;
                new.store_metadata()?;
                let dataset = store.open_dataset("x")?;
                assert!(dataset.dataset.is_sharded());
                dataset.write_array_slice(array.view().into(), s![.., ..].as_ref())?;
                assert_eq!(dataset.dataset.chunk_grid_shape(), grid);
                // writes go a shard at a time, not an inner chunk at a time
                assert_eq!(dataset.write_block_shape(), Some(shard.as_slice().into()));
                assert_eq!(dataset.read_array::<i32, Ix2>()?, array);
                store.delete("x")?;
            }
            Ok(())
        })
    }
}
