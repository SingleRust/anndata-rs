use crate::{
    ArrayElem,
    anndata::{
        AnnData,
        elem_io::{open_df, open_obsm},
    },
    backend::{Backend, DataContainer, GroupOp, IoError, StoreOp},
    container::{
        Axis, AxisArrays, Dim, ElemCollection, InnerDataFrameElem, Slot, StackedArrayElem,
        StackedAxisArrays, StackedDataFrame,
    },
    data::*,
    traits::{AnnDataOp, ElemCollectionOp},
};

use anyhow::{Context, Result, ensure};
use itertools::{Either, Itertools};
use polars::{
    df,
    prelude::{Column, DataFrame},
};
use std::{
    collections::{HashMap, HashSet},
    path::{Path, PathBuf},
};

pub struct AnnDataSet<B: Backend> {
    pub(crate) annotation: AnnData<B>,
    pub(crate) anndatas: Slot<StackedAnnData<B>>,
}

impl<B: Backend> std::fmt::Display for AnnDataSet<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let adatas = self.anndatas.lock();
        let Some(adatas) = adatas.as_ref() else {
            return write!(f, "closed AnnDataSet object");
        };
        write!(
            f,
            "AnnDataSet object with n_obs x n_vars = {} x {} backed at '{}'",
            adatas.n_obs,
            adatas.n_vars,
            self.annotation.filename().display(),
        )?;
        if !adatas.is_empty() {
            write!(f, "\ncontains {} AnnData objects", adatas.len())?;
        }
        if let Some(obs) = self
            .annotation
            .obs
            .lock()
            .as_ref()
            .map(InnerDataFrameElem::get_column_names)
            && !obs.is_empty()
        {
            write!(f, "\n    obs: '{}'", obs.into_iter().join("', '"))?;
        }
        if let Some(var) = self
            .annotation
            .var
            .lock()
            .as_ref()
            .map(InnerDataFrameElem::get_column_names)
            && !var.is_empty()
        {
            write!(f, "\n    var: '{}'", var.into_iter().join("', '"))?;
        }
        if let Some(keys) = self
            .annotation
            .uns
            .lock()
            .as_ref()
            .map(|x| x.keys().join("', '"))
            && !keys.is_empty()
        {
            write!(f, "\n    uns: '{keys}'")?;
        }
        if let Some(keys) = self
            .annotation
            .obsm
            .lock()
            .as_ref()
            .map(|x| x.keys().join("', '"))
            && !keys.is_empty()
        {
            write!(f, "\n    obsm: '{keys}'")?;
        }
        if let Some(keys) = self
            .annotation
            .obsp
            .lock()
            .as_ref()
            .map(|x| x.keys().join("', '"))
            && !keys.is_empty()
        {
            write!(f, "\n    obsp: '{keys}'")?;
        }
        if let Some(keys) = self
            .annotation
            .varm
            .lock()
            .as_ref()
            .map(|x| x.keys().join("', '"))
            && !keys.is_empty()
        {
            write!(f, "\n    varm: '{keys}'")?;
        }
        if let Some(keys) = self
            .annotation
            .varp
            .lock()
            .as_ref()
            .map(|x| x.keys().join("', '"))
            && !keys.is_empty()
        {
            write!(f, "\n    varp: '{keys}'")?;
        }
        Ok(())
    }
}

impl<B: Backend> AnnDataSet<B> {
    pub fn adatas(&self) -> &Slot<StackedAnnData<B>> {
        &self.anndatas
    }

    pub fn get_anno(&self) -> &AnnData<B> {
        &self.annotation
    }

    /// Create a new `AnnDataSet` file at `filename` from the given `AnnData` objects.
    ///
    /// # Errors
    ///
    /// Returns an error if an input file cannot be read, the shapes or keys are inconsistent, or the annotation file cannot be created.
    pub fn new<T, S, P>(
        data: T,
        filename: P,
        add_key: &str,
        use_absolute_path: bool,
    ) -> Result<Self>
    where
        T: IntoIterator<Item = (S, AnnData<B>)>,
        S: ToString,
        P: AsRef<Path>,
    {
        let adatas = data.into_iter().map(|(key, x)| (key.to_string(), x));
        Self::from_open(&mut adatas.collect(), filename, add_key, use_absolute_path)
    }

    /// Like [`Self::new`], but if this fails, `adatas` still has the objects.
    ///
    /// # Errors
    ///
    /// See [`Self::new`].
    pub fn from_open(
        adatas: &mut Vec<(String, AnnData<B>)>,
        filename: impl AsRef<Path>,
        add_key: &str,
        use_absolute_path: bool,
    ) -> Result<Self> {
        for (_, adata) in &*adatas {
            utils::check_output(&adata.filename(), filename.as_ref())?;
        }
        let mut annotation = AnnData::new(filename)?;

        // Set VAR.
        let first = &adatas.first().context("no AnnData objects")?.1;
        let var_names = first.var_names()?;
        let n_vars = first.n_vars()?;
        annotation.n_vars = Dim::new(n_vars);
        if !var_names.is_empty() {
            annotation.set_var_names(var_names.clone())?;
        }

        let mut n_obs = 0;
        let mut file_keys = Vec::new();
        let mut add_keys = Vec::new();
        let mut xs = Vec::new();
        let mut obs_names = Vec::new();
        let mut obs = Vec::new();
        let mut obsm = Vec::new();
        let mut uns = Vec::new();

        for (key, adata) in &*adatas {
            ensure!(
                adata.var_names()? == var_names,
                "var_names mismatch when stacking AnnData objects"
            );

            n_obs += adata.n_obs()?;
            xs.push(adata.get_x().clone());
            adata
                .obs_names()?
                .into_iter()
                .for_each(|x| obs_names.push(x.clone()));
            obs.push(adata.obs.clone());
            obsm.push(adata.obsm.clone());
            uns.push(adata.uns.clone());

            add_keys.extend(vec![key.clone(); adata.n_obs()?]);
            file_keys.push(key.clone());
        }

        // Set OBS.
        annotation.n_obs = Dim::new(n_obs);
        if !obs_names.is_empty() && obs_names.len() == n_obs {
            annotation.set_obs_names(obs_names.into())?;
        }
        annotation.set_obs(df!(add_key => add_keys)?)?;
        annotation.write_placeholders(n_obs, n_vars)?;

        // Set UNS. UNS includes children anndata locations and shared elements.
        let filenames: Vec<_> = adatas
            .iter()
            .map(|(_, x)| {
                let mut filename = x.filename();
                if use_absolute_path && !is_url(&filename) {
                    filename = std::fs::canonicalize(filename)?;
                }
                anyhow::Ok(filename.display().to_string())
            })
            .try_collect()?;
        annotation.uns()?.add(
            "AnnDataSet",
            df!("keys" => file_keys, "file_path" => filenames)?,
        )?;

        // Add shared uns elements.
        let shared_keys: HashSet<String> = uns
            .iter()
            .map(|x| x.keys().map(HashSet::from_iter))
            .process_results(|sets| sets.reduce(|a, b| a.intersection(&b).cloned().collect()))?
            .unwrap_or_default();
        for key in shared_keys {
            let get = |x: &ElemCollection<B>| {
                x.get_item::<Data>(&key)?
                    .with_context(|| format!("uns key '{key}' is missing"))
            };
            if uns.iter().map(get).process_results(|mut x| x.all_equal())?
                && let Some(first) = uns.first()
            {
                annotation.uns()?.add(&key, get(first)?)?;
            }
        }

        let x = StackedArrayElem::new_optional(xs)?;
        let obs = StackedDataFrame::new(obs)?;
        let obsm = StackedAxisArrays::new(Axis::Row, &obsm)?;
        let anndatas = StackedAnnData {
            files: adatas.drain(..).map(|(_, x)| x.file).collect(),
            n_obs,
            n_vars,
            x,
            obs,
            obsm,
        };

        Ok(Self {
            annotation,
            anndatas: Slot::new(anndatas),
        })
    }

    /// Open an existing `AnnDataSet` store.
    ///
    /// # Errors
    ///
    /// Returns an error if the annotation cannot be opened or the referenced `AnnData` files cannot be located or opened.
    pub fn open<P: AsRef<Path>>(
        file: B::Store,
        adata_files_update: Option<Result<HashMap<String, P>, P>>,
    ) -> Result<Self> {
        let annotation: AnnData<B> = AnnData::open(file)?;
        let file_path = annotation
            .filename()
            .read_link()
            .unwrap_or(annotation.filename())
            .clone();

        let adata_files = match adata_files_update {
            None => update_anndata_locations_by_map(&annotation, &HashMap::<String, P>::new())?,
            Some(Ok(adata_files)) => update_anndata_locations_by_map(&annotation, &adata_files)?,
            Some(Err(dir)) => update_anndata_location_dir(&annotation, dir)?,
        };

        let files: Vec<_> = adata_files
            .into_iter()
            .map(|(_, path)| {
                if path.is_absolute() || is_url(&path) {
                    B::open(path)
                } else {
                    B::open(file_path.parent().unwrap_or(Path::new("./")).join(path))
                }
            })
            .collect::<Result<_>>()?;

        let n_obs = annotation.n_obs()?;
        let n_vars = annotation.n_vars()?;
        let mut anndatas = StackedAnnData::new(files, n_obs, n_vars)?;
        if annotation.var.is_none()
            && let Some(x) = &anndatas.x
        {
            anndatas.n_vars = x.shape()[1];
            annotation.set_n_vars(anndatas.n_vars)?;
        }
        anndatas.check_shape()?;
        Ok(Self {
            annotation,
            anndatas: Slot::new(anndatas),
        })
    }

    fn check_output(&self, out: &Path) -> Result<()> {
        let anndatas = self.anndatas.inner()?;
        anndatas
            .files
            .iter()
            .try_for_each(|x| utils::check_output(&x.filename(), out))
    }

    /// Convert `AnnDataSet` to `AnnData` object
    ///
    /// # Errors
    ///
    /// Returns an error if the output file cannot be written or `X` cannot be copied.
    pub fn to_adata<O: Backend, P: AsRef<Path>>(&self, out: P, copy_x: bool) -> Result<AnnData<O>> {
        self.check_output(out.as_ref())?;
        self.annotation.write::<O, _>(&out, None, None)?;
        let adata = AnnData::open(O::open_rw(&out)?)?;
        if copy_x && let Some(x) = &self.anndatas.inner()?.x {
            x.chunked::<ArrayData>(500)?
                .map_ok(|x| x.0)
                .process_results(|iter| adata.set_x_from_iter(iter))??;
        }
        Ok(adata)
    }

    /// Convert a subset of the `AnnDataSet` to an `AnnData` object.
    ///
    /// # Errors
    ///
    /// Returns an error if the selection is invalid, the output file cannot be written, or `X` cannot be copied.
    pub fn to_adata_select<O, P, S>(&self, select: S, out: P, copy_x: bool) -> Result<AnnData<O>>
    where
        O: Backend,
        P: AsRef<Path>,
        S: AsRef<[SelectInfoElem]>,
    {
        self.check_output(out.as_ref())?;
        self.annotation.write_select::<O, _, _>(&select, &out)?;
        let adata = AnnData::open(O::open_rw(&out)?)?;
        if copy_x && let Some(x) = &self.anndatas.inner()?.x {
            adata.set_x(x.select::<ArrayData, _>(select.as_ref())?)?;
        }
        Ok(adata)
    }

    /// Convert `AnnDataSet` to `AnnData` object
    ///
    /// # Errors
    ///
    /// Returns an error if `X` cannot be copied, the dataset is already closed, or the backend fails to close a file.
    pub fn into_adata(self, copy_x: bool) -> Result<AnnData<B>> {
        if copy_x && let Some(x) = &self.anndatas.inner()?.x {
            x.chunked::<ArrayData>(500)?
                .map_ok(|x| x.0)
                .process_results(|iter| self.annotation.set_x_from_iter(iter))??;
        }
        for ann in self
            .anndatas
            .extract()
            .context("AnnDataSet is already closed")?
            .files
        {
            ann.close()?;
        }
        Ok(self.annotation)
    }

    /// Close the `AnnDataSet` and all `AnnData` files it references.
    ///
    /// # Errors
    ///
    /// Returns an error if the dataset is already closed or the backend fails to close a file.
    pub fn close(self) -> Result<()> {
        self.annotation.close()?;
        for ann in self
            .anndatas
            .extract()
            .context("AnnDataSet is already closed")?
            .files
        {
            ann.close()?;
        }
        Ok(())
    }
}

/// Update the locations of `AnnData` files.
fn update_anndata_locations_by_map<B: Backend, P: AsRef<Path>>(
    ann: &AnnData<B>,
    new_locations: &HashMap<String, P>,
) -> Result<Vec<(String, PathBuf)>> {
    update_anndata_locations(ann, |key, _| {
        Ok(new_locations.get(key).map(|x| x.as_ref().to_path_buf()))
    })
}

/// Point `AnnData` files to the files with the same names in `dir`.
fn update_anndata_location_dir<B: Backend, P: AsRef<Path>>(
    ann: &AnnData<B>,
    dir: P,
) -> Result<Vec<(String, PathBuf)>> {
    // Non-UTF-8 file names can't match any stored (UTF-8) file name.
    let file_map: HashMap<String, PathBuf> = std::fs::read_dir(dir)?
        .filter_map_ok(|entry| Some((entry.file_name().into_string().ok()?, entry.path())))
        .try_collect()?;
    update_anndata_locations(ann, |_, path| {
        path.file_name()
            .and_then(|name| file_map.get(name.to_str()?))
            .map(std::fs::canonicalize)
            .transpose()
            .map_err(Into::into)
    })
}

fn is_url(path: &Path) -> bool {
    path.to_str().is_some_and(|x| x.contains("://"))
}

/// Apply `relocate` to each (key, path) stored in `uns["AnnDataSet"]`, and save the result if anything changed.
fn update_anndata_locations<B: Backend>(
    ann: &AnnData<B>,
    mut relocate: impl FnMut(&str, &Path) -> Result<Option<PathBuf>>,
) -> Result<Vec<(String, PathBuf)>> {
    let df: DataFrame = ann
        .uns()?
        .get_item("AnnDataSet")?
        .context("key 'AnnDataSet' is not present")?;
    let keys = df.column("keys")?;
    let mut changed = false;
    let new_files: Vec<(String, PathBuf)> = as_str_vec(keys)?
        .into_iter()
        .zip_eq(as_str_vec(df.column("file_path")?)?)
        .map(|(key, path)| {
            let path = PathBuf::from(path);
            let path = match relocate(&key, &path)? {
                Some(new_path) => {
                    changed = true;
                    new_path
                }
                None => path,
            };
            anyhow::Ok((key, path))
        })
        .try_collect()?;
    if changed {
        let file_paths: Vec<&str> = new_files
            .iter()
            .map(|(_, path)| path.to_str().context("non-UTF-8 path"))
            .try_collect()?;
        let data = DataFrame::new_infer_height(vec![
            keys.clone(),
            Column::new("file_path".into(), file_paths),
        ])?;
        ann.uns()?.add("AnnDataSet", data)?;
    }
    Ok(new_files)
}

pub struct StackedAnnData<B: Backend> {
    files: Vec<B::Store>,
    pub(crate) n_obs: usize,
    pub(crate) n_vars: usize,
    /// `None` if the files have no `X`.
    pub(crate) x: Option<StackedArrayElem<B>>,
    pub(crate) obs: StackedDataFrame<B>,
    pub(crate) obsm: StackedAxisArrays<B>,
}

impl<B: Backend> std::fmt::Display for StackedAnnData<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Stacked AnnData objects:")?;
        write!(
            f,
            "\n    obs: '{}'",
            self.obs.get_column_names().iter().join("', '")
        )?;
        write!(f, "\n    obsm: '{}'", self.obsm.keys().join("', '"))?;
        Ok(())
    }
}

impl<B: Backend> StackedAnnData<B> {
    fn new(files: Vec<B::Store>, n_obs: usize, n_vars: usize) -> Result<Self> {
        let mut xs = Vec::new();
        let mut obs = Vec::new();
        let mut obsm = Vec::new();
        for file in &files {
            let x = match DataContainer::open(file, "X") {
                Ok(container) => ArrayElem::try_from(container)?,
                Err(IoError::NotFound(_)) => Slot::none(),
                Err(e) => return Err(e.into()),
            };
            xs.push(x);

            obs.push(open_df(file, "obs")?);
            obsm.push(match file.open_group("obsm") {
                Ok(group) => open_obsm(group, None)?,
                Err(IoError::NotFound(_)) => AxisArrays::empty(),
                Err(e) => return Err(e.into()),
            });
        }
        Ok(Self {
            files,
            n_obs,
            n_vars,
            x: StackedArrayElem::new_optional(xs)?,
            obs: StackedDataFrame::new(obs)?,
            obsm: StackedAxisArrays::new(Axis::Row, &obsm)?,
        })
    }

    /// Whether the files still have the size that they had when the set was made.
    fn check_shape(&self) -> Result<()> {
        let x = self.x.as_ref().map(|x| x.shape());
        let obs = (!self.obs.is_empty()).then(|| self.obs.height());
        let obsm = self.obsm.data.values().map(|x| x.shape()[0]);
        let n_obs = x.iter().map(|x| x[0]).chain(obs).chain(obsm);
        for (axis, expected, found) in n_obs
            .map(|n| ("rows", self.n_obs, n))
            .chain(x.iter().map(|x| ("columns", self.n_vars, x[1])))
        {
            ensure!(
                found == expected,
                "the files of this data set were changed: they have {found} {axis}, not {expected}"
            );
        }
        Ok(())
    }

    #[must_use]
    pub fn n_obs(&self) -> usize {
        self.n_obs
    }

    #[must_use]
    pub fn n_vars(&self) -> usize {
        self.n_vars
    }

    #[must_use]
    pub fn get_x(&self) -> Option<&StackedArrayElem<B>> {
        self.x.as_ref()
    }

    #[must_use]
    pub fn get_obs(&self) -> &StackedDataFrame<B> {
        &self.obs
    }

    #[must_use]
    pub fn get_obsm(&self) -> &StackedAxisArrays<B> {
        &self.obsm
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.files.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.files.is_empty()
    }
}

fn as_str_vec(series: &Column) -> Result<Vec<String>> {
    let values = if let Ok(s) = series.str() {
        Either::Left(s.iter())
    } else {
        Either::Right(series.cat32()?.iter_str())
    };
    values
        .map(|x| x.map(str::to_string).context("unexpected null value"))
        .collect()
}
