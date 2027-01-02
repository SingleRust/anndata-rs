mod dataset;
pub(crate) mod elem_io;

pub use dataset::{AnnDataSet, StackedAnnData};
use elem_io::{open_df, open_mappings};

use crate::{
    ArrayElemOp, AxisArraysOp,
    backend::{Backend, DataContainer, DataType, Draft, Hidden, IoError, StoreOp, write_file},
    container::{
        ArrayElem, AxisArrays, Changes, DataFrameElem, Dim, ElemCollection, InnerArrayElem,
        InnerDataFrameElem, Slot, create_placeholder, stage_placeholder, write_placeholder,
    },
    data::{
        ArrayData, DataFrameIndex, SelectInfoElem, SelectInfoElemBounds, Selectable, Shape,
        array::Categories, utils,
    },
    traits::AnnDataOp,
};

use anyhow::{Result, bail, ensure};
use itertools::Itertools;
use polars::prelude::DataFrame;
use std::{
    collections::HashSet,
    path::{Path, PathBuf},
};

/// Represents an annotated data object backed by a specified backend.
pub struct AnnData<B: Backend> {
    /// The file storage backend.
    pub(crate) file: B::Store,
    /// Number of observations (rows).
    pub(crate) n_obs: Dim,
    /// Number of variables (columns).
    pub(crate) n_vars: Dim,
    /// Data matrix.
    pub(crate) x: ArrayElem<B>,
    /// Observations metadata.
    pub(crate) obs: DataFrameElem<B>,
    /// Observation multi-dimensional annotation.
    pub(crate) obsm: AxisArrays<B>,
    /// Observation pairwise annotation.
    pub(crate) obsp: AxisArrays<B>,
    /// Variables metadata.
    pub(crate) var: DataFrameElem<B>,
    /// Variable multi-dimensional annotation.
    pub(crate) varm: AxisArrays<B>,
    /// Variable pairwise annotation.
    pub(crate) varp: AxisArrays<B>,
    /// Unstructured annotation.
    pub(crate) uns: ElemCollection<B>,
    /// Layers of data.
    pub(crate) layers: AxisArrays<B>,
    pub(crate) changes: Changes,
}

impl<B: Backend> std::fmt::Debug for AnnData<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(self, f)
    }
}

impl<B: Backend> std::fmt::Display for AnnData<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "AnnData object with n_obs × n_vars = {} × {} backed at '{}'",
            self.n_obs.get(),
            self.n_vars.get(),
            self.filename().display()
        )?;
        if let Some(obs) = self
            .obs
            .lock()
            .as_ref()
            .map(InnerDataFrameElem::get_column_names)
            && !obs.is_empty()
        {
            write!(f, "\n    obs: '{}'", obs.into_iter().join("', '"))?;
        }
        if let Some(var) = self
            .var
            .lock()
            .as_ref()
            .map(InnerDataFrameElem::get_column_names)
            && !var.is_empty()
        {
            write!(f, "\n    var: '{}'", var.into_iter().join("', '"))?;
        }
        if let Some(keys) = self.uns.lock().as_ref().map(|x| x.keys().join("', '"))
            && !keys.is_empty()
        {
            write!(f, "\n    uns: '{keys}'")?;
        }
        if let Some(keys) = self.obsm.lock().as_ref().map(|x| x.keys().join("', '"))
            && !keys.is_empty()
        {
            write!(f, "\n    obsm: '{keys}'")?;
        }
        if let Some(keys) = self.obsp.lock().as_ref().map(|x| x.keys().join("', '"))
            && !keys.is_empty()
        {
            write!(f, "\n    obsp: '{keys}'")?;
        }
        if let Some(keys) = self.varm.lock().as_ref().map(|x| x.keys().join("', '"))
            && !keys.is_empty()
        {
            write!(f, "\n    varm: '{keys}'")?;
        }
        if let Some(keys) = self.varp.lock().as_ref().map(|x| x.keys().join("', '"))
            && !keys.is_empty()
        {
            write!(f, "\n    varp: '{keys}'")?;
        }
        if let Some(keys) = self.layers.lock().as_ref().map(|x| x.keys().join("', '"))
            && !keys.is_empty()
        {
            write!(f, "\n    layers: '{keys}'")?;
        }
        Ok(())
    }
}

impl<B: Backend> AnnData<B> {
    /// Get the data matrix.
    pub fn get_x(&self) -> &ArrayElem<B> {
        &self.x
    }

    /// Get the observations metadata.
    pub fn get_obs(&self) -> &DataFrameElem<B> {
        &self.obs
    }

    /// Get the variables metadata.
    pub fn get_var(&self) -> &DataFrameElem<B> {
        &self.var
    }

    /// Open an existing `AnnData` store.
    ///
    /// # Errors
    ///
    /// Returns an error if the store cannot be read, e.g. a field is malformed or the shapes of fields disagree.
    pub fn open(file: B::Store) -> Result<Self> {
        let n_obs = Dim::empty();
        let n_vars = Dim::empty();

        // Read X
        let x = match DataContainer::open(&file, "X") {
            Ok(container) => {
                let x = ArrayElem::try_from(container)?;
                let shape = x.inner()?.shape().clone();
                ensure!(shape.ndim() >= 2, "X must have at least 2 dimensions");
                n_obs.try_set(shape[0])?;
                n_vars.try_set(shape[1])?;
                x
            }
            Err(IoError::NotFound(_)) => Slot::none(),
            Err(e) => return Err(e.into()),
        };

        // Read obs
        let obs = open_df(&file, "obs")?;
        if let Some(obs) = obs.lock().as_ref() {
            n_obs.try_set(obs.height())?;
        }

        // Read var
        let var = open_df(&file, "var")?;
        if let Some(var) = var.lock().as_ref() {
            n_vars.try_set(var.height())?;
        }

        if x.is_none() && obs.is_none() && var.is_none() {
            file.check_exists()?;
        }

        let changes = Changes::default();
        let (obsm, obsp, varm, varp, uns, layers) =
            open_mappings(&file, &n_obs, &n_vars, &changes)?;

        Ok(Self {
            file,
            n_obs,
            n_vars,
            x,
            obs,
            obsm,
            obsp,
            var,
            varm,
            varp,
            uns,
            layers,
            changes,
        })
    }

    /// Create a new `AnnData` file.
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be created or its groups cannot be initialized.
    pub fn new<P: AsRef<Path>>(filename: P) -> Result<Self> {
        Self::in_new_file(B::new(filename)?)
    }

    fn in_new_file(file: B::Store) -> Result<Self> {
        let n_obs = Dim::empty();
        let n_vars = Dim::empty();
        let changes = Changes::default();
        let (obsm, obsp, varm, varp, uns, layers) =
            open_mappings(&file, &n_obs, &n_vars, &changes)?;
        for name in ["obs", "var"] {
            create_placeholder::<B, _>(&file, name, 0)?;
        }
        Ok(Self {
            x: Slot::none(),
            obs: Slot::none(),
            var: Slot::none(),
            obsm,
            obsp,
            varm,
            varp,
            uns,
            layers,
            file,
            n_obs,
            n_vars,
            changes,
        })
    }

    /// Set the names of `table`, and of the data frames in `arrays`.
    pub(crate) fn set_names(
        &self,
        table: &DataFrameElem<B>,
        arrays: &AxisArrays<B>,
        index: DataFrameIndex,
    ) -> Result<()> {
        let mut table = table.inner()?;
        let mut draft = Draft::new(self.file.clone());
        let name = table.stage_index(&mut draft, &index)?;
        commit_with_names(draft, Some(table.container()), arrays, &index)?;
        table.use_index(index, &name)
    }

    /// Set `obs` and the names of its rows in one step.
    ///
    /// # Errors
    ///
    /// Returns an error if the lengths do not fit, or writing fails. Then nothing is changed.
    pub fn set_obs_with_names(&self, obs: DataFrame, names: DataFrameIndex) -> Result<()> {
        self.set_table("obs", (&self.obs, &self.n_obs, &self.obsm), obs, names)
    }

    /// Set `var` and the names of its rows in one step.
    ///
    /// # Errors
    ///
    /// Returns an error if the lengths do not fit, or writing fails. Then nothing is changed.
    pub fn set_var_with_names(&self, var: DataFrame, names: DataFrameIndex) -> Result<()> {
        self.set_table("var", (&self.var, &self.n_vars, &self.varm), var, names)
    }

    fn set_table(
        &self,
        name: &str,
        (table, n, arrays): (&DataFrameElem<B>, &Dim, &AxisArrays<B>),
        data: DataFrame,
        names: DataFrameIndex,
    ) -> Result<()> {
        let _changes = self.changes.lock();
        ensure!(
            data.width() == 0 || data.height() == names.len(),
            "'{name}' has {} rows, but {} names",
            data.height(),
            names.len()
        );
        let len = names.len();
        n.check(len)?;
        let mut slot = table.lock();
        if let Some(table) = slot.as_mut() {
            let mut draft = Draft::new(self.file.clone());
            let new = table.stage_with_names(&mut draft, data, names)?;
            commit_with_names(draft, Some(table.container()), arrays, &new.1)?;
            table.finish_subset(new);
        } else {
            let new = InnerDataFrameElem::new(&self.file, name, Some(names.clone()), &data)?;
            *slot = Some(new);
            self.set_frame_names(arrays, &names)?;
        }
        n.set(len);
        Ok(())
    }

    /// Set the names of the data frames in `obsm` or `varm`.
    pub(crate) fn set_frame_names(
        &self,
        arrays: &AxisArrays<B>,
        index: &DataFrameIndex,
    ) -> Result<()> {
        commit_with_names(Draft::new(self.file.clone()), None, arrays, index)
    }

    /// Replace `obs` or `var` with a placeholder of `n` rows.
    pub(crate) fn delete_table(
        &self,
        name: &str,
        table: &DataFrameElem<B>,
        arrays: &AxisArrays<B>,
        n: usize,
    ) -> Result<()> {
        let mut slot = table.lock();
        if let Some(x) = slot.as_mut() {
            let mut draft = Draft::new(self.file.clone());
            stage_placeholder(&mut draft, name, n)?;
            commit_with_names(draft, Some(x.container()), arrays, &n.into())?;
            *slot = None;
            return Ok(());
        }
        write_placeholder::<B>(&self.file, name, n)
    }

    pub(crate) fn check_x_shape(&self, shape: &Shape) -> Result<()> {
        ensure!(
            shape.ndim() >= 2,
            "X must be a N dimensional array, where N >= 2"
        );
        self.n_obs.check(shape[0])?;
        self.n_vars.check(shape[1])
    }

    /// Set dimensions that were not known before the new `X`.
    pub(crate) fn finish_set_x(&self, shape: &Shape) -> Result<()> {
        self.n_obs.set(shape[0]);
        self.n_vars.set(shape[1]);
        self.write_placeholders(shape[0], shape[1])
    }

    /// Python cannot open files without `obs` and `var`.
    pub(crate) fn write_placeholders(&self, n_obs: usize, n_vars: usize) -> Result<()> {
        if self.obs.is_none() {
            write_placeholder::<B>(&self.file, "obs", n_obs)?;
        }
        if self.var.is_none() {
            write_placeholder::<B>(&self.file, "var", n_vars)?;
        }
        Ok(())
    }

    /// Write the `AnnData` object to a new file.
    ///
    /// # Arguments
    ///
    /// * `filename` - The path to the output file.
    /// * `partial` - If Some, writes only the specified fields. If None, writes all fields.
    ///   This can be useful for saving space when only a subset of the data is needed.
    ///   Possible fields are: "X", "obs", "var", "obsm", "obsp", "varm", "varp", "uns", "layers".
    /// * `chunk_size` - If None, writes the entire data matrix at once. Otherwise,
    ///   writes the data matrix in chunks of the specified size.
    ///   This can be useful for saving large datasets that do not fit into memory.
    ///
    /// # Errors
    ///
    /// Returns an error if the output file cannot be created or a field cannot be read or written.
    pub fn write<O: Backend, P: AsRef<Path>>(
        &self,
        filename: P,
        partial: Option<HashSet<String>>,
        chunk_size: Option<usize>,
    ) -> Result<()> {
        let saved_fields = match partial {
            Some(set) => set,
            None => [
                "X", "obs", "var", "obsm", "obsp", "varm", "varp", "uns", "layers",
            ]
            .into_iter()
            .map(String::from)
            .collect(),
        };

        utils::check_output(&self.filename(), filename.as_ref())?;
        write_file::<O>(filename.as_ref(), |path| {
            let file = O::new(path)?;
            let hidden = Hidden::<O>::new(file.clone(), "")?;
            let adata = AnnData::<O>::in_new_file(file)?;

            adata.set_n_obs(self.n_obs()?)?;
            adata.set_n_vars(self.n_vars()?)?;

            if !self.get_obs().is_none() && saved_fields.contains("obs") {
                let (obs, categories) = read_table(&self.obs)?;
                adata.new_table("obs", &adata.obs, self.obs_names()?, &obs, &categories)?;
            }
            if !self.get_var().is_none() && saved_fields.contains("var") {
                let (var, categories) = read_table(&self.var)?;
                adata.new_table("var", &adata.var, self.var_names()?, &var, &categories)?;
            }

            if saved_fields.contains("X") {
                // Chunks are rows, which columns of CSC don't have
                let is_csc = matches!(self.x.dtype(), Some(DataType::CscMatrix { .. }));
                if let Some(chunk_size) = chunk_size.filter(|_| !is_csc) {
                    if let Some(chunks) = self.x.chunks::<ArrayData>(chunk_size)? {
                        chunks
                            .map_ok(|x| x.0)
                            .process_results(|iter| adata.set_x_from_iter(iter))??;
                    }
                } else if let Some(x) = self.x.read::<ArrayData>()? {
                    adata.set_x(x)?;
                }
            }

            if saved_fields.contains("obsm") {
                self.obsm()?
                    .iter_item::<ArrayData>()?
                    .process_results(|it| adata.set_obsm(it))??;
            }
            if saved_fields.contains("obsp") {
                self.obsp()?
                    .iter_item::<ArrayData>()?
                    .process_results(|it| adata.set_obsp(it))??;
            }
            if saved_fields.contains("varm") {
                self.varm()?
                    .iter_item::<ArrayData>()?
                    .process_results(|it| adata.set_varm(it))??;
            }
            if saved_fields.contains("varp") {
                self.varp()?
                    .iter_item::<ArrayData>()?
                    .process_results(|it| adata.set_varp(it))??;
            }
            if saved_fields.contains("uns") {
                self.uns.copy_to(&adata.uns)?;
            }
            if saved_fields.contains("layers") {
                self.layers()?
                    .iter_item::<ArrayData>()?
                    .process_results(|it| adata.set_layers(it))??;
            }

            adata.write_placeholders(self.n_obs()?, self.n_vars()?)?;
            hidden.show()?;
            adata.close()
        })
    }

    /// Write a subset of the `AnnData` object to a new file.
    ///
    /// # Errors
    ///
    /// Returns an error if the selection has fewer than two axes or is out of bounds, or a field cannot be read or written.
    pub fn write_select<O, S, P>(&self, selection: S, filename: P) -> Result<()>
    where
        O: Backend,
        S: AsRef<[SelectInfoElem]>,
        P: AsRef<Path>,
    {
        // Extra axes beyond obs/var are passed through to N-D X and layers below.
        let [obs_idx, var_idx, ..] = selection.as_ref() else {
            bail!("write_select needs at least an obs and a var selection");
        };
        let full = SelectInfoElem::full();
        let n_obs = SelectInfoElemBounds::new(&obs_idx, self.n_obs()?)?.len();
        let n_vars = SelectInfoElemBounds::new(&var_idx, self.n_vars()?)?.len();
        utils::check_output(&self.filename(), filename.as_ref())?;
        write_file::<O>(filename.as_ref(), |path| {
            let file = O::new(path)?;
            let hidden = Hidden::<O>::new(file.clone(), "")?;
            let adata = AnnData::<O>::in_new_file(file)?;
            adata.set_n_obs(n_obs)?;
            adata.set_n_vars(n_vars)?;

            if !self.get_obs().is_none() {
                let (obs, categories) = read_table(&self.obs)?;
                let obs = Selectable::select_axis(&obs, 0, obs_idx)?;
                let names = self.obs_names()?.select(obs_idx)?;
                adata.new_table("obs", &adata.obs, names, &obs, &categories.only_used())?;
            }
            if !self.get_var().is_none() {
                let (var, categories) = read_table(&self.var)?;
                let var = Selectable::select_axis(&var, 0, var_idx)?;
                let names = self.var_names()?.select(var_idx)?;
                adata.new_table("var", &adata.var, names, &var, &categories.only_used())?;
            }

            if let Some(x) = self.x.slice::<ArrayData, _>(&selection)? {
                adata.set_x(x)?;
            }

            self.obsm()?
                .iter_item_slice::<ArrayData, _>([obs_idx.clone(), full.clone()])?
                .process_results(|it| adata.set_obsm(it))??;
            self.obsp()?
                .iter_item_slice::<ArrayData, _>([obs_idx.clone(), obs_idx.clone()])?
                .process_results(|it| adata.set_obsp(it))??;
            self.varm()?
                .iter_item_slice::<ArrayData, _>([var_idx.clone(), full])?
                .process_results(|it| adata.set_varm(it))??;
            self.varp()?
                .iter_item_slice::<ArrayData, _>([var_idx.clone(), var_idx.clone()])?
                .process_results(|it| adata.set_varp(it))??;
            self.uns.copy_to(&adata.uns)?;
            self.layers()?
                .iter_item_slice::<ArrayData, _>(&selection)?
                .process_results(|it| adata.set_layers(it))??;

            adata.write_placeholders(n_obs, n_vars)?;
            hidden.show()?;
            adata.close()
        })
    }

    /// Write `obs` or `var` of a new file.
    fn new_table(
        &self,
        name: &str,
        table: &DataFrameElem<B>,
        index: DataFrameIndex,
        data: &DataFrame,
        categories: &Categories,
    ) -> Result<()> {
        table.insert(InnerDataFrameElem::with_categories(
            &self.file,
            name,
            Some(index),
            data,
            categories,
        )?);
        Ok(())
    }

    /// Get the filename of the `AnnData` file.
    pub fn filename(&self) -> PathBuf {
        self.file.filename()
    }

    /// Close the `AnnData` object and release all resources.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to close the file.
    pub fn close(self) -> Result<()> {
        macro_rules! close {
            ($($name:ident),*) => {
                $(
                self.$name.drop();
                )*
            };
        }
        self.x.drop();
        self.obs.drop();
        self.var.drop();
        close!(obsm, obsp, varm, varp, uns, layers);
        self.file.close()
    }

    /// Subset the `AnnData` object based on a selection.
    ///
    /// # Errors
    ///
    /// Returns an error if the selection is not 2D or is out of bounds, or a field cannot be subset.
    pub fn subset<S>(&self, selection: S) -> Result<()>
    where
        S: AsRef<[SelectInfoElem]>,
    {
        let _changes = self.changes.lock();
        let slice = selection.as_ref();
        ensure!(
            slice.len() == 2,
            format!("subset only supports 2D selections, got {}", slice.len())
        );
        ensure!(
            !self.file.is_read_only(),
            "cannot subset {}: the file is open read-only",
            self.filename().display()
        );
        let obs_ix = &slice[0];
        let var_ix = &slice[1];
        // Check the selection before modifying anything
        let new_len = |ix, dim: &Dim| {
            let dim = dim.lock();
            (!dim.is_empty())
                .then(|| anyhow::Ok(SelectInfoElemBounds::new(ix, dim.get())?.len()))
                .transpose()
        };
        let new_n_obs = new_len(obs_ix, &self.n_obs)?;
        let new_n_vars = new_len(var_ix, &self.n_vars)?;

        // All in one draft: parts of different sizes would not fit together.
        let mut draft = Draft::new(self.file.clone());
        let mut x = self.x.lock();
        let new_x = x
            .as_ref()
            .map(|x| x.stage_subset(&mut draft, slice, None))
            .transpose()?;
        let mut obs = self.obs.lock();
        let (obsm, obsp) = (self.obsm.lock(), self.obsp.lock());
        let mut var = self.var.lock();
        let (varm, varp) = (self.varm.lock(), self.varp.lock());
        let layers = self.layers.lock();
        let (mut arrays, mut tables) = (Vec::new(), Vec::new());
        for (name, table, rows, n, axis_arrays) in [
            ("obs", &mut obs, obs_ix, new_n_obs, [&obsm, &obsp]),
            ("var", &mut var, var_ix, new_n_vars, [&varm, &varp]),
        ] {
            let n = n.unwrap_or(0);
            let index = if let Some(table) = table.as_mut() {
                let new = table.stage_subset(&mut draft, &[rows, &SelectInfoElem::full()])?;
                let index = new.1.clone();
                tables.push((table, new));
                index
            } else {
                stage_placeholder(&mut draft, name, n)?;
                n.into()
            };
            let index = (!index.is_empty()).then_some(&index);
            for x in axis_arrays.into_iter().filter_map(|x| x.as_ref()) {
                arrays.extend(x.stage_subset(&mut draft, rows, rows, index)?);
            }
        }
        if let Some(layers) = layers.as_ref() {
            arrays.extend(layers.stage_subset(&mut draft, obs_ix, var_ix, None)?);
        }

        // The last locks, as others are not taken while holding these
        let (mut obs_lock, mut vars_lock) = (self.n_obs.lock(), self.n_vars.lock());
        let containers = arrays.iter_mut().map(|x| x.0.container());
        let containers = containers.chain(tables.iter_mut().map(|x| x.0.container()));
        draft.commit(containers.chain(x.iter_mut().map(InnerArrayElem::container)))?;

        for (table, new) in tables {
            table.finish_subset(new);
        }
        for (mut array, new) in arrays {
            array.finish_subset(new)?;
        }
        if let (Some(x), Some(new)) = (x.as_mut(), new_x) {
            x.finish_subset(new)?;
        }

        if let Some(n) = new_n_obs {
            obs_lock.set(n);
        }
        if let Some(n) = new_n_vars {
            vars_lock.set(n);
        }

        Ok(())
    }
}

/// `obs` or `var`, and what is needed to write it the same way.
fn read_table<B: Backend>(table: &DataFrameElem<B>) -> Result<(DataFrame, Categories)> {
    let mut table = table.inner()?;
    let data = table.data()?.clone();
    let categories = table.categories(&data);
    Ok((data, categories))
}

/// Commit changes to `table` together with new names for the data frames in `arrays`.
fn commit_with_names<B: Backend>(
    mut draft: Draft<B>,
    table: Option<&mut DataContainer<B>>,
    arrays: &AxisArrays<B>,
    index: &DataFrameIndex,
) -> Result<()> {
    let arrays = arrays.lock();
    let mut frames = arrays.as_ref().map_or(Ok(vec![]), |x| x.data_frames())?;
    let names: Vec<_> = frames
        .iter()
        .map(|x| x.stage_index(&mut draft, index))
        .try_collect()?;
    draft.commit(frames.iter_mut().map(|x| x.container()).chain(table))?;
    for (x, name) in frames.iter_mut().zip(names) {
        name.map_or(Ok(()), |name| x.use_index(&name))?;
    }
    Ok(())
}
