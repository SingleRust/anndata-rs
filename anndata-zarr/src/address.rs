//! URLs and settings of remote stores.

use anyhow::{Context, Result};
use std::path::Path;
use url::Url;

/// Also as `s3:/...`, from `pathlib.Path("s3://...")`.
const REMOTE: [&str; 3] = ["s3:/", "http:/", "https:/"];

/// Whether `path` is a URL that [`Zarr`] can open.
#[must_use]
pub fn is_remote(path: &Path) -> bool {
    path.to_str()
        .is_some_and(|x| REMOTE.iter().any(|start| x.starts_with(start)))
}

pub(super) fn to_url(path: &Path) -> Result<String> {
    let path = path.to_str().context("Invalid path")?;
    let (scheme, rest) = path.split_once(":/").context("not a URL")?;
    Ok(format!("{scheme}://{}", rest.trim_start_matches('/')))
}

/// `AWS_*` and `AZURE_*` variables: credentials, region, endpoint.
pub(super) fn remote_options(url: &Url) -> impl Iterator<Item = (String, String)> {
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
