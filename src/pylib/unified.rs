//! Backend of the Python API of `python/seismic` (`seismic.build`, `seismic.Index`,
//! `seismic.load`): one search over a batch of queries given by component id, and a saved-file
//! format that records which class to load.
//!
//! # File format of `Index.save`
//!
//! ```text
//! b"SEISMIC\0" | u32 LE format version | u32 LE class-name length | class name | index
//! ```
//!
//! After the header, the index is in the format that `vectorium::IndexSerializer` writes (bincode,
//! fixed-width little-endian integers). These are the same bytes that the class's own `save`
//! writes.

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};

use num_traits::FromPrimitive;
use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::{PyIOError, PyValueError};
use pyo3::prelude::*;
use rayon::prelude::*;
use serde::Serialize;
use serde::de::DeserializeOwned;
use vectorium::core::index::Index;
use vectorium::{ComponentType, Distance, DotProduct, SparseVectorView};

use crate::SearchParams;

const MAGIC: &[u8; 8] = b"SEISMIC\0";
const FORMAT_VERSION: u32 = 1;
const MAX_CLASS_NAME_LEN: u32 = 256;

/// The bincode configuration of `vectorium::IndexSerializer`.
fn bincode_config() -> impl bincode::config::Config {
    bincode::config::standard()
        .with_fixed_int_encoding()
        .with_little_endian()
}

/// Writes `index`, a value of the Python class `class`, to `path` with the header above.
pub(crate) fn save<T: Serialize>(path: &str, class: &str, index: &T) -> PyResult<()> {
    let err = |e: String| PyIOError::new_err(format!("cannot save index to {path:?}: {e}"));
    let mut w = BufWriter::new(File::create(path).map_err(|e| err(e.to_string()))?);
    w.write_all(MAGIC)
        .and_then(|_| w.write_all(&FORMAT_VERSION.to_le_bytes()))
        .and_then(|_| w.write_all(&(class.len() as u32).to_le_bytes()))
        .and_then(|_| w.write_all(class.as_bytes()))
        .map_err(|e| err(e.to_string()))?;
    bincode::serde::encode_into_std_write(index, &mut w, bincode_config())
        .map_err(|e| err(e.to_string()))?;
    w.flush().map_err(|e| err(e.to_string()))
}

/// An index file opened by [`open`]: the class it holds, and the reader positioned at the index.
pub(crate) struct Saved {
    pub class: String,
    reader: BufReader<File>,
    path: String,
}

impl Saved {
    pub(crate) fn read<T: DeserializeOwned>(mut self) -> PyResult<T> {
        bincode::serde::decode_from_std_read(&mut self.reader, bincode_config())
            .map_err(|e| PyIOError::new_err(format!("cannot load index from {:?}: {e}", self.path)))
    }
}

/// Opens a file written by [`save`] and reads its header.
pub(crate) fn open(path: &str) -> PyResult<Saved> {
    let err = |e: String| PyIOError::new_err(format!("cannot load index from {path:?}: {e}"));
    let mut reader = BufReader::new(File::open(path).map_err(|e| err(e.to_string()))?);

    // 1. Verify the 8-byte magic prefix that distinguishes Index.save files from legacy raw files.
    let mut magic = [0u8; 8];
    reader
        .read_exact(&mut magic)
        .map_err(|e| err(e.to_string()))?;
    if &magic != MAGIC {
        return Err(err(
            "not a file written by seismic.Index.save; to read a file written by the save method \
             of a class such as seismic.SeismicIndex, pass that class: \
             seismic.load(path, cls=seismic.SeismicIndex)"
                .into(),
        ));
    }

    // 2. Check the little-endian format version.
    let mut word = [0u8; 4];
    reader
        .read_exact(&mut word)
        .map_err(|e| err(e.to_string()))?;
    let version = u32::from_le_bytes(word);
    if version != FORMAT_VERSION {
        return Err(err(format!(
            "file format version {version}, but this version of Seismic reads version \
             {FORMAT_VERSION}"
        )));
    }

    // 3. Read the UTF-8 Python class name, leaving `reader` positioned at the bincode payload.
    reader
        .read_exact(&mut word)
        .map_err(|e| err(e.to_string()))?;
    let class_len = u32::from_le_bytes(word);
    if class_len > MAX_CLASS_NAME_LEN {
        return Err(err(format!(
            "invalid header: class name length {class_len} exceeds {MAX_CLASS_NAME_LEN}"
        )));
    }
    let mut class = vec![0u8; class_len as usize];
    reader
        .read_exact(&mut class)
        .map_err(|e| err(e.to_string()))?;
    let class = String::from_utf8(class).map_err(|e| err(e.to_string()))?;
    Ok(Saved {
        class,
        reader,
        path: path.to_owned(),
    })
}

/// Search results for Python: `(distances, ids)`, each flattened to `n_queries * k`. Missing
/// results are padded with distance `inf` and id `-1`, as in kANNolo.
pub(crate) type SearchOutput = (Py<PyArray1<f32>>, Py<PyArray1<i64>>);

/// Searches a batch of queries in CSR form: query `i` is `components[offsets[i]..offsets[i+1]]`
/// with `values` alongside. Components are ids in the index's component space. Components that the
/// index's component type cannot hold match no posting list and are dropped. `num_threads`: 0 uses
/// every core, 1 runs serially, n uses n threads.
#[allow(clippy::too_many_arguments)]
pub(crate) fn search_csr<I, C>(
    py: Python<'_>,
    index: &I,
    components: PyReadonlyArray1<'_, u32>,
    values: PyReadonlyArray1<'_, f32>,
    offsets: PyReadonlyArray1<'_, i64>,
    k: usize,
    params: SearchParams,
    num_threads: usize,
) -> PyResult<SearchOutput>
where
    I: for<'q> Index<
            Query<'q> = SparseVectorView<'q, C, f32>,
            SearchParams = SearchParams,
            Distance = DotProduct,
        > + Sync,
    C: ComponentType + FromPrimitive + Send + Sync,
{
    if k == 0 {
        return Err(PyValueError::new_err("k must be at least 1"));
    }

    // Borrow the contiguous NumPy buffers without copying and validate CSR invariants.
    let components = components.as_slice()?;
    let values = values.as_slice()?;
    let offsets = offsets
        .as_slice()?
        .iter()
        .map(|&o| usize::try_from(o))
        .collect::<Result<Vec<usize>, _>>()
        .map_err(|_| PyValueError::new_err("offsets must be non-negative"))?;
    if components.len() != values.len() {
        return Err(PyValueError::new_err(format!(
            "{} components but {} values",
            components.len(),
            values.len()
        )));
    }
    let n_queries = offsets.len().saturating_sub(1);
    if offsets.first().is_some_and(|&o| o != 0)
        || offsets.windows(2).any(|w| w[0] > w[1])
        || offsets.last().is_some_and(|&o| o != components.len())
    {
        return Err(PyValueError::new_err(
            "offsets must start at 0, be non-decreasing and end at the number of components",
        ));
    }

    // Execute a single query: narrow component ids from u32 to C (dropping out-of-range ids,
    // which cannot match any posting list) and delegate to `vectorium::Index::search`.
    let one = |q: usize| -> Vec<(f32, i64)> {
        let (comps, vals): (Vec<C>, Vec<f32>) = components[offsets[q]..offsets[q + 1]]
            .iter()
            .zip(&values[offsets[q]..offsets[q + 1]])
            .filter_map(|(&c, &v)| C::from_u32(c).map(|c| (c, v)))
            .unzip();
        index
            .search(SparseVectorView::new(&comps, &vals), k, &params)
            .into_iter()
            .map(|s| (s.distance.distance(), s.vector as i64))
            .collect()
    };

    // Release the Python GIL while running the search batch (serial, global Rayon pool, or custom pool).
    let per_query: Vec<Vec<(f32, i64)>> = py.detach(|| -> PyResult<_> {
        Ok(match num_threads {
            1 => (0..n_queries).map(one).collect(),
            0 => (0..n_queries).into_par_iter().map(one).collect(),
            t => rayon::ThreadPoolBuilder::new()
                .num_threads(t)
                .build()
                .map_err(|e| PyValueError::new_err(format!("cannot build a {t}-thread pool: {e}")))?
                .install(|| (0..n_queries).into_par_iter().map(one).collect()),
        })
    })?;

    // Flatten into fixed-size (n_queries * k) buffers, padding missing results with (inf, -1).
    let mut distances = Vec::with_capacity(n_queries * k);
    let mut ids = Vec::with_capacity(n_queries * k);
    for results in per_query {
        let found = results.len().min(k);
        for (d, id) in results.into_iter().take(k) {
            distances.push(d);
            ids.push(id);
        }
        distances.extend(std::iter::repeat_n(f32::INFINITY, k - found));
        ids.extend(std::iter::repeat_n(-1, k - found));
    }
    // Hand ownership of the Rust Vecs directly to NumPy (no extra copy).
    Ok((
        PyArray1::from_vec(py, distances).unbind(),
        PyArray1::from_vec(py, ids).unbind(),
    ))
}

/// Loads a file written by `Index.save` of the Python API (any of the index classes). Returns an
/// instance of the class it was saved from.
#[pyfunction]
#[pyo3(name = "_load")]
pub fn load(py: Python<'_>, path: &str) -> PyResult<Py<PyAny>> {
    use super::{
        SeismicIndex, SeismicIndexDotPacking8, SeismicIndexLV, SeismicIndexRaw, SeismicIndexRawLV,
    };
    let saved = open(path)?;
    let object = match saved.class.as_str() {
        SeismicIndex::CLASS => {
            let index = py.detach(|| saved.read())?;
            Py::new(py, SeismicIndex::from_index(index))?.into_any()
        }
        SeismicIndexLV::CLASS => {
            let index = py.detach(|| saved.read())?;
            Py::new(py, SeismicIndexLV::from_index(index))?.into_any()
        }
        SeismicIndexRaw::CLASS => {
            let index = py.detach(|| saved.read())?;
            Py::new(py, SeismicIndexRaw::from_index(index))?.into_any()
        }
        SeismicIndexRawLV::CLASS => {
            let index = py.detach(|| saved.read())?;
            Py::new(py, SeismicIndexRawLV::from_index(index))?.into_any()
        }
        SeismicIndexDotPacking8::CLASS => {
            let index = py.detach(|| saved.read())?;
            Py::new(py, SeismicIndexDotPacking8::from_index(index))?.into_any()
        }
        other => {
            return Err(PyIOError::new_err(format!(
                "{path:?} holds an index of unknown class {other:?}"
            )));
        }
    };
    Ok(object)
}
