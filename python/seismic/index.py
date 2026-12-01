"""One entry point to the Seismic indexes, with the conventions shared by the tusKANNy libraries.

::

    import seismic

    index = seismic.build(data)                       # in memory, or a path to a file
    distances, ids = index.search(queries, k=10, query_cut=10, heap_factor=0.7)
    index.save("my.index")
    index = seismic.load("my.index")

``data`` is one of:

* a scipy.sparse matrix, or a ``(components, values, offsets)`` CSR-style tuple: one document
  per row, components are integer ids;
* a list of ``{token: weight}`` dicts: one document each, tokens are strings;
* a path: ``.bin`` (Seismic's binary format, integer components) or ``.jsonl`` / ``.json`` /
  ``.tar.gz`` (one JSON document per line, ``{"id": ..., "vector": {token: weight}, ...}``).

``search`` takes one query or a batch, in the same forms (a ``(components, values)`` pair or a
``{token: weight}`` dict for one query). It returns ``(distances, ids)`` NumPy arrays of shape
``(k,)`` for one query and ``(n_queries, k)`` for a batch. ``distances`` are inner products, best
first. ``ids`` are the positions of the documents in ``data``, padded with ``-1`` (and distance
``inf``) when fewer than ``k`` documents are found. ``index.doc_ids[ids]`` maps valid positions to
the input's document ids when it has them (filter ``ids >= 0`` first if results may be padded, as
NumPy indexes ``-1`` as the last element).

The classes ``SeismicIndex``, ``SeismicIndexLV``, ``SeismicIndexRaw``, ``SeismicIndexRawLV`` and
``SeismicIndexDotPacking8`` remain available with their own APIs. ``Index.native`` is the instance
of one of them that an ``Index`` wraps.
"""

from __future__ import annotations

import os
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from ._seismic import (
    SeismicDataset,
    SeismicDatasetLV,
    SeismicIndex,
    SeismicIndexDotPacking8,
    SeismicIndexLV,
    SeismicIndexRaw,
    SeismicIndexRawLV,
    _load,
    get_seismic_string,
)

__all__ = ["Index", "build", "load"]

_U16_COMPONENTS = 1 << 16
_JSON_SUFFIXES = (".jsonl", ".json", ".tar.gz", ".tgz")
_UNSET = object()

# --------------------------------------------------------------------------- inputs


def _is_csr(data) -> bool:
    """True for a scipy.sparse matrix or a 3-element ``(components, values, offsets)`` CSR tuple."""
    if hasattr(data, "indptr") and hasattr(data, "indices"):
        return True
    # Distinguish a CSR 3-tuple from a 3-element list of dicts (handled before this by _is_token_docs)
    # and from a 2D array by checking that the first element is 1D.
    return isinstance(data, (tuple, list)) and len(data) == 3 and np.ndim(data[0]) == 1


def _has_decreasing_offsets(offs: np.ndarray, chunk: int = 1 << 20) -> bool:
    """True if any adjacent pair in ``offs`` decreases, scanned in fixed-size chunks (O(1) RAM)."""
    for start in range(0, offs.size - 1, chunk):
        end = min(start + chunk, offs.size - 1)
        if np.any(offs[start + 1 : end + 1] < offs[start:end]):
            return True
    return False


def _first_empty_row(offs: np.ndarray, chunk: int = 1 << 20) -> Optional[int]:
    """Index of the first empty CSR row (``offs[i] == offs[i + 1]``), or ``None``, in O(1) RAM."""
    for start in range(0, offs.size - 1, chunk):
        end = min(start + chunk, offs.size - 1)
        eq = offs[start + 1 : end + 1] == offs[start:end]
        if np.any(eq):
            return start + int(np.argmax(eq))
    return None


def _csr_parts(data) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extracts and validates contiguous ``(components, values, offsets)`` arrays in CSR layout
    from either a ``scipy.sparse`` matrix or a raw 3-tuple."""
    # Duck-type scipy.sparse matrices without importing scipy (optional dependency); convert
    # non-CSR sparse formats (e.g. CSC, COO) to row-major CSR first.
    if hasattr(data, "indptr") and hasattr(data, "indices"):
        fmt = getattr(data, "format", "csr")
        if fmt != "csr":
            print(f"Converting sparse matrix from {fmt} to CSR...")
            csr = data.tocsr()
        else:
            csr = data
        comps, vals, offs = csr.indices, csr.data, csr.indptr
    else:
        comps, vals, offs = data

    # Validate non-negativity before casting to int64 / passing across the Rust boundary.
    comps = np.asarray(comps)
    if comps.size and comps.min() < 0:
        raise ValueError("sparse components must be non-negative")

    # Flatten and ensure C-contiguous buffers with the exact dtypes expected by the Rust side
    # (contiguous memory is required for zero-copy slicing in PyO3).
    comps = np.ascontiguousarray(comps.ravel(), dtype=np.int64)
    vals = np.ascontiguousarray(np.asarray(vals, dtype=np.float32).ravel())
    offs = np.ascontiguousarray(np.asarray(offs).ravel(), dtype=np.int64)

    # Check CSR invariants: one value per component, and valid row boundaries in `offs`
    # (row i spans comps[offs[i]:offs[i + 1]]).
    if comps.size != vals.size:
        raise ValueError(f"{comps.size} components but {vals.size} values")
    if offs.size == 0 or offs[0] != 0 or offs[-1] != comps.size or _has_decreasing_offsets(offs):
        raise ValueError("offsets must start at 0, be non-decreasing and end at the number of components")
    return comps, vals, offs


def _is_token_docs(data) -> bool:
    """True for a non-empty sequence of ``{token: weight}`` dicts."""
    return isinstance(data, (list, tuple)) and len(data) > 0 and isinstance(data[0], dict)


def _components_type(components: str, max_component: int, what: str) -> str:
    """Resolves ``"auto"`` / ``"u16"`` / ``"u32"`` against the largest component id ``max_component``."""
    if components not in ("auto", "u16", "u32"):
        raise ValueError(f'components must be "auto", "u16" or "u32", got {components!r}')
    if components == "auto":
        return "u16" if max_component < _U16_COMPONENTS else "u32"
    if components == "u16" and max_component >= _U16_COMPONENTS:
        raise ValueError(f'{what} has component {max_component}, which does not fit components="u16"')
    return components


# --------------------------------------------------------------------------- build


def build(
    data,
    *,
    components: str = "auto",
    encoder: str = "f16",
    doc_ids: Optional[Sequence[str]] = None,
    n_postings: int = 3500,
    centroid_fraction: float = 0.1,
    min_cluster_size: int = 2,
    summary_energy: float = 0.4,
    max_fraction: float = 1.5,
    doc_cut: int = 15,
    knn: int = 0,
    knn_path: Optional[str] = None,
    vocabulary: Optional[Dict[str, int]] = None,
    load_content: bool = False,
    num_threads: int = 0,
) -> "Index":
    """Builds a Seismic index over ``data`` (see the module documentation for its forms).

    ``components`` is the integer type of the component ids: ``"u16"`` (up to 65,536 components),
    ``"u32"``, or ``"auto"``. ``"auto"`` picks ``"u16"`` when the largest component allows it,
    and for files, whose components are known only after reading. ``encoder`` stores the values
    as ``"f16"`` or with ``"dotpacking8"`` (8-bit, ``u16`` components, not for ``.bin`` files).

    ``doc_ids`` names the documents of in-memory data (default: their positions). ``knn`` adds
    a graph of each document's ``knn`` nearest neighbors (SeismicWave), searched with
    ``n_knn``. ``knn_path`` reads a precomputed graph instead. ``vocabulary`` fixes the component
    id of each token of a JSON input, and ``load_content`` keeps the documents' text. The other
    parameters configure the index (see Seismic's documentation).
    """
    if encoder not in ("f16", "dotpacking8"):
        raise ValueError(f'encoder must be "f16" or "dotpacking8", got {encoder!r}')
    if components not in ("auto", "u16", "u32"):
        raise ValueError(f'components must be "auto", "u16" or "u32", got {components!r}')
    params = dict(
        n_postings=n_postings,
        centroid_fraction=centroid_fraction,
        min_cluster_size=min_cluster_size,
        summary_energy=summary_energy,
        max_fraction=max_fraction,
        doc_cut=doc_cut,
        nknn=knn,
        knn_path=knn_path,
    )

    # --- Path 1: build directly from a file on disk (.bin or JSON/tar.gz) ---
    if isinstance(data, (str, os.PathLike)):
        path = os.fspath(data)
        if doc_ids is not None:
            raise ValueError("doc_ids applies to in-memory data; a file names its own documents")
        # For files we cannot inspect component ids upfront, so "auto" defaults to u16.
        components = "u16" if components == "auto" else components

        if path.endswith(".bin"):
            # Binary files store raw integer components with no vocabulary or doc ids -> Raw index.
            if encoder != "f16":
                raise ValueError(f'encoder="{encoder}" is not available for .bin files; use "f16"')
            if vocabulary is not None or load_content:
                raise ValueError(".bin files have integer components: vocabulary and load_content do not apply")
            cls = SeismicIndexRaw if components == "u16" else SeismicIndexRawLV
            return Index(cls.build(path, **params, num_threads=num_threads))

        if path.endswith(_JSON_SUFFIXES):
            # JSON / tar.gz files carry string tokens, doc ids and optional text content.
            if encoder == "dotpacking8":
                if components != "u16":
                    raise ValueError('encoder="dotpacking8" stores u16 components')
                cls = SeismicIndexDotPacking8
            else:
                cls = SeismicIndex if components == "u16" else SeismicIndexLV
            native = cls.build(
                path,
                **params,
                input_token_to_id_map=vocabulary,
                load_content=load_content,
                num_threads=num_threads,
            )
            return Index(native)

        raise ValueError(f"cannot read {path!r}: Seismic reads .bin, .jsonl, .json and .tar.gz files")

    # --- Path 2: build from in-memory data into a Rust SeismicDataset ---
    if vocabulary is not None or load_content:
        raise ValueError("vocabulary and load_content apply to JSON files")

    if _is_csr(data):
        comps, vals, offs = _csr_parts(data)
        n = offs.size - 1
        # SeismicDataset.add_documents_by_id drops empty rows, which would desynchronize
        # internal vector positions from the caller's row indices; reject them explicitly.
        empty = _first_empty_row(offs)
        if empty is not None:
            raise ValueError(
                f"document {empty} has no components; Seismic skips empty documents, which would "
                "shift the positions of the documents after it"
            )
        max_component = int(comps.max()) if comps.size else 0
        ctype = _components_type(components, max_component, "data")
        ids = _doc_ids(doc_ids, n)
        # Pre-size the dataset to max_component + 1 so Rust does not reallocate while appending.
        dataset = SeismicDataset(dim=max_component + 1) if ctype == "u16" else SeismicDatasetLV(dim=max_component + 1)
        dataset.add_documents_by_id(ids, comps, vals, offs)

    elif _is_token_docs(data):
        ids = _doc_ids(doc_ids, len(data))
        # Count distinct tokens upfront when needed to decide between u16 (<= 65536 tokens) and u32.
        max_component = max(len({t for doc in data for t in doc}) - 1, 0) if components != "u32" else 0
        ctype = _components_type(components, max_component, "data")
        dataset = SeismicDataset() if ctype == "u16" else SeismicDatasetLV()
        # SeismicDataset.add_document expects fixed-width NumPy unicode strings (e.g. "U100").
        string_type = get_seismic_string()
        for i, (doc_id, doc) in enumerate(zip(ids, data)):
            if not doc:
                raise ValueError(f"document {i} has no tokens")
            tokens = np.fromiter(doc.keys(), dtype=string_type, count=len(doc))
            values = np.fromiter(doc.values(), dtype=np.float32, count=len(doc))
            dataset.add_document(doc_id, tokens, values)

    else:
        raise TypeError(
            "data must be a scipy.sparse matrix, a (components, values, offsets) tuple, a list of "
            "{token: weight} dicts, or a path to a .bin, .jsonl, .json or .tar.gz file"
        )

    # Dispatch to the matching native index class for the chosen component width and encoder.
    if encoder == "dotpacking8":
        if ctype != "u16":
            raise ValueError('encoder="dotpacking8" stores u16 components')
        cls = SeismicIndexDotPacking8
    else:
        cls = SeismicIndex if ctype == "u16" else SeismicIndexLV
    return Index(cls.build_from_dataset(dataset, **params, num_threads=num_threads))


def _doc_ids(doc_ids, n: int):
    """Returns ``n`` string document ids, defaulting to ``["0", "1", ...]``."""
    if doc_ids is None:
        return [str(i) for i in range(n)]
    ids = [str(d) for d in doc_ids]
    if len(ids) != n:
        raise ValueError(f"{len(ids)} doc_ids for {n} documents")
    return ids


# All concrete PyO3 index classes wrapped by `Index` and accepted by `load(..., cls=...)`.
_NATIVE = (SeismicIndex, SeismicIndexLV, SeismicIndexRaw, SeismicIndexRawLV, SeismicIndexDotPacking8)
_SAVE_MAGIC = b"SEISMIC\0"  # 8-byte header written by Index.save before the class name and bincode payload


def load(path, cls=None) -> "Index":
    """Reads an index written by :meth:`Index.save`.

    A file written by the ``save`` method of one of the index classes has no header naming its
    class. To read it, pass that class as ``cls``, e.g. ``cls=seismic.SeismicIndexRaw``. A file
    written by :meth:`Index.save` is read as usual whatever ``cls`` is.
    """
    path = os.fspath(path)
    if cls is None:
        # Delegate to Rust _load, which reads the SEISMIC\0 header and dispatches to the saved class.
        return Index(_load(path))
    if cls not in _NATIVE:
        names = ", ".join(c.__name__ for c in _NATIVE)
        raise TypeError(f"cls must be one of {names}, got {cls!r}")
    # Peek at the magic prefix: files saved with Index.save self-describe their class, while
    # legacy files written by `<Class>.save` contain raw bincode and need `cls.load`.
    with open(path, "rb") as f:
        has_header = f.read(len(_SAVE_MAGIC)) == _SAVE_MAGIC
    return Index(_load(path) if has_header else cls.load(path))


# --------------------------------------------------------------------------- index


class Index:
    """A Seismic index built by :func:`build` or read by :func:`load`."""

    def __init__(self, native):
        if not isinstance(native, _NATIVE):
            raise TypeError(f"seismic.Index wraps a Seismic index class, got {type(native).__name__}")
        self.native = native
        self._vocab = _UNSET
        self._doc_ids = _UNSET

    # ---------------------------------------------------------------- properties

    def __len__(self) -> int:
        return self.native.len

    @property
    def dim(self) -> int:
        """Number of components (the vocabulary size)."""
        return self.native.dim

    @property
    def nnz(self) -> int:
        """Number of stored nonzero components."""
        return self.native.nnz

    @property
    def nbytes(self) -> int:
        """Bytes held by the index."""
        return self.native._space_usage_bytes

    @property
    def components(self) -> str:
        """The integer type of the component ids, ``"u16"`` or ``"u32"``."""
        return "u32" if isinstance(self.native, (SeismicIndexLV, SeismicIndexRawLV)) else "u16"

    @property
    def doc_ids(self) -> Optional[np.ndarray]:
        """The input's document ids by position, or ``None`` if it had none (``.bin`` files).
        Filter out padded ``-1`` entries before indexing (``ids[ids >= 0]``): NumPy treats ``-1``
        as the last element."""
        if self._doc_ids is _UNSET:
            ids = self.native._doc_ids
            self._doc_ids = None if ids is None else np.array(ids, dtype=object)
        return self._doc_ids

    @property
    def vocabulary(self) -> Optional[Dict[str, int]]:
        """The component id of each token, or ``None`` if the index was built from a ``.bin``
        file. Data given by integer components has the vocabulary ``{"42": 42, ...}``."""
        if self._vocab is _UNSET:
            self._vocab = self.native._vocabulary
        return self._vocab

    @property
    def knn_len(self) -> int:
        """Neighbors per document in the kNN graph (0 without one)."""
        return self.native.knn_len

    def __repr__(self) -> str:
        return f"seismic.Index(n={len(self)}, dim={self.dim}, class={type(self.native).__name__})"

    # ---------------------------------------------------------------- search

    def search(
        self,
        queries,
        k: int = 10,
        *,
        query_cut: int = 10,
        heap_factor: float = 0.7,
        n_knn: int = 0,
        first_sorted: bool = False,
        num_threads: int = 0,
    ):
        """Returns ``(distances, ids)`` (see the module documentation).

        ``queries`` is one query, a ``(components, values)`` pair or a ``{token: weight}`` dict,
        or a batch: a scipy.sparse matrix, a ``(components, values, offsets)`` tuple, or a list of
        dicts. Components may be token strings when the index has a vocabulary; unknown tokens
        are ignored.

        Only the ``query_cut`` largest query components are searched. A block is skipped when
        its estimate is below ``heap_factor`` times the current ``k``-th score. ``n_knn``
        rescores the neighbors of the top results with the kNN graph. ``num_threads``: 0 uses
        every core, 1 runs serially, n uses n threads.
        """
        # Normalize any supported query format into a single CSR batch for the Rust backend.
        comps, vals, offs, single = self._query_batch(queries)
        # Rust returns flat 1D arrays of length (n_queries * k), padded with (inf, -1).
        dist, ids = self.native._search_csr(
            comps, vals, offs, int(k), int(query_cut), float(heap_factor), int(n_knn), bool(first_sorted),
            int(num_threads),
        )
        n = offs.size - 1
        dist, ids = dist.reshape(n, k), ids.reshape(n, k)
        return (dist[0], ids[0]) if single else (dist, ids)

    def _require_vocabulary(self) -> Dict[str, int]:
        vocab = self.vocabulary
        if vocab is None:
            raise ValueError("this index has no vocabulary (built from a .bin file): pass integer components")
        return vocab

    def _token_ids(self, tokens, values):
        """Maps token strings to integer component ids using the index vocabulary, dropping OOV tokens."""
        vocab = self._require_vocabulary()
        if len(tokens) != len(values):
            raise ValueError(f"{len(tokens)} components but {len(values)} values")
        comps, vals = [], []
        for token, weight in zip(tokens, values):
            cid = vocab.get(token)
            if cid is not None:
                comps.append(cid)
                vals.append(weight)
        return comps, vals

    def _query_batch(self, queries):
        """Normalizes a single query or a batch into contiguous ``(components u32, values f32,
        offsets i64, single)`` arrays for ``native._search_csr``."""
        # Wrap a single {token: weight} dict as a 1-query batch so it shares the list-of-dicts path.
        if isinstance(queries, dict):
            queries, single = [queries], True
        else:
            single = False

        if _is_token_docs(queries):
            # Batch of {token: weight} dicts -> translate each query's tokens into component ids.
            # Exact nnz is unknown upfront (OOV tokens are dropped), so accumulate in Python lists
            # (faster than per-element NumPy indexing) and copy once with np.fromiter.
            vocab_get = self._require_vocabulary().get
            comps_list, vals_list = [], []
            append_c, append_v = comps_list.append, vals_list.append
            offs = np.empty(len(queries) + 1, dtype=np.int64)
            offs[0] = 0
            for i, q in enumerate(queries, 1):
                for token, weight in q.items():
                    cid = vocab_get(token)
                    if cid is not None:
                        append_c(cid)
                        append_v(weight)
                offs[i] = len(comps_list)
            # Vocabulary ids are guaranteed valid non-negative component ids, so no int64/clamp pass.
            n = len(comps_list)
            return (
                np.fromiter(comps_list, dtype=np.uint32, count=n),
                np.fromiter(vals_list, dtype=np.float32, count=n),
                offs,
                single,
            )
        elif isinstance(queries, (tuple, list)) and len(queries) == 2:
            # Single query given as a (components, values) pair; components may be strings or ints.
            c, v = np.asarray(queries[0]).ravel(), np.asarray(queries[1], dtype=np.float32).ravel()
            if c.dtype.kind in "US" or c.dtype == object:
                c, v = self._token_ids([str(t) for t in c], v)
            comps, vals, offs, single = c, v, [0, len(c)], True
        elif _is_csr(queries):
            # Batch given as a scipy.sparse matrix or a (components, values, offsets) CSR 3-tuple.
            comps, vals, offs = _csr_parts(queries)
        else:
            raise TypeError(
                "queries must be a (components, values) pair or a {token: weight} dict for one "
                "query, or a scipy.sparse matrix, a (components, values, offsets) tuple or a list "
                "of dicts for a batch"
            )

        comps = np.asarray(comps, dtype=np.int64)
        if comps.size and comps.min() < 0:
            raise ValueError("query components must be non-negative")
        # Components above u32::MAX cannot match any posting list; clamp before casting to u32 so
        # NumPy does not silently wrap them around into valid low component ids.
        comps = np.where(comps > np.iinfo(np.uint32).max, np.iinfo(np.uint32).max, comps)
        # Ensure contiguous buffers with exact dtypes for zero-copy borrowing in PyO3.
        return (
            np.ascontiguousarray(comps, dtype=np.uint32),
            np.ascontiguousarray(vals, dtype=np.float32),
            np.ascontiguousarray(offs, dtype=np.int64),
            single,
        )

    # ---------------------------------------------------------------- kNN graph, persistence

    def build_knn(self, knn: int) -> None:
        """Builds the graph of each document's ``knn`` nearest neighbors (SeismicWave)."""
        if isinstance(self.native, SeismicIndexDotPacking8):
            raise ValueError("build the kNN graph with seismic.build(..., knn=) for DotPacking8 indexes")
        self.native.build_knn(int(knn))

    def load_knn(self, path, knn: Optional[int] = None) -> None:
        """Attaches a kNN graph saved by :meth:`save_knn` (its first ``knn`` neighbors)."""
        self.native.load_knn(os.fspath(path), knn)

    def save_knn(self, path) -> None:
        self.native.save_knn(os.fspath(path))

    def save(self, path) -> None:
        """Writes the index. :func:`load` reads it back with no other argument."""
        self.native._save(os.fspath(path))
