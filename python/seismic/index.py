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
``inf``) when fewer than ``k`` documents are found. ``index.doc_ids[ids]`` maps them to the
input's document ids when it has them.

The classes ``SeismicIndex``, ``SeismicIndexLV``, ``SeismicIndexRaw``, ``SeismicIndexRawLV`` and
``SeismicIndexDotPacking8`` remain available with their own APIs. ``Index.native`` is the instance
of one of them that an ``Index`` wraps.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional, Sequence, Tuple, Union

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

# --------------------------------------------------------------------------- inputs


def _is_csr(data) -> bool:
    if hasattr(data, "indptr") and hasattr(data, "indices"):
        return True
    return isinstance(data, (tuple, list)) and len(data) == 3 and np.ndim(data[0]) == 1


def _csr_parts(data) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(components, values, offsets)`` from a scipy.sparse matrix or a 3-tuple."""
    if hasattr(data, "indptr") and hasattr(data, "indices"):  # scipy.sparse, without importing it
        csr = data.tocsr() if getattr(data, "format", "csr") != "csr" else data
        comps, vals, offs = csr.indices, csr.data, csr.indptr
    else:
        comps, vals, offs = data
    comps = np.asarray(comps)
    if comps.size and comps.min() < 0:
        raise ValueError("sparse components must be non-negative")
    comps = np.ascontiguousarray(comps.ravel(), dtype=np.int64)
    vals = np.ascontiguousarray(np.asarray(vals, dtype=np.float32).ravel())
    offs = np.ascontiguousarray(np.asarray(offs).ravel(), dtype=np.int64)
    if comps.size != vals.size:
        raise ValueError(f"{comps.size} components but {vals.size} values")
    if offs.size == 0 or offs[0] != 0 or offs[-1] != comps.size or np.any(np.diff(offs) < 0):
        raise ValueError("offsets must start at 0, be non-decreasing and end at the number of components")
    return comps, vals, offs


def _is_token_docs(data) -> bool:
    return isinstance(data, (list, tuple)) and len(data) > 0 and isinstance(data[0], dict)


def _components_type(components: str, max_component: int, what: str) -> str:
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

    if isinstance(data, (str, os.PathLike)):
        path = os.fspath(data)
        if doc_ids is not None:
            raise ValueError("doc_ids applies to in-memory data; a file names its own documents")
        components = "u16" if components == "auto" else _components_type(components, 0, path)
        if path.endswith(".bin"):
            if encoder != "f16":
                raise ValueError(f'encoder="{encoder}" is not available for .bin files; use "f16"')
            if vocabulary is not None or load_content:
                raise ValueError(".bin files have integer components: vocabulary and load_content do not apply")
            cls = SeismicIndexRaw if components == "u16" else SeismicIndexRawLV
            return Index(cls.build(path, **params))
        if path.endswith(_JSON_SUFFIXES):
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

    if vocabulary is not None or load_content:
        raise ValueError("vocabulary and load_content apply to JSON files")
    if _is_csr(data):
        comps, vals, offs = _csr_parts(data)
        n = offs.size - 1
        empty = np.flatnonzero(np.diff(offs) == 0)
        if empty.size:
            raise ValueError(
                f"document {empty[0]} has no components; Seismic skips empty documents, which would "
                "shift the positions of the documents after it"
            )
        max_component = int(comps.max()) if comps.size else 0
        ctype = _components_type(components, max_component, "data")
        ids = _doc_ids(doc_ids, n)
        dataset = SeismicDataset(dim=max_component + 1) if ctype == "u16" else SeismicDatasetLV(dim=max_component + 1)
        dataset.add_documents_by_id(ids, comps, vals, offs)
    elif _is_token_docs(data):
        ids = _doc_ids(doc_ids, len(data))
        ctype = "u32" if components == "u32" else "u16"
        dataset = SeismicDataset() if ctype == "u16" else SeismicDatasetLV()
        string_type = get_seismic_string()
        for i, (doc_id, doc) in enumerate(zip(ids, data)):
            if not doc:
                raise ValueError(f"document {i} has no tokens")
            tokens = np.array(list(doc.keys()), dtype=string_type)
            values = np.array(list(doc.values()), dtype=np.float32)
            dataset.add_document(doc_id, tokens, values)
    else:
        raise TypeError(
            "data must be a scipy.sparse matrix, a (components, values, offsets) tuple, a list of "
            "{token: weight} dicts, or a path to a .bin, .jsonl, .json or .tar.gz file"
        )

    if encoder == "dotpacking8":
        if ctype != "u16":
            raise ValueError('encoder="dotpacking8" stores u16 components')
        cls = SeismicIndexDotPacking8
    else:
        cls = SeismicIndex if ctype == "u16" else SeismicIndexLV
    return Index(cls.build_from_dataset(dataset, **params, num_threads=num_threads))


def _doc_ids(doc_ids, n: int):
    if doc_ids is None:
        return [str(i) for i in range(n)]
    ids = [str(d) for d in doc_ids]
    if len(ids) != n:
        raise ValueError(f"{len(ids)} doc_ids for {n} documents")
    return ids


_NATIVE = (SeismicIndex, SeismicIndexLV, SeismicIndexRaw, SeismicIndexRawLV, SeismicIndexDotPacking8)
_SAVE_MAGIC = b"SEISMIC\0"  # the start of every file written by Index.save


def load(path, cls=None) -> "Index":
    """Reads an index written by :meth:`Index.save`.

    A file written by the ``save`` method of one of the index classes has no header naming its
    class. To read it, pass that class as ``cls``, e.g. ``cls=seismic.SeismicIndexRaw``. A file
    written by :meth:`Index.save` is read as usual whatever ``cls`` is.
    """
    path = os.fspath(path)
    if cls is None:
        return Index(_load(path))
    if cls not in _NATIVE:
        names = ", ".join(c.__name__ for c in _NATIVE)
        raise TypeError(f"cls must be one of {names}, got {cls!r}")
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
        self._vocab = None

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
        """The input's document ids by position, or ``None`` if it had none (``.bin`` files)."""
        ids = self.native._doc_ids
        return None if ids is None else np.array(ids, dtype=object)

    @property
    def vocabulary(self) -> Optional[Dict[str, int]]:
        """The component id of each token, or ``None`` if the index was built from a ``.bin``
        file. Data given by integer components has the vocabulary ``{"42": 42, ...}``."""
        if self._vocab is None:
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
        comps, vals, offs, single = self._query_batch(queries)
        dist, ids = self.native._search_csr(
            comps, vals, offs, int(k), int(query_cut), float(heap_factor), int(n_knn), bool(first_sorted),
            int(num_threads),
        )
        n = offs.size - 1
        dist, ids = dist.reshape(n, k), ids.reshape(n, k)
        return (dist[0], ids[0]) if single else (dist, ids)

    def _token_ids(self, tokens, values):
        vocab = self.vocabulary
        if vocab is None:
            raise ValueError("this index has no vocabulary (built from a .bin file): pass integer components")
        pairs = [(vocab[t], v) for t, v in zip(tokens, values) if t in vocab]
        return [c for c, _ in pairs], [v for _, v in pairs]

    def _query_batch(self, queries):
        """``(components u32, values f32, offsets i64, single)``."""
        if isinstance(queries, dict):
            queries, single = [queries], True
        else:
            single = False
        if _is_token_docs(queries):
            comps, vals, offs = [], [], [0]
            for q in queries:
                c, v = self._token_ids(list(q.keys()), list(q.values()))
                comps += c
                vals += v
                offs.append(len(comps))
        elif isinstance(queries, (tuple, list)) and len(queries) == 2:
            c, v = np.asarray(queries[0]), np.asarray(queries[1], dtype=np.float32).ravel()
            if c.dtype.kind in "US" or c.dtype == object:
                c, v = self._token_ids([str(t) for t in c.ravel()], v)
            comps, vals, offs, single = c, v, [0, len(c)], True
        elif _is_csr(queries):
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
        # Components beyond u32 match nothing; keep them out of the u32 conversion.
        comps = np.where(comps > np.iinfo(np.uint32).max, np.iinfo(np.uint32).max, comps)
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
