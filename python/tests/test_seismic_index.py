"""The unified Python API: seismic.build / seismic.load / seismic.Index."""

import json
import os
import struct
import tempfile

import numpy as np
import pytest

import seismic


def random_csr(n, dim, nnz, seed):
    rng = np.random.default_rng(seed)
    comps, vals, offs = [], [], [0]
    for _ in range(n):
        c = np.sort(rng.choice(dim, size=nnz, replace=False))
        comps.append(c)
        vals.append(rng.random(nnz, dtype=np.float32) + 0.05)
        offs.append(offs[-1] + nnz)
    return np.concatenate(comps), np.concatenate(vals), np.array(offs)


def dense(csr, dim):
    comps, vals, offs = csr
    out = np.zeros((len(offs) - 1, dim), dtype=np.float32)
    for i in range(len(offs) - 1):
        out[i, comps[offs[i]:offs[i + 1]]] = vals[offs[i]:offs[i + 1]]
    return out


def write_bin(path, csr):
    comps, vals, offs = csr
    with open(path, "wb") as f:
        f.write(struct.pack("<I", len(offs) - 1))
        for s, e in zip(offs[:-1], offs[1:]):
            f.write(struct.pack("<I", e - s))
            f.write(comps[s:e].astype("<u4").tobytes())
            f.write(vals[s:e].astype("<f4").tobytes())


def write_jsonl(path, csr, prefix="d"):
    comps, vals, offs = csr
    with open(path, "w") as f:
        for i in range(len(offs) - 1):
            vector = {f"t{c}": float(v) for c, v in zip(comps[offs[i]:offs[i + 1]], vals[offs[i]:offs[i + 1]])}
            f.write(json.dumps({"id": f"{prefix}{i}", "content": "", "vector": vector}) + "\n")


DIM = 600
DOCS = random_csr(1500, DIM, 25, seed=0)
QUERIES = random_csr(40, DIM, 15, seed=1)
EXACT = dense(QUERIES, DIM) @ dense(DOCS, DIM).T
PARAMS = dict(n_postings=300)


def recall(ids, k=10):
    truth = np.argsort(-EXACT, axis=1)[:, :k]
    return np.mean([len(set(a) & set(b)) / k for a, b in zip(ids, truth)])


@pytest.fixture(scope="module")
def index():
    return seismic.build(DOCS, **PARAMS)


def test_build_from_memory_and_search_batch(index):
    assert isinstance(index, seismic.Index)
    assert len(index) == 1500 and index.dim == DIM and index.components == "u16"
    assert index.nbytes > 0
    dist, ids = index.search(QUERIES, k=10, query_cut=15, heap_factor=0.9)
    assert dist.shape == ids.shape == (40, 10)
    assert dist.dtype == np.float32 and ids.dtype == np.int64
    # Distances are inner products of the returned documents, best first.
    np.testing.assert_allclose(dist, np.take_along_axis(EXACT, ids, 1), rtol=1e-2)
    assert np.all(np.diff(dist, axis=1) <= 0)
    assert recall(ids) > 0.9


def test_query_forms_agree(index):
    comps, vals, offs = QUERIES
    batch = index.search(QUERIES, k=5)
    first = index.search((comps[: offs[1]], vals[: offs[1]]), k=5)
    assert first[0].shape == (5,)
    np.testing.assert_array_equal(first[1], batch[1][0])
    # With integer components, the vocabulary names component c "c".
    as_dict = index.search({str(c): v for c, v in zip(comps[: offs[1]], vals[: offs[1]])}, k=5)
    np.testing.assert_array_equal(as_dict[1], batch[1][0])
    scipy_sparse = pytest.importorskip("scipy.sparse")
    matrix = scipy_sparse.csr_matrix((vals, comps, offs), shape=(40, DIM))
    np.testing.assert_array_equal(index.search(matrix, k=5)[1], batch[1])


def test_missing_results_are_padded(index):
    comps, vals, offs = QUERIES
    dist, ids = index.search((comps[:1], vals[:1]), k=len(index) + 5)
    assert np.all(ids[-5:] == -1) and np.all(np.isinf(dist[-5:]))


def test_files_build_the_same_index():
    with tempfile.TemporaryDirectory() as tmp:
        binf, jsonf = os.path.join(tmp, "d.bin"), os.path.join(tmp, "d.jsonl")
        write_bin(binf, DOCS)
        write_jsonl(jsonf, DOCS)
        from_bin = seismic.build(binf, num_threads=1, **PARAMS)
        from_json = seismic.build(jsonf, **PARAMS)
    assert isinstance(from_bin.native, seismic.SeismicIndexRaw)
    assert from_bin.doc_ids is None and from_bin.vocabulary is None
    assert list(from_json.doc_ids[:3]) == ["d0", "d1", "d2"]
    _, ids = from_bin.search(QUERIES, k=10, query_cut=15, heap_factor=0.9)
    assert recall(ids) > 0.9
    # JSON tokens get their own ids: query them by token.
    comps, vals, offs = QUERIES
    queries = [
        {f"t{c}": v for c, v in zip(comps[offs[i]:offs[i + 1]], vals[offs[i]:offs[i + 1]])} for i in range(40)
    ]
    _, ids = from_json.search(queries, k=10, query_cut=15, heap_factor=0.9)
    assert recall(ids) > 0.9


def test_token_documents():
    docs = [{"apple": 1.0, "pie": 0.5}, {"pie": 1.0, "crust": 2.0}, {"apple": 0.2, "crust": 0.1}]
    index = seismic.build(docs, doc_ids=["a", "b", "c"], n_postings=10)
    dist, ids = index.search({"crust": 1.0, "unknown": 5.0}, k=3)
    assert list(ids) == [1, 2, -1]
    np.testing.assert_allclose(dist[:2], [2.0, 0.1], rtol=1e-2)
    assert list(index.doc_ids[ids[:2]]) == ["b", "c"]
    assert index.doc_ids is index.doc_ids  # cached across accesses
    with pytest.raises(ValueError, match="components must be"):
        seismic.build(docs, components="invalid")
    with pytest.raises(ValueError, match="2 components but 1 values"):
        index.search((["apple", "pie"], [1.0]), k=2)


def test_save_load(index):
    before = index.search(QUERIES, k=10)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "s.index")
        index.save(path)
        loaded = seismic.load(path)
        with pytest.raises(OSError, match="not a file written by seismic.Index.save"):
            seismic.load(os.path.join(os.path.dirname(seismic.__file__), "__init__.py"))
        bad_header = os.path.join(tmp, "bad.index")
        with open(bad_header, "wb") as f:
            f.write(b"SEISMIC\0" + struct.pack("<II", 1, 0xFFFF_FFFF))
        with pytest.raises(OSError, match="invalid header"):
            seismic.load(bad_header)
    assert type(loaded.native) is type(index.native)
    after = loaded.search(QUERIES, k=10)
    np.testing.assert_array_equal(before[0], after[0])
    np.testing.assert_array_equal(before[1], after[1])


def test_variants():
    comps, vals, offs = DOCS
    wide = seismic.build((comps + 70_000, vals, offs), **PARAMS)
    assert wide.components == "u32" and isinstance(wide.native, seismic.SeismicIndexLV)
    _, ids = wide.search((QUERIES[0] + 70_000, QUERIES[1], QUERIES[2]), k=10, query_cut=15, heap_factor=0.9)
    assert recall(ids) > 0.9
    packed = seismic.build(DOCS, encoder="dotpacking8", **PARAMS)
    assert isinstance(packed.native, seismic.SeismicIndexDotPacking8)
    _, ids = packed.search(QUERIES, k=10, query_cut=15, heap_factor=0.9)
    assert recall(ids) > 0.8
    with pytest.raises(ValueError, match="does not fit"):
        seismic.build((comps + 70_000, vals, offs), components="u16")


def test_knn_graph():
    index = seismic.build(DOCS, knn=5, **PARAMS)
    assert index.knn_len == 5
    _, ids = index.search(QUERIES, k=10, query_cut=5, heap_factor=0.9, n_knn=5)
    assert recall(ids) > 0.8


def test_input_errors():
    comps, vals, offs = DOCS
    # A leading empty document: Seismic would skip it and shift every position after it.
    with pytest.raises(ValueError, match="document 0 has no components"):
        seismic.build((comps, vals, np.concatenate([[0], offs])))
    # Decreasing offsets are rejected without materializing a full diff array.
    bad_offs = offs.copy()
    bad_offs[2] = bad_offs[1] - 1
    with pytest.raises(ValueError, match="non-decreasing"):
        seismic.build((comps, vals, bad_offs))
    with pytest.raises(ValueError, match="cannot read"):
        seismic.build("documents.csv")
    with pytest.raises(TypeError):
        seismic.build(np.zeros((3, 3)))


def test_load_files_written_by_the_classes(index):
    """seismic.load reads a file written by a class's own save when given that class as cls, and
    still reads its own files when cls is given."""
    before = index.search(QUERIES, k=10)
    with tempfile.TemporaryDirectory() as tmp:
        index.native.save(os.path.join(tmp, "old"))  # the class's save appends .index.seismic
        old_file = os.path.join(tmp, "old.index.seismic")
        with pytest.raises(OSError, match="cls=seismic.SeismicIndex"):
            seismic.load(old_file)
        loaded = seismic.load(old_file, cls=seismic.SeismicIndex)
        assert isinstance(loaded.native, seismic.SeismicIndex)
        np.testing.assert_array_equal(loaded.search(QUERIES, k=10)[1], before[1])

        new_file = os.path.join(tmp, "new.index")
        loaded.save(new_file)
        again = seismic.load(new_file, cls=seismic.SeismicIndexRaw)  # the header names the class
        assert isinstance(again.native, seismic.SeismicIndex)
        np.testing.assert_array_equal(again.search(QUERIES, k=10)[1], before[1])

        with pytest.raises(TypeError, match="cls must be one of"):
            seismic.load(old_file, cls=seismic.SeismicDataset)
