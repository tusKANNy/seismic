# Python Usage

##  Installation

## Package Installation
There are two (+1) options for installing Seismic's Python binding `pyseismic-lsr`. 
The first option is easier but may provide suboptimal performance, while the second one is slightly more complicated but runs faster.

There is also a third option: install the Python ibinding for the latest version of Seismic for the Github repository. This version may be still unpublished but includes latest bugfixes.

### Python - Easy installation
If you are not interested in obtaining maximum performance, you can install the package from a prebuilt Wheel.
If a compatible wheel exists for your platform, `pip` will download and install it directly, avoiding the compilation phase.
If no compatible wheel exists, pip will download the source distribution and attempt to compile it using the Rust compiler (rustc).
```bash
pip install pyseismic-lsr
```

Prebuilt wheels are available for Linux platforms (x86_64, i686, aarch64) with different Python implementations (CPython, PyPy) for Linux distros using glibc 2.17 or later.
Wheels are also available on x86_64 platforms with Linux distros using MUSL 1.2 or later.

### Python - Maximum performance
If you want to compile the package optimized for your CPU, install the package from the Source Distribution.

To do that you need to have the Rust toolchain installed. Use the following commands:

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
```

Then, you can run the following command to compile Seismic and install its Python interface:

```bash
RUSTFLAGS="-C target-cpu=native" pip install --no-binary :all: pyseismic-lsr
```

This will compile the Rust code tailored for your machine, providing maximum performance.

### Python - Maximum performance with latest version from Github repository

First, we clone the Seismic Git repository:

```bash
git clone git@github.com:TusKANNy/seismic.git
cd seismic
```

Then, we compile and install Seismic with `maturin`:

```bash
pip install maturin
RUSTFLAGS="-C target-cpu=native" maturin develop --release --features python
```

## Quick start: `seismic.build`

`seismic.build` builds an index from in-memory data or a file, and `Index.search` takes one query
or a batch and returns NumPy arrays. kANNolo and tachiom follow the same conventions, also when
used through the `tuskanny` package.

```python
import seismic

# In memory: a scipy.sparse matrix, a (components, values, offsets) tuple, or {token: weight} dicts.
index = seismic.build(documents, n_postings=3500)
# From a file: .bin (integer components) or .jsonl / .json / .tar.gz (token strings).
index = seismic.build("documents.jsonl")

distances, ids = index.search(queries, k=10, query_cut=10, heap_factor=0.7)
# One query: a (components, values) pair or a {token: weight} dict -> arrays of shape (k,).
# A batch -> arrays of shape (n_queries, k). ids are positions in the input, padded with -1.
doc_ids = index.doc_ids[ids]           # map valid positions to document ids (filter ids >= 0 if padded)

index.save("my.index")
index = seismic.load("my.index")
# A file written by the save method of one of the classes below names no class: pass it.
index = seismic.load("old.index.seismic", cls=seismic.SeismicIndex)
```

| `build` option | Meaning |
|---|---|
| `components` | `"auto"` (default), `"u16"` or `"u32"`: the type of the component ids |
| `encoder` | `"f16"` (default) or `"dotpacking8"` |
| `knn` | neighbors per document in a kNN graph (SeismicWave), searched with `n_knn=` |
| `doc_ids` | names of in-memory documents (default: their positions) |
| `n_postings`, `summary_energy`, ... | the index configuration, as in the classes below |

`index.native` is the wrapped instance of one of the classes below. These classes keep their own
APIs.

## Usage Example in Python

We can first import the required packages. 

```python
from seismic import SeismicIndex, get_seismic_string
import numpy as np
import json
import ir_datasets
from ir_measures import *
```

Then, we can load a jsonl file containing the embeddings of our documents and build the Seismic index.

```python
json_input_file = "" # your input file

index = SeismicIndex.build(json_input_file)
print("Number of documents: ", index.len)
print("Avg number of non-zero components: ", index.nnz / index.len)
print("Dimensionality of the vectors: ", index.dim)

index.print_space_usage_byte()
```

We are now ready to read the encoded queries from an input jsonl file.

```python
queries_path = "" # your query file

queries = []
with open(queries_path, 'r') as f:
    for line in f:
        queries.append(json.loads(line))

string_type = get_seismic_string()  # Returns 'U100'

queries_ids = np.array([q['id'] for q in queries], dtype=string_type)

query_components = []
query_values = []

for query in queries:
    vector = query['vector']
    query_components.append(np.array(list(vector.keys()), dtype=string_type))
    query_values.append(np.array(list(vector.values()), dtype=np.float32))
```

We can now perform our queries in batch.

```python
results = index.batch_search(
    queries_ids=queries_ids,
    query_components=query_components,
    query_values=query_values,
    k=10,
    query_cut=20,
    heap_factor=0.7,
    sorted=True,
    n_knn=0,
)
```

The top-10 documents matching the queries are stored in `results`.
The final step is to use `ir_measures` for the evaluation of the final results.

```python
ir_results = [ir_measures.ScoredDoc(query_id, doc_id, score) for r in results for (query_id, score, doc_id) in r]
qrels = ir_datasets.load('msmarco-passage/dev/small').qrels

ir_measures.calc_aggregate([RR@10], qrels, ir_results)
```

## Additional Index Variants

Besides `SeismicIndex`, Seismic exports several specialized classes:

- **`SeismicIndexLV`** - For collections with large vocabularies (> 65,535 unique tokens). Uses `u32` component IDs instead of `u16`. Same API as `SeismicIndex`.
- **`SeismicIndexRaw`** - Works with pre-converted binary data (Seismic inner format) instead of JSONL. Uses integer token IDs and binary query files. Useful for benchmarking and Rust-level experiments.
- **`SeismicIndexRawLV`** - Large vocabulary variant of `SeismicIndexRaw`.
- **`SeismicIndexDotPacking8`** - Uses DotPacking8 compression (8-bit values with one quantization step per component) for reduced memory usage. Same query API as `SeismicIndex`. It replaces `SeismicIndexDotVByte`, whose name is kept only to raise a `RuntimeError` pointing here; indexes saved with that class must be rebuilt.
- **`SeismicDataset`** - In-memory dataset for brute-force exact search (no index) or as input to `SeismicIndex.build_from_dataset`. Useful for computing ground truth. Fill it with `add_document(doc_id, tokens, values)` one document at a time, or with `add_documents_by_id(doc_ids, components, values, offsets)`: integer component ids in CSR layout, one call per batch; it returns the number of rows appended, since empty rows are skipped (queries then address component `42` as `"42"`). Pass `dim=` to the constructor when the number of components is known, so the storage is never rebuilt.
- **`SeismicDatasetLV`** - Large vocabulary variant of `SeismicDataset`.

## Utility Functions

- **`get_seismic_string()`** - Returns the NumPy string dtype (`'U100'`) to use when creating arrays of token strings. Use this instead of hardcoding the token length.
