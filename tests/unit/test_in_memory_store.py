from promptsentinel.vectorstore.in_memory_store import InMemoryVectorStore


def test_nearest_returns_most_similar_entry_first():
    store = InMemoryVectorStore()
    store.add("cat", [1.0, 0.0, 0.0])
    store.add("dog", [0.0, 1.0, 0.0])
    store.add("kitten", [0.9, 0.1, 0.0])  # close to "cat"

    results = store.nearest([1.0, 0.0, 0.0], k=2)

    assert results[0][0] == "cat"
    assert results[0][1] > results[1][1]


def test_nearest_respects_k():
    store = InMemoryVectorStore()
    for i in range(5):
        store.add(f"item-{i}", [float(i), 0.0, 0.0])

    results = store.nearest([1.0, 0.0, 0.0], k=2)

    assert len(results) == 2


def test_identical_vector_has_similarity_close_to_one():
    store = InMemoryVectorStore()
    store.add("exact", [0.5, 0.5, 0.5])

    results = store.nearest([0.5, 0.5, 0.5], k=1)

    assert results[0][0] == "exact"
    assert abs(results[0][1] - 1.0) < 1e-9


def test_orthogonal_vectors_have_zero_similarity():
    store = InMemoryVectorStore()
    store.add("perpendicular", [1.0, 0.0])

    results = store.nearest([0.0, 1.0], k=1)

    assert abs(results[0][1] - 0.0) < 1e-9


def test_empty_store_returns_no_results():
    store = InMemoryVectorStore()

    results = store.nearest([1.0, 0.0], k=1)

    assert results == []


def test_len_tracks_number_of_entries():
    store = InMemoryVectorStore()
    assert len(store) == 0
    store.add("a", [1.0])
    store.add("b", [0.5])
    assert len(store) == 2


def test_zero_vector_does_not_raise_division_by_zero():
    store = InMemoryVectorStore()
    store.add("zero", [0.0, 0.0, 0.0])

    results = store.nearest([1.0, 0.0, 0.0], k=1)

    assert results[0][1] == 0.0
