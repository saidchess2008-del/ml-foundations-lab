import numpy as np

# 1. Сложи матрицу (3, 4) и вектор-строку (4,) через broadcasting
M = np.array([
    [1, 2, 3, 4],
    [5, 6, 7, 8],
    [9, 10, 11, 12],
], dtype=float)
row_bias = np.array([10.0, 20.0, 30.0, 40.0])

M_plus_row = M + row_bias  # TODO: M + row_bias
assert M_plus_row.shape == (3, 4) and M_plus_row[1, 2] == 37.0

# 2. Прибавь вектор-столбец (3, 1) к каждой строке матрицы M
col_bias = np.array([[100.0], [200.0], [300.0]])

M_plus_col = M + col_bias  # TODO: M + col_bias
assert M_plus_col.shape == (3, 4) and M_plus_col[2, 0] == 309.0

# 3. Стандартизация (Z-score) каждого столбца матрицы X: (X - mean) / std
X = np.array([
    [10.0, 100.0],
    [20.0, 200.0],
    [30.0, 300.0],
])
X_std = (X - X.mean(axis=0)) / X.std(axis=0)  # TODO: (X - X.mean(axis=0)) / X.std(axis=0)
assert X_std.shape == (3, 2)
assert np.allclose(X_std.mean(axis=0), np.array([0.0, 0.0]))
assert np.allclose(X_std.std(axis=0), np.array([1.0, 1.0]))

# 4. Матричное умножение A (2x3) на B (3x2) -> результат (2x2)
A = np.array([[1, 2, 3], [4, 5, 6]], dtype=float)
B = np.array([[7, 8], [9, 10], [11, 12]], dtype=float)

AB = np.matmul(A , B)  # TODO: A @ B (или np.matmul(A, B))
assert AB.shape == (2, 2) and np.array_equal(AB, np.array([[58.0, 64.0], [139.0, 154.0]]))

# 5. Транспонирование: проверь форму (A @ B).T
AB_T = AB.T  # TODO: AB.T
assert AB_T.shape == (2, 2) and AB_T[0, 1] == 139.0

# 6. Евклидово расстояние между двумя точками p1 и p2
p1 = np.array([1.0, 2.0, 3.0])
p2 = np.array([4.0, 6.0, 3.0])

euclid_dist = np.linalg.norm(p1-p2) # TODO: np.linalg.norm(p1 - p2)
assert np.isclose(euclid_dist, 5.0)

# 7. Косинусное сходство между двумя векторами u и v
u = np.array([1.0, 2.0, 3.0])
v = np.array([2.0, 4.0, 6.0])  # сонаправленный вектор -> сходство должно быть равно 1.0

cos_sim_uv = np.dot(u,v) / (np.linalg.norm(u) * np.linalg.norm(v))  # TODO: np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))
assert np.isclose(cos_sim_uv, 1.0)

# 8. Найди наиболее похожий вектор из матрицы docs (4x3) на запрос query (3,) по косинусному сходству
docs = np.array([
    [1.0, 0.0, 0.0],  # doc 0
    [0.0, 1.0, 0.0],  # doc 1
    [2.0, 0.0, 1.0],  # doc 2
    [0.0, 0.0, 1.0],  # doc 3
])
query = np.array([1.0, 0.0, 0.5])

# Подсказка: для каждой строки docs вычисли косинусное сходство с query через np.linalg.norm(..., axis=1)
doc_norms = np.linalg.norm(docs, axis=1)
query_norm = np.linalg.norm(query)
similarities = (np.matmul(docs,query) /(doc_norms * query_norm))  # TODO: (docs @ query) / (doc_norms * query_norm)
best_doc_idx = int(np.argmax(similarities))
assert best_doc_idx == 2

print("Все 8 задач Дня 2 решены верно!")