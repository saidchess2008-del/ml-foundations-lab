import numpy as np

# 1. Создай массив чисел от 10 до 49 включительно
arr_1 = np.arange(10,50) # TODO: np.arange(...)
assert arr_1 is not None and arr_1[0] == 10 and arr_1[-1] == 49 and len(arr_1) == 40

# 2. Разверни массив arr_1 в обратном порядке (от 49 до 10)
arr_2 = arr_1[::-1]  # TODO: slicing [::-1]
assert np.array_equal(arr_2, np.arange(49, 9, -1))

# 3. Создай матрицу 3x3 со значениями от 0 до 8
mat_3x3 = np.arange(9).reshape(3,3)  # TODO: np.arange(9).reshape(3, 3)
assert mat_3x3 is not None and mat_3x3.shape == (3, 3) and mat_3x3[1, 1] == 4

# 4. Найди индексы ненулевых элементов в массиве [1, 2, 0, 0, 4, 0, 7]
arr_3 = [1, 2, 0, 0, 4, 0, 7]
nz_idx = np.nonzero(arr_3)  # TODO: np.nonzero(...) или np.flatnonzero(...)
assert np.array_equal(nz_idx[0] if isinstance(nz_idx, tuple) else nz_idx, np.array([0, 1, 4, 6]))

# 5. Создай единичную матрицу 4x4 (единицы на главной диагонали, нули везде)
eye_4 = np.eye(4)  # TODO: np.eye(4)
assert eye_4 is not None and eye_4.shape == (4, 4) and np.trace(eye_4) == 4.0

# 6. Дан массив scores. Замени все значения меньше 50 на 0, а остальные оставь как есть
scores = np.array([12, 85, 49, 50, 99, 3, 64])
clipped_scores = np.where(scores<50,0,scores)  # TODO: np.where(scores < 50, 0, scores)
assert np.array_equal(clipped_scores, np.array([0, 85, 0, 50, 99, 0, 64]))

# 7. Посчитай среднее значение и стандартное отклонение по каждой строке матрицы (axis=1)
grid = np.array([
    [10.0, 20.0, 30.0],
    [2.0,  4.0,  6.0],
])
row_means = grid.mean(axis=1)  # TODO: grid.mean(axis=1)
row_stds = grid.std(axis=1)   # TODO: grid.std(axis=1)
assert np.allclose(row_means, np.array([20.0, 4.0]))
assert np.allclose(row_stds, np.array([8.1649658, 1.63299316]))

# 8. Нормализуй вектор v в диапазон [0.0, 1.0]: (v - min) / (max - min)
v = np.array([5.0, 15.0, 25.0, 35.0])
v_norm = (v - v.min()) / (v.max() - v.min())  # TODO
assert np.allclose(v_norm, np.array([0.0, 1/3, 2/3, 1.0]))

print("Все 8 задач Дня 1 решены верно!")