from solvers import *


solver = TSP_solver_knn(path="kernel.cl")
best_tour, best_len, hist = solver(
    tsp_path="data/ei8246.tsp",
    opt_length=206_171,
    K=2000,
    T0=7.0,
    T_min=0.001,
    r=0.991,
    steps_per_temp=2300,
    init_mode="nn",
    max_reheats = 40,
    Q_stuck = 60,
    Q_grow = 70,
    M = 32,
    knn_probability = 0.99,
    epsilon = 0.00001
)
print("Final best length:", best_len)