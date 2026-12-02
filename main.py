from solvers import *


solver = TSP_solver_knn(path="kernel.cl")
best_tour, best_len, hist = solver(
    tsp_path="data/pm8079.tsp",
    opt_length=26_051,
    K=4000,
    T0=7.0,
    T_min=0.001,
    r=0.991,
    steps_per_temp=2200,
    init_mode="nn",
    max_reheats = 30,
    Q_stuck = 50,
    Q_grow = 50,
    M = 32,
)
print("Final best length:", best_len)