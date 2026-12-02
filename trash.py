from solvers import *


# if __name__ == "__main__":
#     solver = TSP_solver_basic(path="kernel.cl")
#     best_tour, best_len, hist = solver(
#         tsp_path="data/ei8246.tsp",
#         opt_length=206_171,
#         K=200,
#         T0=2000.0,
#         T_min=0.05,
#         r=0.98,
#         steps_per_temp=5000,
#         init_mode="nn",
#     )
#     print("Final best length:", best_len)


if __name__ == "__main__" and False:
    solver = TSP_solver_basket(path="kernel.cl")
    best_tour, best_len, hist = solver(
        tsp_path="data/qa194.tsp",
        opt_length=206_171,
        K=200,
        T0=2000.0,
        T_min=0.05,
        r=0.999,
        steps_per_temp=5000,
        init_mode="random",
    )
    print("Final best length:", best_len)


# if __name__ == "__main__": # ---
#     solver = TSP_solver_basic(path="kernel.cl")
#     best_tour, best_len, hist = solver(
#         tsp_path="data/rw1621.tsp",
#         opt_length=26_051,
#         K=200,
#         T0=20.0,
#         T_min=0.001,
#         r=0.995,
#         steps_per_temp=20200,
#         init_mode="nn",
#         # decay = 0.5
# 
#     )
#     print("Final best length:", best_len)
# 

# if __name__ == "__main__":
#     solver = TSP_solver_reheating(path="kernel.cl")
#     best_tour, best_len, hist = solver(
#         tsp_path="data/rw1621.tsp",
#         opt_length=26_051,
#         K=200,
#         T0=60.0,
#         T_min=0.001,
#         r=0.991,
#         steps_per_temp=20200,
#         init_mode="nn",
#         max_reheats = 30,
#         Q_stuck = 50,
#         Q_grow = 50,

#     )
#     print("Final best length:", best_len)



if __name__ == "__main__":
    solver = TSP_solver_knn(path="kernel.cl")
    best_tour, best_len, hist = solver(
        tsp_path="data/rw1621.tsp",
        opt_length=26_051,
        K=2000,
        T0=5.0,
        T_min=0.001,
        r=0.991,
        steps_per_temp=20200,
        init_mode="nn",
        max_reheats = 30,
        Q_stuck = 50,
        Q_grow = 50,
        M = 16,
    )
    print("Final best length:", best_len)


# if __name__ == "__main__":
#     solver = TSP_solver_reheating_random_g(path="kernel.cl")
#     best_tour, best_len, hist = solver(
#         tsp_path="data/rw1621.tsp",
#         opt_length=26_051,
#         K=200,
#         T0=60.0,
#         T_min=0.001,
#         r=0.991,
#         steps_per_temp=20200,
#         init_mode="nn",
#         max_reheats = 10,
#         Q_stuck = 5,
#         Q_grow = 5,
#     )
#     print("Final best length:", best_len)


if __name__ == "__main__" and False:
    solver = TSP_solver_basic(path="kernel.cl")
    best_tour, best_len, hist = solver(
        tsp_path="data/qa194.tsp",
        opt_length=9_352,
        K=200,
        T0=600.0,
        T_min=0.05,
        r=0.99,
        steps_per_temp=5000,
        init_mode="nn",
    )
    print("Final best length:", best_len)