inline uint xorshift32(uint* state) {
    uint x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

inline int rand_int_range(uint* state, int lo, int hi) {
    uint span = (uint)(hi - lo) + 1u;
    uint r = xorshift32(state);
    uint offset = (uint)(((ulong)r * (ulong)span) >> 32);
    return lo + (int)offset;
}

inline float rand_uniform01(uint* state) {
    uint r = xorshift32(state);
    return (float)(r >> 8) * (1.0f / 16777216.0f);
}

inline int dist_euc2d(global const float* coords, uint idx_a, uint idx_b) {
    float dx = coords[2u * idx_a] - coords[2u * idx_b];
    float dy = coords[2u * idx_a + 1u] - coords[2u * idx_b + 1u];
    return (int)(sqrt(dx * dx + dy * dy) + 0.5f); // округление до ближайшего целого
}

inline long calculate_total_length(global const float* coords,
                                   global const ushort* tour,
                                   uint N) {
    long total = 0;
    for (uint idx = 0; idx < N; ++idx) {
        uint u = (uint)tour[idx];
        uint v = (uint)tour[(idx + 1u < N) ? (idx + 1u) : 0u];
        total += (long)dist_euc2d(coords, u, v);
    }
    return total;
}

inline void reverse_segment(global ushort* tour, uint i, uint j) {
    while (i < j) {
        ushort tmp = tour[i];
        tour[i] = tour[j];
        tour[j] = tmp;
        ++i;
        --j;
    }
}

__kernel void TSP_basic(global const float* coords,   // 2 * N: [x0, y0, x1, y1, ...]
                        global ushort* cur_tours,    // K * N
                        global ushort* best_tours,   // K * N
                        global long* cur_lens,       // K
                        global long* best_lens,      // K
                        global const uint* K_buf,    // scalar buffer
                        global const uint* N_buf,    // scalar buffer
                        global uint* rng_states,     // K
                        global const float* temp_buf, // scalar buffer
                        global const uint* steps_buf // scalar buffer
) {
    uint gid = (uint)get_global_id(0);
    uint K = K_buf[0];
    uint N = N_buf[0];
    float temp = temp_buf[0];
    uint steps = steps_buf[0];
    if (gid >= K || N < 4u) {
        return;
    }

    uint state = rng_states[gid];
    if (state == 0u) {
        state = 0x9e3779b9u ^ (gid + 1u);
    }

    global ushort* cur_tour = cur_tours + (ulong)gid * (ulong)N;
    global ushort* best_tour = best_tours + (ulong)gid * (ulong)N;

    long cur_len = cur_lens[gid];
    long best_len = best_lens[gid];

    if (cur_len < 0) {
        cur_len = calculate_total_length(coords, cur_tour, N);
        best_len = cur_len;
        for (uint idx = 0; idx < N; ++idx) {
            best_tour[idx] = cur_tour[idx];
        }
    }

    for (uint s = 0; s < steps; ++s) {
        uint i = (uint)rand_int_range(&state, 0, (int)(N - 2u));
        uint max_len = (N - 1u) - i;
        if (max_len > N - 2u) {
            max_len = N - 2u;
        }
        uint seg_len = (uint)rand_int_range(&state, 1, (int)max_len);
        uint j = i + seg_len;

        uint prev_i = (i == 0u) ? (N - 1u) : (i - 1u);
        uint next_j = (j + 1u < N) ? (j + 1u) : 0u;

        uint A = (uint)cur_tour[prev_i];
        uint B = (uint)cur_tour[i];
        uint C = (uint)cur_tour[j];
        uint D = (uint)cur_tour[next_j];

        int old_edges = dist_euc2d(coords, A, B) + dist_euc2d(coords, C, D);
        int new_edges = dist_euc2d(coords, A, C) + dist_euc2d(coords, B, D);
        int delta = new_edges - old_edges;

        bool accept = false;
        if (delta <= 0) {
            accept = true;
        } else if (temp > 1e-9f) {
            float prob = exp(-(float)delta / temp);
            float r = rand_uniform01(&state);
            if (r < prob) {
                accept = true;
            }
        }

        if (accept) {
            reverse_segment(cur_tour, i, j);
            cur_len += (long)delta;

            if (cur_len < best_len) {
                best_len = cur_len;
                for (uint idx = 0; idx < N; ++idx) {
                    best_tour[idx] = cur_tour[idx];
                }
            }
        }
    }

    cur_lens[gid] = cur_len;
    best_lens[gid] = best_len;
    rng_states[gid] = state;
}

__kernel void TSP_reheating_random_g(global const float* coords,
                                    global ushort* cur_tours,
                                    global ushort* best_tours,
                                    global long* cur_lens,
                                    global long* best_lens,
                                    global const uint* K_buf,
                                    global const uint* N_buf,
                                    global uint* rng_states,
                                    global const float* temperature_by_chain,
                                    global const uint* steps_buf,
                                    global const float* T_min_buf) {
    uint gid = (uint)get_global_id(0);
    uint K = K_buf[0];
    if (gid >= K) {
        return;
    }

    uint N = N_buf[0];
    float temp = temperature_by_chain[gid];
    float T_min = T_min_buf[0];
    uint steps = steps_buf[0];
    if (N < 4u || temp < T_min) {
        return;
    }

    uint state = rng_states[gid];
    if (state == 0u) {
        state = 0x9e3779b9u ^ (gid + 1u);
    }

    global ushort* cur_tour = cur_tours + (ulong)gid * (ulong)N;
    global ushort* best_tour = best_tours + (ulong)gid * (ulong)N;
    long cur_len = cur_lens[gid];
    long best_len = best_lens[gid];

    if (cur_len < 0) {
        cur_len = calculate_total_length(coords, cur_tour, N);
        best_len = cur_len;
        for (uint idx = 0; idx < N; ++idx) {
            best_tour[idx] = cur_tour[idx];
        }
    }

    for (uint s = 0; s < steps; ++s) {
        uint i = (uint)rand_int_range(&state, 0, (int)(N - 2u));
        uint max_len = (N - 1u) - i;
        if (max_len > N - 2u) {
            max_len = N - 2u;
        }
        uint seg_len = (uint)rand_int_range(&state, 1, (int)max_len);
        uint j = i + seg_len;

        uint prev_i = (i == 0u) ? (N - 1u) : (i - 1u);
        uint next_j = (j + 1u < N) ? (j + 1u) : 0u;
        uint A = (uint)cur_tour[prev_i];
        uint B = (uint)cur_tour[i];
        uint C = (uint)cur_tour[j];
        uint D = (uint)cur_tour[next_j];

        int old_edges = dist_euc2d(coords, A, B) + dist_euc2d(coords, C, D);
        int new_edges = dist_euc2d(coords, A, C) + dist_euc2d(coords, B, D);
        int delta = new_edges - old_edges;

        bool accept = false;
        if (delta <= 0) {
            accept = true;
        } else if (temp > 1e-9f) {
            float probability = exp(-(float)delta / temp);
            accept = rand_uniform01(&state) < probability;
        }

        if (accept) {
            reverse_segment(cur_tour, i, j);
            cur_len += (long)delta;
            if (cur_len < best_len) {
                best_len = cur_len;
                for (uint idx = 0; idx < N; ++idx) {
                    best_tour[idx] = cur_tour[idx];
                }
            }
        }
    }

    cur_lens[gid] = cur_len;
    best_lens[gid] = best_len;
    rng_states[gid] = state;
}

__kernel void TSP_basket(global const float* coords,
                         global ushort* cur_tours,
                         global ushort* best_tours,
                         global long* cur_lens,
                         global long* best_lens,
                         global uint* rng_states,
                         global float* basket_weights,
                         uint K,
                         uint N,
                         uint B,
                         float temp,
                         uint steps,
                         float decay,
                         float improvement_bonus,
                         float minimum_weight) {
    uint gid = (uint)get_global_id(0);
    if (gid >= K || N < 4u || B == 0u) {
        return;
    }

    uint state = rng_states[gid];
    if (state == 0u) {
        state = 0x9e3779b9u ^ (gid + 1u);
    }

    global ushort* cur_tour = cur_tours + (ulong)gid * (ulong)N;
    global ushort* best_tour = best_tours + (ulong)gid * (ulong)N;
    global float* weights = basket_weights + (ulong)gid * (ulong)B;
    long cur_len = cur_lens[gid];
    long best_len = best_lens[gid];

    if (cur_len < 0) {
        cur_len = calculate_total_length(coords, cur_tour, N);
        best_len = cur_len;
        for (uint idx = 0; idx < N; ++idx) {
            best_tour[idx] = cur_tour[idx];
        }
    }

    uint max_segment = N - 2u;
    for (uint step = 0; step < steps; ++step) {
        float weight_total = 0.0f;
        for (uint basket = 0; basket < B; ++basket) {
            weight_total += weights[basket];
        }

        uint chosen_basket;
        if (weight_total > 0.0f) {
            float target = rand_uniform01(&state) * weight_total;
            float cumulative = 0.0f;
            chosen_basket = B - 1u;
            for (uint basket = 0; basket < B; ++basket) {
                cumulative += weights[basket];
                if (target < cumulative) {
                    chosen_basket = basket;
                    break;
                }
            }
        } else {
            chosen_basket = (uint)rand_int_range(&state, 0, (int)(B - 1u));
        }

        uint seg_min = 1u + (chosen_basket * max_segment) / B;
        uint seg_max = 1u + ((chosen_basket + 1u) * max_segment) / B - 1u;
        uint seg_len = (uint)rand_int_range(&state, (int)seg_min, (int)seg_max);
        uint i = (uint)rand_int_range(&state, 0, (int)(N - 1u - seg_len));
        uint j = i + seg_len;
        uint prev_i = (i == 0u) ? (N - 1u) : (i - 1u);
        uint next_j = (j + 1u < N) ? (j + 1u) : 0u;

        uint A = (uint)cur_tour[prev_i];
        uint city_b = (uint)cur_tour[i];
        uint city_c = (uint)cur_tour[j];
        uint D = (uint)cur_tour[next_j];
        int old_edges = dist_euc2d(coords, A, city_b) + dist_euc2d(coords, city_c, D);
        int new_edges = dist_euc2d(coords, A, city_c) + dist_euc2d(coords, city_b, D);
        int delta = new_edges - old_edges;

        bool accept = false;
        if (delta <= 0) {
            accept = true;
        } else if (temp > 1e-9f) {
            float probability = exp(-(float)delta / temp);
            accept = rand_uniform01(&state) < probability;
        }

        if (accept) {
            reverse_segment(cur_tour, i, j);
            cur_len += (long)delta;
            if (delta < 0) {
                weights[chosen_basket] += improvement_bonus;
            }
            if (cur_len < best_len) {
                best_len = cur_len;
                for (uint idx = 0; idx < N; ++idx) {
                    best_tour[idx] = cur_tour[idx];
                }
            }
        }
    }

    for (uint basket = 0; basket < B; ++basket) {
        float decayed = weights[basket] * decay;
        weights[basket] = fmax(decayed, minimum_weight);
    }

    cur_lens[gid] = cur_len;
    best_lens[gid] = best_len;
    rng_states[gid] = state;
}