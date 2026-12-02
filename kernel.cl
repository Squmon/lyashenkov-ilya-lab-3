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

inline int knn_pair_greater(int distance_a, uint city_a,
                            int distance_b, uint city_b) {
    return distance_a > distance_b ||
           (distance_a == distance_b && city_a > city_b);
}

inline int knn_pair_less(int distance_a, uint city_a,
                         int distance_b, uint city_b) {
    return distance_a < distance_b ||
           (distance_a == distance_b && city_a < city_b);
}

__kernel void build_knn(global const float* coords,
                        global const uint* N_buf,
                        global const uint* M_buf,
                        global ushort* knn,
                        global int* knn_distances) {
    uint city = (uint)get_global_id(0);
    uint N = N_buf[0];
    uint M = M_buf[0];
    if (city >= N || M == 0u || M >= N) {
        return;
    }

    ulong row_offset = (ulong)city * (ulong)M;
    uint heap_size = 0u;
    for (uint other = 0u; other < N; ++other) {
        if (other == city) {
            continue;
        }

        int candidate_distance = dist_euc2d(coords, city, other);
        ulong candidate_index = row_offset + (ulong)heap_size;
        if (heap_size < M) {
            knn[candidate_index] = (ushort)other;
            knn_distances[candidate_index] = candidate_distance;
            uint child = heap_size;
            ++heap_size;
            while (child > 0u) {
                uint parent = (child - 1u) / 2u;
                ulong child_index = row_offset + (ulong)child;
                ulong parent_index = row_offset + (ulong)parent;
                uint child_city = (uint)knn[child_index];
                uint parent_city = (uint)knn[parent_index];
                if (!knn_pair_greater(
                        knn_distances[child_index], child_city,
                        knn_distances[parent_index], parent_city)) {
                    break;
                }
                ushort city_tmp = knn[child_index];
                knn[child_index] = knn[parent_index];
                knn[parent_index] = city_tmp;
                int distance_tmp = knn_distances[child_index];
                knn_distances[child_index] = knn_distances[parent_index];
                knn_distances[parent_index] = distance_tmp;
                child = parent;
            }
        } else {
            ulong root_index = row_offset;
            uint root_city = (uint)knn[root_index];
            if (!knn_pair_less(
                    candidate_distance, other,
                    knn_distances[root_index], root_city)) {
                continue;
            }

            knn[root_index] = (ushort)other;
            knn_distances[root_index] = candidate_distance;
            uint parent = 0u;
            while (true) {
                uint left = 2u * parent + 1u;
                if (left >= M) {
                    break;
                }
                uint right = left + 1u;
                uint farther_child = left;
                ulong left_index = row_offset + (ulong)left;
                if (right < M) {
                    ulong right_index = row_offset + (ulong)right;
                    if (knn_pair_greater(
                            knn_distances[right_index],
                            (uint)knn[right_index],
                            knn_distances[left_index],
                            (uint)knn[left_index])) {
                        farther_child = right;
                    }
                }

                ulong parent_index = row_offset + (ulong)parent;
                ulong child_index = row_offset + (ulong)farther_child;
                if (!knn_pair_greater(
                        knn_distances[child_index], (uint)knn[child_index],
                        knn_distances[parent_index], (uint)knn[parent_index])) {
                    break;
                }
                ushort city_tmp = knn[child_index];
                knn[child_index] = knn[parent_index];
                knn[parent_index] = city_tmp;
                int distance_tmp = knn_distances[child_index];
                knn_distances[child_index] = knn_distances[parent_index];
                knn_distances[parent_index] = distance_tmp;
                parent = farther_child;
            }
        }
    }
}

__kernel void initialize_knn_positions(global const ushort* cur_tours,
                                       global ushort* positions,
                                       global const uint* K_buf,
                                       global const uint* N_buf) {
    ulong gid = (ulong)get_global_id(0);
    uint K = K_buf[0];
    uint N = N_buf[0];
    ulong total = (ulong)K * (ulong)N;
    if (gid >= total || N == 0u) {
        return;
    }

    uint chain = (uint)(gid / (ulong)N);
    uint index = (uint)(gid % (ulong)N);
    ulong chain_offset = (ulong)chain * (ulong)N;
    uint city = (uint)cur_tours[gid];
    positions[chain_offset + (ulong)city] = (ushort)index;
}

inline void reverse_knn_segment(global ushort* tour,
                                global ushort* positions,
                                uint N,
                                uint chain,
                                uint i,
                                uint j) {
    uint left = i;
    uint right = j;
    while (left < right) {
        ushort city_tmp = tour[left];
        tour[left] = tour[right];
        tour[right] = city_tmp;
        ++left;
        --right;
    }

    ulong chain_offset = (ulong)chain * (ulong)N;
    for (uint index = i; index <= j; ++index) {
        uint city = (uint)tour[index];
        positions[chain_offset + (ulong)city] = (ushort)index;
    }
}

__kernel void TSP_knn(global const float* coords,
                      global ushort* cur_tours,
                      global ushort* best_tours,
                      global long* cur_lens,
                      global long* best_lens,
                      global const uint* K_buf,
                      global const uint* N_buf,
                      global uint* rng_states,
                      global const float* temp_buf,
                      global const uint* steps_buf,
                      global const ushort* knn,
                      global ushort* positions,
                      global const uint* M_buf,
                      global const float* knn_probability_buf) {
    uint gid = (uint)get_global_id(0);
    uint K = K_buf[0];
    uint N = N_buf[0];
    uint M = M_buf[0];
    float temp = temp_buf[0];
    uint steps = steps_buf[0];
    float knn_probability = knn_probability_buf[0];
    if (gid >= K || N < 4u || M == 0u || M >= N) {
        return;
    }

    uint state = rng_states[gid];
    if (state == 0u) {
        state = 0x9e3779b9u ^ (gid + 1u);
    }

    ulong chain_offset = (ulong)gid * (ulong)N;
    global ushort* cur_tour = cur_tours + chain_offset;
    global ushort* best_tour = best_tours + chain_offset;
    global ushort* chain_positions = positions + chain_offset;
    long cur_len = cur_lens[gid];
    long best_len = best_lens[gid];
    if (cur_len < 0) {
        cur_len = calculate_total_length(coords, cur_tour, N);
        best_len = cur_len;
        for (uint index = 0u; index < N; ++index) {
            best_tour[index] = cur_tour[index];
        }
    }

    for (uint step = 0u; step < steps; ++step) {
        uint i;
        uint j;
        bool selected_knn_move = false;
        if (rand_uniform01(&state) < knn_probability) {
            uint idx_a = (uint)rand_int_range(&state, 0, (int)(N - 1u));
            uint city_a = (uint)cur_tour[idx_a];
            uint slot = (uint)rand_int_range(&state, 0, (int)(M - 1u));
            ulong neighbor_index = (ulong)city_a * (ulong)M + (ulong)slot;
            uint city_c = (uint)knn[neighbor_index];
            uint idx_c = (uint)chain_positions[city_c];
            uint position_gap = idx_a > idx_c ? idx_a - idx_c : idx_c - idx_a;
            if (position_gap > 1u && position_gap < N - 1u) {
                uint low = idx_a < idx_c ? idx_a : idx_c;
                uint high = idx_a < idx_c ? idx_c : idx_a;
                i = low + 1u;
                j = high;
                selected_knn_move = true;
            }
        }

        if (!selected_knn_move) {
            i = (uint)rand_int_range(&state, 0, (int)(N - 2u));
            uint max_segment = N - 1u - i;
            if (max_segment > N - 3u) {
                max_segment = N - 3u;
            }
            uint seg_len = (uint)rand_int_range(&state, 1, (int)max_segment);
            j = i + seg_len;
        }

        uint prev_i = i == 0u ? N - 1u : i - 1u;
        uint next_j = j + 1u < N ? j + 1u : 0u;
        uint city_a = (uint)cur_tour[prev_i];
        uint city_b = (uint)cur_tour[i];
        uint city_c = (uint)cur_tour[j];
        uint city_d = (uint)cur_tour[next_j];
        int old_edges = dist_euc2d(coords, city_a, city_b) +
                        dist_euc2d(coords, city_c, city_d);
        int new_edges = dist_euc2d(coords, city_a, city_c) +
                        dist_euc2d(coords, city_b, city_d);
        int delta = new_edges - old_edges;

        bool accept = delta <= 0;
        if (!accept && temp > 1e-9f) {
            accept = rand_uniform01(&state) < exp(-(float)delta / temp);
        }
        if (accept) {
            reverse_knn_segment(cur_tour, positions, N, gid, i, j);
            cur_len += (long)delta;
            if (cur_len < best_len) {
                best_len = cur_len;
                for (uint index = 0u; index < N; ++index) {
                    best_tour[index] = cur_tour[index];
                }
            }
        }
    }

    cur_lens[gid] = cur_len;
    best_lens[gid] = best_len;
    rng_states[gid] = state;
}