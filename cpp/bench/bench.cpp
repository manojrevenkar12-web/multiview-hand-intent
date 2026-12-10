// Per-frame cost of the full tracker (triangulation, skeleton, filter, features) on a synthetic 4-camera session.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "mhi/mhi.h"

int main(int argc, char** argv) {
    const int T = argc > 1 ? std::atoi(argv[1]) : 3000, n = 4;
    std::vector<double> intr, R, t;
    for (int i = 0; i < n; ++i) {
        intr.insert(intr.end(), {300, 300, 320, 240});
        const double a = -0.45 + 0.3 * i, c = std::cos(a), s = std::sin(a);
        const double M[9] = {c, 0, s, 0, 1, 0, -s, 0, c};
        R.insert(R.end(), M, M + 9);
        t.insert(t.end(), {0.03 * (i - 1.5), 0, 0});
    }
    std::vector<double> ts(T), uv(static_cast<size_t>(T) * n * 21 * 2), conf(static_cast<size_t>(T) * n * 21, 1.0);
    for (int f = 0; f < T; ++f) {
        ts[f] = f / 90.0;
        for (int j = 0; j < 21; ++j) {
            const double X[3] = {0.01 * (j % 5) + 0.02 * std::sin(f * 0.05), -0.2 + 0.01 * (j / 5), 0.4 + 0.005 * j};
            for (int i = 0; i < n; ++i) {
                const size_t b = (static_cast<size_t>(f) * n + i) * 21 + j;
                if (!mhi_project(&intr[i * 4], &R[i * 9], &t[i * 3], X, &uv[b * 2])) conf[b] = 0;
                if ((f + j + i) % 37 == 0) uv[b * 2] += 50;  // an outlier now and then
            }
        }
    }
    mhi_params p;
    mhi_default_params(&p);
    std::vector<double> J(static_cast<size_t>(T) * 63), F(static_cast<size_t>(T) * MHI_FEATURES);
    std::vector<unsigned char> V(static_cast<size_t>(T) * 21);
    const auto t0 = std::chrono::steady_clock::now();
    mhi_track_session(n, intr.data(), R.data(), t.data(), &p, T, ts.data(), uv.data(), conf.data(), J.data(), V.data(), F.data());
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / T;
    std::printf("{\"frames\": %d, \"cameras\": %d, \"us_per_frame\": %.1f}\n", T, n, us);
    return 0;
}
