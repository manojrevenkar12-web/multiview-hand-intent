// C++ tests for the core: geometry, robustness, skeleton, filter, classifier and event detection.
#include <cmath>
#include <cstdio>
#include <vector>

#include "mhi/mhi.h"

static int failures = 0;
#define CHECK(cond, msg)                                       \
    do {                                                       \
        if (!(cond)) {                                         \
            std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, msg); \
            ++failures;                                        \
        }                                                      \
    } while (0)

// Four cameras looking at the origin region from different directions (world->camera rotations).
static void rig(std::vector<double>& intr, std::vector<double>& R, std::vector<double>& t) {
    const double yaw[4] = {-0.5, 0.5, -0.25, 0.25};
    const double pitch[4] = {0.3, 0.3, -0.2, -0.2};
    for (int i = 0; i < 4; ++i) {
        intr.insert(intr.end(), {300, 300, 320, 240});
        const double cy = std::cos(yaw[i]), sy = std::sin(yaw[i]), cp = std::cos(pitch[i]), sp = std::sin(pitch[i]);
        // R = Rx(pitch) * Ry(yaw)
        const double Ry[9] = {cy, 0, sy, 0, 1, 0, -sy, 0, cy};
        const double Rx[9] = {1, 0, 0, 0, cp, -sp, 0, sp, cp};
        double M[9];
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) {
                M[a * 3 + b] = 0;
                for (int k = 0; k < 3; ++k) M[a * 3 + b] += Rx[a * 3 + k] * Ry[k * 3 + b];
            }
        R.insert(R.end(), M, M + 9);
        // Camera centres on a short baseline around the head origin: t = -R * C
        const double C[3] = {0.08 * (i % 2 ? 1 : -1), 0.02 * (i < 2 ? 1 : -1), 0.0};
        for (int a = 0; a < 3; ++a) t.push_back(-(M[a * 3] * C[0] + M[a * 3 + 1] * C[1] + M[a * 3 + 2] * C[2]));
    }
}

int main() {
    std::vector<double> intr, R, t;
    rig(intr, R, t);
    mhi_params p;
    mhi_default_params(&p);

    // Exact triangulation from noise-free projections.
    const double X[3] = {0.02, -0.15, 0.4};
    double uv[8], conf[4] = {1, 1, 1, 1};
    int seen = 0;
    for (int i = 0; i < 4; ++i) seen += mhi_project(&intr[i * 4], &R[i * 9], &t[i * 3], X, &uv[i * 2]);
    CHECK(seen == 4, "all cameras see the point");
    double Y[3];
    p.robust = 0;
    CHECK(mhi_triangulate(4, intr.data(), R.data(), t.data(), uv, conf, &p, Y) == 4, "plain DLT uses all views");
    CHECK(std::fabs(Y[0] - X[0]) + std::fabs(Y[1] - X[1]) + std::fabs(Y[2] - X[2]) < 1e-6, "DLT is exact without noise");

    // One gross outlier: plain DLT is pulled away, RANSAC rejects it.
    uv[0] += 60;
    p.robust = 0;
    mhi_triangulate(4, intr.data(), R.data(), t.data(), uv, conf, &p, Y);
    const double err_plain = std::sqrt(std::pow(Y[0] - X[0], 2) + std::pow(Y[1] - X[1], 2) + std::pow(Y[2] - X[2], 2));
    p.robust = 1;
    const int used = mhi_triangulate(4, intr.data(), R.data(), t.data(), uv, conf, &p, Y);
    const double err_robust = std::sqrt(std::pow(Y[0] - X[0], 2) + std::pow(Y[1] - X[1], 2) + std::pow(Y[2] - X[2], 2));
    CHECK(used == 3, "RANSAC drops the outlier view");
    CHECK(err_robust < 1e-6 && err_plain > 1e-3, "robust triangulation ignores a 60 px outlier");

    // Missing views: one view is not enough.
    double conf1[4] = {1, 0, 0, 0};
    CHECK(mhi_triangulate(4, intr.data(), R.data(), t.data(), uv, conf1, &p, Y) == 0, "one view cannot triangulate");

    // Features: a closed pinch has a near-zero gap, an open hand a large one.
    double J[63], P[63], f[MHI_FEATURES];
    for (int j = 0; j < 21; ++j) {
        const int finger = j == 0 ? 0 : (j - 1) / 4 + 1, seg = j == 0 ? 0 : (j - 1) % 4 + 1;
        J[j * 3] = 0.02 * (finger - 3);
        J[j * 3 + 1] = -0.2;
        J[j * 3 + 2] = 0.35 + 0.02 * seg;
    }
    for (int k = 0; k < 63; ++k) P[k] = J[k];
    mhi_frame_features(J, P, 1.0 / 60, nullptr, f);
    const double open_gap = f[0];
    for (int k = 0; k < 3; ++k) J[4 * 3 + k] = J[8 * 3 + k];
    mhi_frame_features(J, P, 1.0 / 60, nullptr, f);
    CHECK(f[0] < 1e-9 && open_gap > 0.1, "pinch gap closes");
    CHECK(f[1] < 0, "gap velocity is negative while closing");

    // Classifier: identity-like weights pick the larger input.
    const double x[2] = {3, 1}, mean[2] = {0, 0}, sd[2] = {1, 1};
    const double W1[4] = {1, 0, 0, 1}, b1[2] = {0, 0}, W2[4] = {1, 0, 0, 1}, b2[2] = {0, 0};
    double probs[2];
    mhi_mlp_forward(2, 2, 2, x, mean, sd, W1, b1, W2, b2, probs);
    CHECK(std::fabs(probs[0] + probs[1] - 1) < 1e-12 && probs[0] > probs[1], "softmax sums to one");

    // Detection: hysteresis, confirmation and refractory period.
    const int T = 40, C = 2;
    std::vector<double> pr(T * C);
    for (int fr = 0; fr < T; ++fr) {
        const double on = (fr >= 5 && fr < 12) || (fr == 20) || (fr >= 25 && fr < 30) ? 0.9 : 0.05;
        pr[fr * C] = 1 - on;
        pr[fr * C + 1] = on;
    }
    mhi_detect_params d{0.6, 0.3, 2, 5};
    int ev[30];
    const int n = mhi_detect(T, C, pr.data(), &d, 10, ev);
    CHECK(n == 2, "a one-frame blip is not an event; two sustained ones are");
    CHECK(n >= 1 && ev[1] == 6 && ev[2] == 12, "first event starts once confirmed and ends below off");

    std::printf(failures ? "%d failure(s)\n" : "all core tests passed\n", failures);
    return failures ? 1 : 0;
}
