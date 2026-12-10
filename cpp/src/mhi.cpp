// multiview-hand-intent core: triangulation, skeleton prior, One-Euro filter, features, classifier, events.
#include "mhi/mhi.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

namespace {

using Vec3 = std::array<double, 3>;
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kPi = 3.14159265358979323846;

// Parent of each joint in the 21-point layout; the wrist has none.
constexpr int kParent[MHI_JOINTS] = {-1, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 0, 13, 14, 15, 0, 17, 18, 19};

Vec3 sub(const Vec3& a, const Vec3& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
Vec3 add(const Vec3& a, const Vec3& b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
Vec3 scale(const Vec3& a, double s) { return {a[0] * s, a[1] * s, a[2] * s}; }
double dot(const Vec3& a, const Vec3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
double norm(const Vec3& a) { return std::sqrt(dot(a, a)); }
Vec3 cross(const Vec3& a, const Vec3& b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}

struct Camera {
    double fx, fy, cx, cy;
    double R[9];
    double t[3];
};

Camera camera(const double* intr, const double* R, const double* t, int i) {
    Camera c{};
    c.fx = intr[i * 4 + 0];
    c.fy = intr[i * 4 + 1];
    c.cx = intr[i * 4 + 2];
    c.cy = intr[i * 4 + 3];
    for (int k = 0; k < 9; ++k) c.R[k] = R[i * 9 + k];
    for (int k = 0; k < 3; ++k) c.t[k] = t[i * 3 + k];
    return c;
}

// Camera-frame coordinates of a world point.
Vec3 to_cam(const Camera& c, const Vec3& X) {
    return {c.R[0] * X[0] + c.R[1] * X[1] + c.R[2] * X[2] + c.t[0], c.R[3] * X[0] + c.R[4] * X[1] + c.R[5] * X[2] + c.t[1],
            c.R[6] * X[0] + c.R[7] * X[1] + c.R[8] * X[2] + c.t[2]};
}

bool project(const Camera& c, const Vec3& X, double& u, double& v) {
    const Vec3 p = to_cam(c, X);
    if (p[2] <= 1e-6) return false;
    u = c.fx * p[0] / p[2] + c.cx;
    v = c.fy * p[1] / p[2] + c.cy;
    return true;
}

// Camera centre and unit viewing ray through a pixel, in the head frame.
void ray(const Camera& c, double u, double v, Vec3& centre, Vec3& dir) {
    const double x = (u - c.cx) / c.fx, y = (v - c.cy) / c.fy;
    centre = {-(c.R[0] * c.t[0] + c.R[3] * c.t[1] + c.R[6] * c.t[2]), -(c.R[1] * c.t[0] + c.R[4] * c.t[1] + c.R[7] * c.t[2]),
              -(c.R[2] * c.t[0] + c.R[5] * c.t[1] + c.R[8] * c.t[2])};
    dir = {c.R[0] * x + c.R[3] * y + c.R[6], c.R[1] * x + c.R[4] * y + c.R[7], c.R[2] * x + c.R[5] * y + c.R[8]};
    dir = scale(dir, 1 / norm(dir));
}

// A joint seen by one camera only: the point on its viewing ray at bone length L from the parent P, the solution
// nearer to `guess`. Returns false when the ray misses the sphere by more than `slack` metres.
bool ray_sphere(const Vec3& centre, const Vec3& dir, const Vec3& P, double L, const Vec3& guess, double slack, Vec3& X) {
    const Vec3 cp = sub(centre, P);
    const double b = dot(dir, cp), c = dot(cp, cp) - L * L;
    const double disc = b * b - c;
    if (disc < 0) {
        const double s = -b;  // closest approach
        const Vec3 q = add(centre, scale(dir, s));
        if (norm(sub(q, P)) - L > slack || s <= 0) return false;
        X = q;
        return true;
    }
    const double r = std::sqrt(disc);
    const Vec3 a = add(centre, scale(dir, -b - r)), bb = add(centre, scale(dir, -b + r));
    const bool a_ok = -b - r > 0, b_ok = -b + r > 0;
    if (!a_ok && !b_ok) return false;
    if (a_ok && (!b_ok || norm(sub(a, guess)) <= norm(sub(bb, guess)))) X = a;
    else X = bb;
    return true;
}

double reproj_error(const Camera& c, const Vec3& X, double u, double v) {
    double pu, pv;
    if (!project(c, X, pu, pv)) return std::numeric_limits<double>::infinity();
    return std::hypot(pu - u, pv - v);
}

// Smallest-eigenvalue eigenvector of a symmetric 4x4 matrix (cyclic Jacobi).
std::array<double, 4> smallest_eigvec(double A[4][4]) {
    double V[4][4] = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}};
    for (int sweep = 0; sweep < 50; ++sweep) {
        double off = 0;
        for (int p = 0; p < 4; ++p)
            for (int q = p + 1; q < 4; ++q) off += A[p][q] * A[p][q];
        if (off < 1e-24) break;
        for (int p = 0; p < 4; ++p) {
            for (int q = p + 1; q < 4; ++q) {
                if (std::fabs(A[p][q]) < 1e-300) continue;
                const double theta = (A[q][q] - A[p][p]) / (2 * A[p][q]);
                const double tt = (theta >= 0 ? 1.0 : -1.0) / (std::fabs(theta) + std::sqrt(theta * theta + 1));
                const double cs = 1 / std::sqrt(tt * tt + 1), sn = tt * cs;
                for (int k = 0; k < 4; ++k) {
                    const double akp = A[k][p], akq = A[k][q];
                    A[k][p] = cs * akp - sn * akq;
                    A[k][q] = sn * akp + cs * akq;
                }
                for (int k = 0; k < 4; ++k) {
                    const double apk = A[p][k], aqk = A[q][k];
                    A[p][k] = cs * apk - sn * aqk;
                    A[q][k] = sn * apk + cs * aqk;
                }
                for (int k = 0; k < 4; ++k) {
                    const double vkp = V[k][p], vkq = V[k][q];
                    V[k][p] = cs * vkp - sn * vkq;
                    V[k][q] = sn * vkp + cs * vkq;
                }
            }
        }
    }
    int best = 0;
    for (int k = 1; k < 4; ++k)
        if (A[k][k] < A[best][best]) best = k;
    return {V[0][best], V[1][best], V[2][best], V[3][best]};
}

// Weighted linear triangulation (DLT) over the views flagged in `use`.
bool dlt(const std::vector<Camera>& cams, const double* uv, const double* w, const std::vector<int>& use, Vec3& X) {
    double M[4][4] = {};
    int used = 0;
    for (int i : use) {
        const Camera& c = cams[i];
        const double P[3][4] = {{c.fx * c.R[0] + c.cx * c.R[6], c.fx * c.R[1] + c.cx * c.R[7], c.fx * c.R[2] + c.cx * c.R[8],
                                 c.fx * c.t[0] + c.cx * c.t[2]},
                                {c.fy * c.R[3] + c.cy * c.R[6], c.fy * c.R[4] + c.cy * c.R[7], c.fy * c.R[5] + c.cy * c.R[8],
                                 c.fy * c.t[1] + c.cy * c.t[2]},
                                {c.R[6], c.R[7], c.R[8], c.t[2]}};
        const double u = uv[i * 2], v = uv[i * 2 + 1];
        // Normalise rows by the focal length so pixel and metric scales do not dominate.
        double r1[4], r2[4];
        for (int k = 0; k < 4; ++k) {
            r1[k] = (u * P[2][k] - P[0][k]) / c.fx;
            r2[k] = (v * P[2][k] - P[1][k]) / c.fy;
        }
        for (int a = 0; a < 4; ++a)
            for (int b = 0; b < 4; ++b) M[a][b] += w[i] * (r1[a] * r1[b] + r2[a] * r2[b]);
        ++used;
    }
    if (used < 2) return false;
    const auto h = smallest_eigvec(M);
    if (std::fabs(h[3]) < 1e-12) return false;
    X = {h[0] / h[3], h[1] / h[3], h[2] / h[3]};
    for (int i : use)
        if (to_cam(cams[i], X)[2] <= 0) return false;
    return true;
}

// Gauss-Newton on the weighted reprojection error.
void refine(const std::vector<Camera>& cams, const double* uv, const double* w, const std::vector<int>& use, Vec3& X,
            int iters) {
    for (int it = 0; it < iters; ++it) {
        double H[3][3] = {}, g[3] = {};
        for (int i : use) {
            const Camera& c = cams[i];
            const Vec3 p = to_cam(c, X);
            if (p[2] <= 1e-6) return;
            const double iz = 1 / p[2];
            const double ru = c.fx * p[0] * iz + c.cx - uv[i * 2];
            const double rv = c.fy * p[1] * iz + c.cy - uv[i * 2 + 1];
            double Ju[3], Jv[3];
            for (int k = 0; k < 3; ++k) {
                Ju[k] = c.fx * (c.R[0 + k] * iz - p[0] * c.R[6 + k] * iz * iz);
                Jv[k] = c.fy * (c.R[3 + k] * iz - p[1] * c.R[6 + k] * iz * iz);
            }
            for (int a = 0; a < 3; ++a) {
                g[a] += w[i] * (Ju[a] * ru + Jv[a] * rv);
                for (int b = 0; b < 3; ++b) H[a][b] += w[i] * (Ju[a] * Ju[b] + Jv[a] * Jv[b]);
            }
        }
        for (int a = 0; a < 3; ++a) H[a][a] *= 1.0 + 1e-6;
        // Solve H dx = -g (Cramer's rule is fine for 3x3).
        const double det = H[0][0] * (H[1][1] * H[2][2] - H[1][2] * H[2][1]) - H[0][1] * (H[1][0] * H[2][2] - H[1][2] * H[2][0]) +
                           H[0][2] * (H[1][0] * H[2][1] - H[1][1] * H[2][0]);
        if (std::fabs(det) < 1e-18) return;
        double dx[3];
        for (int col = 0; col < 3; ++col) {
            double Mc[3][3];
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b) Mc[a][b] = (b == col) ? -g[a] : H[a][b];
            dx[col] = (Mc[0][0] * (Mc[1][1] * Mc[2][2] - Mc[1][2] * Mc[2][1]) - Mc[0][1] * (Mc[1][0] * Mc[2][2] - Mc[1][2] * Mc[2][0]) +
                       Mc[0][2] * (Mc[1][0] * Mc[2][1] - Mc[1][1] * Mc[2][0])) /
                      det;
        }
        X = {X[0] + dx[0], X[1] + dx[1], X[2] + dx[2]};
        if (std::fabs(dx[0]) + std::fabs(dx[1]) + std::fabs(dx[2]) < 1e-9) return;
    }
}

int triangulate(const std::vector<Camera>& cams, const double* uv, const double* conf, const mhi_params& p, Vec3& X) {
    const int n = static_cast<int>(cams.size());
    std::vector<int> views;
    for (int i = 0; i < n; ++i)
        if (conf[i] >= p.min_conf) views.push_back(i);
    if (views.size() < 2) return 0;
    if (!p.robust) return dlt(cams, uv, conf, views, X) ? static_cast<int>(views.size()) : 0;

    // RANSAC over every pair of views, in a fixed order: the best pair is the one most other views agree with.
    std::vector<int> best_inliers;
    double best_err = std::numeric_limits<double>::infinity();
    for (size_t a = 0; a < views.size(); ++a) {
        for (size_t b = a + 1; b < views.size(); ++b) {
            Vec3 Y;
            const std::vector<int> pair = {views[a], views[b]};
            if (!dlt(cams, uv, conf, pair, Y)) continue;
            std::vector<int> inl;
            double err = 0;
            for (int i : views) {
                const double e = reproj_error(cams[i], Y, uv[i * 2], uv[i * 2 + 1]);
                if (e < p.inlier_px) {
                    inl.push_back(i);
                    err += e;
                }
            }
            if (inl.size() > best_inliers.size() || (inl.size() == best_inliers.size() && err < best_err)) {
                best_inliers = inl;
                best_err = err;
            }
        }
    }
    if (best_inliers.size() < 2) return 0;
    if (!dlt(cams, uv, conf, best_inliers, X)) return 0;
    refine(cams, uv, conf, best_inliers, X, p.refine_iters);
    for (int i : best_inliers)
        if (reproj_error(cams[i], X, uv[i * 2], uv[i * 2 + 1]) > 2 * p.inlier_px) return 0;
    return static_cast<int>(best_inliers.size());
}

// One-Euro filter (Casiez et al. 2012): adaptive low-pass, low lag when the signal moves fast.
struct OneEuro {
    bool init = false;
    double x = 0, dx = 0;
    static double alpha(double cutoff, double dt) {
        const double tau = 1.0 / (2 * kPi * cutoff);
        return 1.0 / (1.0 + tau / dt);
    }
    double step(double v, double dt, double min_cutoff, double beta, double d_cutoff) {
        if (!init || dt <= 0) {
            init = true;
            x = v;
            dx = 0;
            return v;
        }
        const double raw_dx = (v - x) / dt;
        const double ad = alpha(d_cutoff, dt);
        dx = ad * raw_dx + (1 - ad) * dx;
        const double cutoff = min_cutoff + beta * std::fabs(dx);
        const double a = alpha(cutoff, dt);
        x = a * v + (1 - a) * x;
        return x;
    }
};

double median(std::vector<double> v) {
    if (v.empty()) return kNaN;
    std::sort(v.begin(), v.end());
    const size_t m = v.size() / 2;
    return v.size() % 2 ? v[m] : 0.5 * (v[m - 1] + v[m]);
}

Vec3 joint(const double* J, int k) { return {J[k * 3], J[k * 3 + 1], J[k * 3 + 2]}; }

}  // namespace

extern "C" {

void mhi_default_params(mhi_params* p) {
    p->robust = 1;
    p->skeleton = 1;
    p->filter = 1;
    p->inlier_px = 8.0;
    p->min_conf = 0.2;
    p->refine_iters = 5;
    p->calib_frames = 60;
    p->bone_tolerance = 0.12;
    p->bone_reject = 0.5;
    p->max_wrist_jump = 0.08;
    p->max_rel_speed = 1.5;
    p->max_fill_frames = 12;
    p->fill_decay = 0.85;
    p->min_cutoff = 1.5;
    p->beta = 0.6;
    p->d_cutoff = 1.0;
    p->window = 8;
}

int mhi_project(const double* intr, const double* R, const double* t, const double* X, double* uv) {
    const Camera c = camera(intr, R, t, 0);
    return project(c, {X[0], X[1], X[2]}, uv[0], uv[1]) ? 1 : 0;
}

int mhi_triangulate(int n, const double* intr, const double* R, const double* t, const double* uv, const double* conf,
                    const mhi_params* p, double* X) {
    std::vector<Camera> cams;
    for (int i = 0; i < n; ++i) cams.push_back(camera(intr, R, t, i));
    Vec3 Y{};
    const int used = triangulate(cams, uv, conf, *p, Y);
    if (used) {
        X[0] = Y[0];
        X[1] = Y[1];
        X[2] = Y[2];
    }
    return used;
}

void mhi_frame_features(const double* J, const double* P, double dt, const unsigned char* observed, double* out) {
    for (int k = 0; k < MHI_FEATURES; ++k) out[k] = kNaN;
    for (int k = 0; k < MHI_JOINTS * 3; ++k)
        if (std::isnan(J[k])) return;
    const Vec3 wrist = joint(J, 0);
    const double s = norm(sub(joint(J, 9), wrist));  // hand scale: wrist to middle knuckle
    if (s < 1e-4) return;
    const double gap = norm(sub(joint(J, 4), joint(J, 8))) / s;
    const int tips[4] = {8, 12, 16, 20};
    double others = 0, all = 0;
    for (int k = 0; k < 4; ++k) {
        const double d = norm(sub(joint(J, tips[k]), wrist)) / s;
        all += d;
        if (k) others += d;
    }
    const double index_ext = norm(sub(joint(J, 8), wrist)) / s - others / 3;
    const double curl = all / 4;
    Vec3 palm{0, 0, 0};
    const int pj[5] = {0, 5, 9, 13, 17};
    for (int k : pj) palm = add(palm, scale(joint(J, k), 0.2));
    Vec3 normal = cross(sub(joint(J, 5), wrist), sub(joint(J, 17), wrist));
    const double nn = norm(normal);
    if (nn > 0) normal = scale(normal, 1 / nn);

    out[0] = gap;
    out[2] = index_ext;
    out[4] = curl;
    int seen_all = 0, seen_pinch = 0;
    for (int k = 0; k < MHI_JOINTS; ++k) seen_all += observed ? observed[k] : 1;
    for (int k : {3, 4, 7, 8}) seen_pinch += observed ? observed[k] : 1;
    out[8] = seen_pinch / 4.0;
    out[9] = seen_all / static_cast<double>(MHI_JOINTS);
    bool have_prev = P != nullptr && dt > 0;
    if (have_prev)
        for (int k = 0; k < MHI_JOINTS * 3; ++k)
            if (std::isnan(P[k])) have_prev = false;
    if (!have_prev) {
        out[1] = out[3] = out[5] = out[6] = out[7] = 0;
        return;
    }
    const Vec3 pw = joint(P, 0);
    const double ps = norm(sub(joint(P, 9), pw));
    const double pgap = norm(sub(joint(P, 4), joint(P, 8))) / ps;
    double pall = 0;
    for (int k = 0; k < 4; ++k) pall += norm(sub(joint(P, tips[k]), pw)) / ps;
    Vec3 ppalm{0, 0, 0};
    for (int k : pj) ppalm = add(ppalm, scale(joint(P, k), 0.2));
    // Index tip velocity relative to the palm, along the palm normal (a tap), in hand lengths per second.
    const Vec3 tip_rel = sub(joint(J, 8), palm), ptip_rel = sub(joint(P, 8), ppalm);
    const Vec3 vpalm = scale(sub(palm, ppalm), 1 / dt);
    out[1] = (gap - pgap) / dt;
    out[3] = dot(scale(sub(tip_rel, ptip_rel), 1 / dt), normal) / s;
    out[5] = (curl - pall / 4) / dt;
    out[6] = vpalm[0] / s;
    out[7] = norm(vpalm) / s;
}

int mhi_track_session(int n_cams, const double* intr, const double* R, const double* t, const mhi_params* p, int T,
                      const double* ts, const double* uv, const double* conf, double* joints, unsigned char* valid,
                      double* features) {
    if (n_cams < 2 || n_cams > MHI_MAX_CAMS || T <= 0) return 1;
    std::vector<Camera> cams;
    for (int i = 0; i < n_cams; ++i) cams.push_back(camera(intr, R, t, i));

    std::vector<std::vector<double>> lengths(MHI_JOINTS);
    double bone[MHI_JOINTS];
    bool learned = false;
    std::fill(bone, bone + MHI_JOINTS, kNaN);
    int calib_seen = 0;

    std::vector<OneEuro> euro(MHI_JOINTS * 3);
    std::vector<double> prev(MHI_JOINTS * 3, kNaN);  // last output (for the fill and the features)
    std::vector<int> fill_age(MHI_JOINTS, 0);
    std::vector<double> offset_vel(MHI_JOINTS * 3, 0.0);  // velocity of each joint relative to its parent
    std::vector<unsigned char> was_observed(MHI_JOINTS, 0);
    double uvj[MHI_MAX_CAMS * 2], cj[MHI_MAX_CAMS];

    for (int f = 0; f < T; ++f) {
        double* J = joints + static_cast<size_t>(f) * MHI_JOINTS * 3;
        unsigned char* V = valid + static_cast<size_t>(f) * MHI_JOINTS;
        const double dt = f > 0 ? ts[f] - ts[f - 1] : 0.0;

        // 1. Triangulate each joint.
        bool observed[MHI_JOINTS];
        int single[MHI_JOINTS];  // the one camera that saw a joint no other camera saw, or -1
        double single_uv[MHI_JOINTS * 2];
        for (int j = 0; j < MHI_JOINTS; ++j) {
            for (int i = 0; i < n_cams; ++i) {
                const size_t base = (static_cast<size_t>(f) * n_cams + i) * MHI_JOINTS + j;
                uvj[i * 2] = uv[base * 2];
                uvj[i * 2 + 1] = uv[base * 2 + 1];
                cj[i] = conf[base];
            }
            Vec3 X{};
            observed[j] = triangulate(cams, uvj, cj, *p, X) > 0;
            single[j] = -1;
            int seen_by = 0;
            for (int i = 0; i < n_cams; ++i)
                if (cj[i] >= p->min_conf) {
                    ++seen_by;
                    single[j] = i;
                    single_uv[j * 2] = uvj[i * 2];
                    single_uv[j * 2 + 1] = uvj[i * 2 + 1];
                }
            if (seen_by != 1) single[j] = -1;
            for (int k = 0; k < 3; ++k) J[j * 3 + k] = observed[j] ? X[k] : kNaN;
            V[j] = observed[j] ? 1 : 0;
        }

        // 2. Skeleton prior: learn the user's bone lengths, correct implausible joints, carry missing ones.
        if (p->skeleton) {
            if (!learned) {
                bool any = false;
                for (int j = 1; j < MHI_JOINTS; ++j)
                    if (V[j] && V[kParent[j]]) {
                        lengths[j].push_back(norm(sub(joint(J, j), joint(J, kParent[j]))));
                        any = true;
                    }
                if (any && ++calib_seen >= p->calib_frames) {
                    learned = true;
                    for (int j = 1; j < MHI_JOINTS; ++j) bone[j] = median(lengths[j]);
                }
            }
            for (int j = 0; j < MHI_JOINTS; ++j) {
                const int par = kParent[j];
                // Gate: a wrist that jumps, or a joint whose bone is far off the learned length, is a wrong match.
                if (V[j] && par < 0 && !std::isnan(prev[0]) && norm(sub(joint(J, 0), joint(prev.data(), 0))) > p->max_wrist_jump) {
                    V[j] = 0;
                    observed[j] = false;
                }
                if (V[j] && learned && par >= 0 && V[par] && !std::isnan(bone[j])) {
                    const double L = norm(sub(joint(J, j), joint(J, par)));
                    if (std::fabs(L - bone[j]) > p->bone_reject * bone[j]) {
                        V[j] = 0;
                        observed[j] = false;
                    }
                }
                if (V[j]) {
                    fill_age[j] = 0;
                    if (par >= 0 && V[par] && dt > 0 && observed[j] && observed[par] && was_observed[j] && was_observed[par]) {
                        const Vec3 now = sub(joint(J, j), joint(J, par));
                        const Vec3 before = sub(joint(prev.data(), j), joint(prev.data(), par));
                        Vec3 vel = scale(sub(now, before), 1 / dt);
                        const double sp = norm(vel);
                        if (sp > p->max_rel_speed) vel = scale(vel, p->max_rel_speed / sp);
                        for (int k = 0; k < 3; ++k) offset_vel[j * 3 + k] = vel[k];
                    } else if (!observed[j]) {
                        for (int k = 0; k < 3; ++k) offset_vel[j * 3 + k] = 0;
                    }
                    if (learned && par >= 0 && V[par] && !std::isnan(bone[j])) {
                        const Vec3 pp = joint(J, par);
                        Vec3 d = sub(joint(J, j), pp);
                        const double L = norm(d);
                        if (L > 1e-9 && std::fabs(L - bone[j]) > p->bone_tolerance * bone[j]) {
                            const Vec3 c = add(pp, scale(d, bone[j] / L));
                            for (int k = 0; k < 3; ++k) J[j * 3 + k] = c[k];
                        }
                    }
                    continue;
                }
                // Seen by one camera only: put it on that camera's ray at the learned bone length from its parent.
                if (learned && par >= 0 && V[par] && single[j] >= 0 && !std::isnan(bone[j])) {
                    Vec3 centre, dir, X;
                    ray(cams[single[j]], single_uv[j * 2], single_uv[j * 2 + 1], centre, dir);
                    Vec3 guess = joint(J, par);
                    if (!std::isnan(prev[j * 3]) && !std::isnan(prev[par * 3]))
                        guess = add(guess, sub(joint(prev.data(), j), joint(prev.data(), par)));
                    if (ray_sphere(centre, dir, joint(J, par), bone[j], guess, p->bone_tolerance * bone[j], X)) {
                        for (int k = 0; k < 3; ++k) J[j * 3 + k] = X[k];
                        V[j] = 1;
                        observed[j] = true;
                        fill_age[j] = 0;
                        continue;
                    }
                }
                if (std::isnan(prev[j * 3]) || fill_age[j] >= p->max_fill_frames) continue;
                Vec3 c;
                if (par >= 0 && V[par] && !std::isnan(prev[par * 3])) {
                    // Keep the relative pose, still moving the way it was, slowing down while unseen.
                    const double damp = std::pow(p->fill_decay, fill_age[j] + 1);
                    Vec3 off = sub(joint(prev.data(), j), joint(prev.data(), par));
                    for (int k = 0; k < 3; ++k) off[k] += offset_vel[j * 3 + k] * dt * damp;
                    if (learned && !std::isnan(bone[j]) && norm(off) > 1e-9) off = scale(off, bone[j] / norm(off));
                    c = add(joint(J, par), off);
                } else if (par < 0) {
                    c = joint(prev.data(), j);
                } else {
                    continue;
                }
                for (int k = 0; k < 3; ++k) J[j * 3 + k] = c[k];
                V[j] = 1;
                ++fill_age[j];
            }
        }

        // 3. One-Euro filter.
        if (p->filter) {
            for (int j = 0; j < MHI_JOINTS; ++j) {
                for (int k = 0; k < 3; ++k) {
                    OneEuro& e = euro[j * 3 + k];
                    if (!V[j]) {
                        e.init = false;
                        continue;
                    }
                    J[j * 3 + k] = e.step(J[j * 3 + k], dt, p->min_cutoff, p->beta, p->d_cutoff);
                }
            }
        }

        // 4. Features from this frame and the previous output.
        unsigned char seen[MHI_JOINTS];
        for (int j = 0; j < MHI_JOINTS; ++j) seen[j] = was_observed[j] = (observed[j] && V[j]) ? 1 : 0;
        mhi_frame_features(J, f > 0 ? prev.data() : nullptr, dt, seen, features + static_cast<size_t>(f) * MHI_FEATURES);
        std::copy(J, J + MHI_JOINTS * 3, prev.begin());
    }
    return 0;
}

void mhi_mlp_forward(int n_in, int n_hidden, int n_out, const double* x, const double* mean, const double* stdev,
                     const double* W1, const double* b1, const double* W2, const double* b2, double* probs) {
    std::vector<double> z(n_in), h(n_hidden);
    for (int i = 0; i < n_in; ++i) z[i] = (x[i] - mean[i]) / stdev[i];
    for (int k = 0; k < n_hidden; ++k) {
        double a = b1[k];
        for (int i = 0; i < n_in; ++i) a += W1[k * n_in + i] * z[i];
        h[k] = a > 0 ? a : 0;
    }
    double mx = -std::numeric_limits<double>::infinity();
    for (int c = 0; c < n_out; ++c) {
        double a = b2[c];
        for (int k = 0; k < n_hidden; ++k) a += W2[c * n_hidden + k] * h[k];
        probs[c] = a;
        mx = std::max(mx, a);
    }
    double s = 0;
    for (int c = 0; c < n_out; ++c) {
        probs[c] = std::exp(probs[c] - mx);
        s += probs[c];
    }
    for (int c = 0; c < n_out; ++c) probs[c] /= s;
}

int mhi_detect(int T, int C, const double* probs, const mhi_detect_params* d, int max_events, int* events) {
    int n = 0;
    int active = 0, start = -1, run = 0, run_cls = 0;
    std::vector<int> ready(C, 0);  // first frame each class may fire again
    for (int f = 0; f < T; ++f) {
        const double* pr = probs + static_cast<size_t>(f) * C;
        if (active) {
            if (pr[active] < d->off) {
                if (n < max_events) {
                    events[n * 3] = active;
                    events[n * 3 + 1] = start;
                    events[n * 3 + 2] = f;
                    ++n;
                }
                ready[active] = f + d->refractory;
                active = 0;
                run = 0;
            }
            continue;
        }
        int best = 0;
        for (int c = 1; c < C; ++c)
            if (pr[c] > pr[best] && pr[c] >= d->on) best = c;
        if (best == 0 || f < ready[best]) {
            run = 0;
            continue;
        }
        run = (best == run_cls) ? run + 1 : 1;
        run_cls = best;
        if (run >= d->confirm) {
            active = best;
            start = f;
        }
    }
    if (active && n < max_events) {
        events[n * 3] = active;
        events[n * 3 + 1] = start;
        events[n * 3 + 2] = T;
        ++n;
    }
    return n;
}

}  // extern "C"
