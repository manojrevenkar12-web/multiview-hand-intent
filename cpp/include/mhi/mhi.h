/*
 * multiview-hand-intent: the on-device core.
 *
 * A C ABI over a C++17 implementation, so the same library runs under the Python study (ctypes), the C++ tests
 * and the benchmark. Everything is deterministic: no threads, no allocation in the per-frame path after setup,
 * no randomness outside the RANSAC hypothesis order, which is fixed.
 *
 * Coordinates: head frame, metres, x right, y down, z forward (the camera convention, right-handed). Joints follow the 21-point hand layout
 * (0 wrist; 1-4 thumb; 5-8 index; 9-12 middle; 13-16 ring; 17-20 pinky).
 */
#ifndef MHI_H
#define MHI_H

#ifdef __cplusplus
extern "C" {
#endif

#define MHI_JOINTS 21
#define MHI_FEATURES 10
#define MHI_MAX_CAMS 8
#define MHI_MAX_CLASSES 8

typedef struct mhi_params {
    /* stages */
    int robust;              /* 1: RANSAC over view pairs + reprojection refinement; 0: plain DLT over every view */
    int skeleton;            /* 1: bone-length prior and kinematic fill of missing joints */
    int filter;              /* 1: One-Euro filter on every coordinate */
    /* robust triangulation */
    double inlier_px;        /* reprojection threshold for a view to count as an inlier */
    double min_conf;         /* detections below this confidence are ignored */
    int refine_iters;        /* Gauss-Newton iterations on the reprojection error */
    /* skeleton */
    int calib_frames;        /* frames of confident triangulations used to learn the user's bone lengths */
    double bone_tolerance;   /* relative deviation from the learned length before a joint is corrected */
    double bone_reject;      /* relative deviation beyond which a joint is rejected as a wrong match and filled */
    double max_wrist_jump;   /* metres per frame; a wrist that jumps further is rejected */
    double max_rel_speed;    /* m/s cap on the relative velocity the fill carries forward */
    int max_fill_frames;     /* how long a missing joint may be carried by the kinematic fill */
    double fill_decay;       /* per-frame decay of the carried joint's relative velocity (0: hold the last pose) */
    /* One-Euro filter */
    double min_cutoff;       /* Hz */
    double beta;
    double d_cutoff;         /* Hz */
    /* features */
    int window;              /* frames per feature window */
} mhi_params;

typedef struct mhi_detect_params {
    double on;               /* probability to open an event */
    double off;              /* probability to close it */
    int confirm;             /* consecutive frames above `on` before an event fires */
    int refractory;          /* frames after an event closes before the same class may fire again */
} mhi_detect_params;

/* Fill `p` with the defaults documented in configs/platform.yml (the study always passes its own values). */
void mhi_default_params(mhi_params* p);

/* Project one point through a camera. Returns 0 if the point is behind the camera. */
int mhi_project(const double* intr, const double* R, const double* t, const double* X, double* uv);

/* Triangulate one point from n views. uv[n*2], conf[n]; writes X[3]. Returns the number of views used (0 on failure). */
int mhi_triangulate(int n, const double* intr, const double* R, const double* t, const double* uv, const double* conf,
                    const mhi_params* p, double* X);

/*
 * Track a whole session.
 *   n_cams cameras with intrinsics intr[n*4] (fx, fy, cx, cy), rotations R[n*9] (world->camera, row-major), t[n*3].
 *   T frames, timestamps ts[T] in seconds.
 *   uv[T*n*21*2] pixel detections, conf[T*n*21] in [0,1] (0 = not detected).
 * Outputs:
 *   joints[T*21*3], valid[T*21] (1 = estimated), features[T*MHI_FEATURES] (window-summarised in Python).
 * Returns 0 on success.
 */
int mhi_track_session(int n_cams, const double* intr, const double* R, const double* t, const mhi_params* p, int T,
                      const double* ts, const double* uv, const double* conf, double* joints, unsigned char* valid,
                      double* features);

/*
 * Per-frame features from one 3D hand (21x3) and the previous one, dt seconds apart. `observed` (21 flags, or NULL
 * for all observed) says which joints were triangulated this frame rather than carried by the fill: the last two
 * features tell the classifier how much of the hand, and of the pinch, it is actually seeing.
 */
void mhi_frame_features(const double* joints, const double* prev, double dt, const unsigned char* observed, double* out);

/*
 * The on-device classifier: one hidden layer (ReLU) and a softmax, applied to standardised inputs.
 *   x[n_in]; mean/std[n_in]; W1[n_hidden*n_in]; b1[n_hidden]; W2[n_out*n_hidden]; b2[n_out]; probs[n_out].
 */
void mhi_mlp_forward(int n_in, int n_hidden, int n_out, const double* x, const double* mean, const double* stdev,
                     const double* W1, const double* b1, const double* W2, const double* b2, double* probs);

/*
 * Turn per-frame class probabilities (T x C, class 0 = no activity) into events with hysteresis.
 * Writes up to max_events (class, start_frame, end_frame) triples to events[]; returns the count.
 */
int mhi_detect(int T, int C, const double* probs, const mhi_detect_params* d, int max_events, int* events);

#ifdef __cplusplus
}
#endif
#endif
