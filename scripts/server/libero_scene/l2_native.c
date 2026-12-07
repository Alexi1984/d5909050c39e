/* Same sorted-candidate loop as l2_distance.py, calling installed MuJoCo CCD.
 * Built only in a new server run output directory; no simulator state stepping.
 */
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <mujoco/mujoco.h>

uint64_t l2_minimum_poses(const mjModel *model, mjData *data,
                        const double *gp, const double *gr,
                        const int32_t *moving, const int32_t *obstacles,
                        int nm, int no, const int64_t *candidates,
                        uint64_t count, const double *bounds,
                        const int32_t *included, int nr, double *best) {
  uint64_t calls = 0;
  for (uint64_t n = 0; n < count; ++n) {
    int64_t index = candidates[n];
    double bound = bounds[index];
    double active_max = -1;
    for (int j = 0; j < nr; ++j)
      if (best[j] >= 0 && best[j] > active_max) active_max = best[j];
    if (active_max < 0 || bound >= active_max) break;
    int o = index % no;
    int m = (index / no) % nm;
    int p = index / ((int64_t) nm * no);
    int eligible[2] = {0, 0};
    double cutoff = 0;
    for (int j = 0; j < nr; ++j) {
      eligible[j] = best[j] >= 0 && bound < best[j] && (j == 0 || included[o]);
      if (eligible[j] && best[j] > cutoff) cutoff = best[j];
    }
    if (!eligible[0] && !eligible[1]) continue;
    int gid = moving[m];
    memcpy(data->geom_xpos + 3 * gid, gp + 3 * ((int64_t) p * nm + m), 3 * sizeof(double));
    memcpy(data->geom_xmat + 9 * gid, gr + 9 * ((int64_t) p * nm + m), 9 * sizeof(double));
    double distance = mj_geomDistance(model, data, gid, obstacles[o], cutoff, NULL);
    for (int j = 0; j < nr; ++j)
      if (eligible[j] && distance < best[j]) best[j] = distance;
    ++calls;
  }
  return calls;
}
