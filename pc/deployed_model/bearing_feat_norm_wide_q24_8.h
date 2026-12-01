

namespace bearing_feat_norm_detail {

constexpr int64_t FEAT_STAT_SANITY_BOUND_RAW = 2000000LL * 256;

constexpr int64_t raw_mean[16] = {
  70, 70, 1368, 14, 802, 1385, 374, 2125, 48437, 36267, 23636, 28261, 21476, 8780, 672864, 62178686
};
constexpr int64_t raw_std[16] = {
  52, 52, 1786, 35, 729, 519, 60, 1128, 70971, 37286, 24882, 38616, 21992, 7081, 139615, 77260123
};

constexpr bool all_in_bounds(const int64_t (&arr)[16], int64_t bound) {
    bool ok = true;
    for (int i = 0; i < 16; i++) {

        ok = ok & (arr[i] > -bound) & (arr[i] < bound);
    }
    return ok;
}

static_assert(all_in_bounds(raw_mean, FEAT_STAT_SANITY_BOUND_RAW),
              "feat_mean_wide_q248: a stat exceeds the sanity bound (~2e6) -- "
              "check for a scaling error (missing /256, wrong export cell, etc.) "
              "before assuming the model retrained cleanly");
static_assert(all_in_bounds(raw_std, FEAT_STAT_SANITY_BOUND_RAW),
              "feat_std_wide_q248: a stat exceeds the sanity bound (~2e6) -- "
              "check for a scaling error (missing /256, wrong export cell, etc.) "
              "before assuming the model retrained cleanly");

}

static const ap_int<32> feat_mean_wide_q248[16] = {
  70, 70, 1368, 14, 802, 1385, 374, 2125, 48437, 36267, 23636, 28261, 21476, 8780, 672864, 62178686
};

static const ap_int<32> feat_std_wide_q248[16] = {
  52, 52, 1786, 35, 729, 519, 60, 1128, 70971, 37286, 24882, 38616, 21992, 7081, 139615, 77260123
};
