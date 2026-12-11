#include <iostream>
#include "bearing_fault_hls.h"
#include "hls_test_vectors.h"  // test_windows[N][WINDOW_SIZE], test_rpm[N],
                                // expected_class[N], qat_model_predicted_class[N]
                                // -- the RAW-WINDOW export cell from the
                                // notebook (the original one, not the
                                // feature-based version used for the
                                // dense-only design).

static const char* CLASS_NAMES[N_CLASSES] = {"normal", "inner", "outer", "ball"};

int main() {
    int n_correct_vs_truth = 0;
    int n_correct_vs_qat   = 0;

    for (int t = 0; t < N_TEST_VECTORS; t++) {
        fixed_t window[WINDOW_SIZE];
        for (int i = 0; i < WINDOW_SIZE; i++) {
            fixed_t w;
            w.range(15, 0) = ap_int<16>(test_windows[t][i]).range(15, 0);
            window[i] = w;
        }

        int predicted = bearing_fault_classify(window, test_rpm[t]);

        bool matches_truth = (predicted == expected_class[t]);
        bool matches_qat   = (predicted == qat_model_predicted_class[t]);
        n_correct_vs_truth += matches_truth ? 1 : 0;
        n_correct_vs_qat   += matches_qat ? 1 : 0;

        std::cout << "Vector " << t
                   << " | HLS=" << CLASS_NAMES[predicted]
                   << " | truth=" << CLASS_NAMES[expected_class[t]]
                   << " | QAT model=" << CLASS_NAMES[qat_model_predicted_class[t]]
                   << (matches_qat ? "  [MATCH]" : "  [MISMATCH]")
                   << std::endl;
    }

    std::cout << "\nAccuracy vs ground truth: " << n_correct_vs_truth << "/" << N_TEST_VECTORS << std::endl;
    std::cout << "Accuracy vs QAT model:    " << n_correct_vs_qat   << "/" << N_TEST_VECTORS << std::endl;

    // Note: unlike the dense-only design, a mismatch here can come from
    // either the classifier OR the on-chip feature extraction (FFT/Hilbert/
    // stats) diverging from Python -- if this fails, check intermediate
    // feature values (add temporary debug prints to extract_features(),
    // remove before synthesis) against the Python extract_features() output
    // for the same window before assuming the dense layers are at fault.
    if (n_correct_vs_qat == N_TEST_VECTORS) {
        std::cout << "\nPASS: HLS output bit-matches the QAT model on all test vectors.\n";
        return 0;
    } else {
        std::cout << "\nFAIL: HLS output diverged from the QAT model on "
                   << (N_TEST_VECTORS - n_correct_vs_qat) << " vector(s).\n";
        return 1;
    }
}
