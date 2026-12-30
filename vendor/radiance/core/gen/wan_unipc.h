/* The flow-prediction UniPC BH2 sampler of Wan 2.2 TI2V-5B. Coefficients
 * depend only on the sigma grid and can be shared by all latent elements. */
#pragma once

#include "rad_unipc_math.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace wan {

struct UniPCStep {
    float sigma;
    int32_t timestep;
    // Correct the previous prediction from its saved sample and clean estimates.
    float correct_sample;
    float correct_clean;
    float correct_previous_delta;
    float correct_current_delta;
    // Advance from the corrected sample to the next sigma.
    float predict_sample;
    float predict_clean;
    float predict_delta;

    void coefficients(float* values) const {
        values[rad_unipc::SIGMA] = sigma;
        values[rad_unipc::CORRECT_SAMPLE] = correct_sample;
        values[rad_unipc::CORRECT_CLEAN] = correct_clean;
        values[rad_unipc::CORRECT_PREVIOUS_DELTA] = correct_previous_delta;
        values[rad_unipc::CORRECT_CURRENT_DELTA] = correct_current_delta;
        values[rad_unipc::PREDICT_SAMPLE] = predict_sample;
        values[rad_unipc::PREDICT_CLEAN] = predict_clean;
        values[rad_unipc::PREDICT_DELTA] = predict_delta;
    }
};

inline float flow_log_snr(float sigma) {
    return std::log(1.0f - sigma) - std::log(sigma);
}

inline std::vector<UniPCStep> unipc_plan(int32_t steps, double shift) {
    constexpr int32_t training_steps = 1000;
    if (steps < 1 || steps > training_steps || !std::isfinite(shift) ||
        shift <= 0.0 || shift > 100.0) return {};

    std::vector<UniPCStep> plan(static_cast<std::size_t>(steps));
    std::vector<double> log_snr(plan.size());
    // Wan builds the training grid in float32, then computes the request
    // grid and shift in float64. The model timestep truncates before sigma
    // is rounded back to float32 for sampling. Execute by step index starting
    // at zero, equivalent to set_begin_index(0) in the reference. Integer
    // timesteps can repeat even when the underlying sigma grid is distinct.
    const double first = static_cast<float>(1.0 - 1.0 / training_steps);
    const double stride = -first / steps;
    for (int32_t i = 0; i < steps; ++i) {
        const double base = i * stride + first;
        const double sigma = shift * base / (1.0 + (shift - 1.0) * base);
        plan[i].sigma = static_cast<float>(sigma);
        plan[i].timestep = static_cast<int32_t>(sigma * training_steps);
        if (plan[i].sigma <= 0.0f || plan[i].sigma >= 1.0f ||
            (i > 0 && plan[i].sigma >= plan[i - 1].sigma)) return {};
        const double sf = static_cast<double>(plan[i].sigma);
        log_snr[i] = std::log1p(-sf) - std::log(sf);
        if (!std::isfinite(log_snr[i]) || (i > 0 && log_snr[i] <= log_snr[i - 1]))
            return {};
    }

    for (int32_t i = 0; i < steps; ++i) {
        UniPCStep& step = plan[i];
        const double sigma = static_cast<double>(step.sigma);
        const double lambda = log_snr[i];
        if (i > 0) {
            const double prior = static_cast<double>(plan[i - 1].sigma);
            const double prior_lambda = log_snr[i - 1];
            const double hh = prior_lambda - lambda;
            const double bh = std::expm1(hh);
            const double clean = -(1.0 - sigma) * bh;
            step.correct_sample = static_cast<float>(sigma / prior);
            step.correct_clean = static_cast<float>(clean);
            if (i == 1) {
                step.correct_current_delta = static_cast<float>(clean * 0.5);
            } else {
                // The order-two corrector solves [1 1; rk 1] * rho = b.
                // Evaluate phi2 and (phi2 / hh - 0.5) in float64 with a small-|hh|
                // series to avoid catastrophic cancellation on dense grids.
                const double rk = (log_snr[i - 2] - prior_lambda) / -hh;
                double phi2 = 0.0;
                double phi3 = 0.0;
                if (std::abs(hh) < 1e-4) {
                    phi2 = hh * (0.5 + hh * (1.0 / 6.0 + hh * (1.0 / 24.0 + hh / 120.0)));
                    phi3 = hh * (1.0 / 6.0 + hh * (1.0 / 24.0 + hh * (1.0 / 120.0 + hh / 720.0)));
                } else {
                    phi2 = bh / hh - 1.0;
                    phi3 = phi2 / hh - 0.5;
                }
                const double b0 = phi2 / bh;
                const double b1 = 2.0 * phi3 / bh;
                const double rho_prior = (b0 - b1) / (1.0 - rk);
                step.correct_previous_delta = static_cast<float>(clean * rho_prior / rk);
                step.correct_current_delta = static_cast<float>(clean * (b0 - rho_prior));
            }
        }

        if (i == steps - 1) {
            // At terminal sigma zero Wan drops to first order and returns x0.
            step.predict_clean = 1.0f;
        } else {
            const double next = static_cast<double>(plan[i + 1].sigma);
            const double hh = lambda - log_snr[i + 1];
            const double clean = -(1.0 - next) * std::expm1(hh);
            step.predict_sample = static_cast<float>(next / sigma);
            step.predict_clean = static_cast<float>(clean);
            if (i > 0) {
                const double rk = (log_snr[i - 1] - lambda) / -hh;
                step.predict_delta = static_cast<float>(clean * 0.5 / rk);
            }
        }
    }
    return plan;
}

struct UniPCState {
    float last_sample = 0;    // The sample after correction, before prediction.
    float last_clean = 0;
    float older_clean = 0;
};

// Scalar reference for the elementwise latent update. The state is private
// to a latent element and starts at zero for each new request.
inline float unipc_update(const UniPCStep& step, UniPCState& state, float sample,
                          float velocity) {
    float coefficients[rad_unipc::COUNT];
    step.coefficients(coefficients);
    return rad_unipc::advance(coefficients, sample, velocity, state.last_sample, state.last_clean,
                              state.older_clean);
}

}  // namespace wan
