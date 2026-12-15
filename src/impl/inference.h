#ifndef INFERENCE_H
#define INFERENCE_H

#include "../def/inference_defs.h"
#include "../ent/equity.h"
#include "../ent/game.h"
#include "../ent/game_history.h"
#include "../ent/inference_args.h"
#include "../ent/inference_results.h"
#include "../ent/rack.h"
#include "../ent/thread_control.h"
#include "../util/io_util.h"

typedef struct InferenceCtx InferenceCtx;

void inference_ctx_destroy(InferenceCtx *ctx);

void infer(InferenceArgs *args, InferenceCtx **ctx, InferenceResults *results,
           ErrorStack *error_stack);
void infer_without_ctx(InferenceArgs *args, InferenceResults *results,
                       ErrorStack *error_stack);

// Runs a single inference pass over all racks and evaluates the posterior
// probability of truth_leave at each positive temperature in temperatures[0..num_temps-1],
// writing the results to out_probabilities[0..num_temps-1] without building any
// AliasMethod tables.
void infer_evaluate_temperature_grid(InferenceArgs *args, InferenceCtx **ctx,
                                     const Equity *temperatures, int num_temps,
                                     const Rack *truth_leave,
                                     double *out_probabilities,
                                     ErrorStack *error_stack);

#endif