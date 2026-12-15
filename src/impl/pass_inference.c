#include "pass_inference.h"

#include "../compat/catomic.h"
#include "../def/bit_rack_defs.h"
#include "../def/equity_defs.h"
#include "../def/game_defs.h"
#include "../def/letter_distribution_defs.h"
#include "../def/players_data_defs.h"
#include "../def/rack_defs.h"
#include "../ent/bag.h"
#include "../ent/board.h"
#include "../ent/equity.h"
#include "../ent/game.h"
#include "../ent/klv.h"
#include "../ent/letter_distribution.h"
#include "../ent/player.h"
#include "../ent/rack.h"
#include "../ent/rack_value_table.h"
#include "../util/io_util.h"
#include "../util/string_util.h"
#include "census.h"
#include "census_play_scores.h"
#include <math.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum {
  PASS_INFERENCE_INITIAL_CAPACITY = 4096,
  // The racks a thread claims at a time: each takes under a microsecond.
  PASS_INFERENCE_CLAIM_SIZE = 1024,
  // Scatter nonzero play_scores onto full racks when there are at least this
  // many valued full racks and the lattice fits comfortably in memory.
  PASS_INFERENCE_SCATTER_MIN_RACKS = 65536,
  PASS_INFERENCE_SCATTER_MAX_LATTICE_SIZE = 12000000,
  PASS_INFERENCE_SCATTER_CHUNK = 256,
  PASS_INFERENCE_SCATTER_SINGLE_CLAIM_MAX_SIZE = 3,
};

// One rack the passer could hold. A rack is kept as its rank in the census
// lattice, which orders full racks by their letter counts.
typedef struct PassInferenceRack {
  uint32_t lattice_index;
  Equity value;
  Equity best_equity;
  double prior;
  double mass;
} PassInferenceRack;

struct PassInference {
  CensusLattice *lattice;
  int num_letters;
  // The tiles the observer has not seen, and for each letter the number of
  // ways to draw each count of it from them.
  uint8_t pool[CENSUS_MAX_LETTERS];
  double ways[CENSUS_MAX_LETTERS][RACK_SIZE + 1];
  PassInferenceRack *racks;
  uint32_t number_of_racks;
  uint32_t capacity;
  double total_prior;
  double total_mass;
};

static inline uint32_t pass_rank_term(const uint32_t *rank_terms, int stride,
                                      int ml, int unplaced, int count) {
  return rank_terms[((ml * stride) + unplaced) * stride + count];
}

static void pass_inference_add_rack(PassInference *pass_inference,
                                    uint32_t lattice_index, Equity value,
                                    double prior) {
  if (pass_inference->number_of_racks == pass_inference->capacity) {
    pass_inference->capacity = pass_inference->capacity == 0
                                   ? PASS_INFERENCE_INITIAL_CAPACITY
                                   : pass_inference->capacity * 2;
    pass_inference->racks =
        realloc_or_die(pass_inference->racks,
                       sizeof(PassInferenceRack) * pass_inference->capacity);
  }
  PassInferenceRack *rack =
      &pass_inference->racks[pass_inference->number_of_racks++];
  rack->lattice_index = lattice_index;
  rack->value = value;
  rack->best_equity = 0;
  rack->prior = prior;
  rack->mass = 0.0;
}

typedef struct PassEnumContext {
  PassInference *pass_inference;
  const RackValueTable *rack_value_table;
  const uint32_t *rank_terms;
  const int *pool_after;
  uint32_t full_rack_start;
  int stride;
} PassEnumContext;

// Adds every valued rack that takes `remaining` more tiles from the letters ml
// and after, in ascending lattice-rank order, tracking its RackValueTable
// index and draw prior incrementally so unvalued racks are skipped immediately.
static void pass_inference_add_racks(const PassEnumContext *context, int ml,
                                     int remaining, uint32_t rank_within,
                                     uint32_t rvt_index, double prior) {
  PassInference *pass_inference = context->pass_inference;
  if (remaining == 0) {
    const int32_t stored =
        rack_value_table_read_stored(context->rack_value_table, rvt_index);
    if (stored != RACK_VALUE_TABLE_UNVALUED) {
      pass_inference_add_rack(pass_inference,
                              context->full_rack_start + rank_within,
                              (Equity)stored, prior);
    }
    return;
  }
  if (ml == pass_inference->num_letters ||
      context->pool_after[ml] < remaining) {
    return;
  }
  const int pool_count = pass_inference->pool[ml];
  const int max_count = pool_count < remaining ? pool_count : remaining;
  const int min_count = remaining > context->pool_after[ml + 1]
                            ? remaining - context->pool_after[ml + 1]
                            : 0;
  const bool is_last_letter = ml == pass_inference->num_letters - 1;
  for (int count = min_count; count <= max_count; count++) {
    const uint32_t rvt_offset =
        context->rack_value_table->rank_offsets[ml][remaining][count];
    if (rvt_offset == UINT32_MAX) {
      continue;
    }
    const uint32_t rank_term =
        is_last_letter ? 0
                       : pass_rank_term(context->rank_terms, context->stride,
                                        ml, remaining, count);
    pass_inference_add_racks(context, ml + 1, remaining - count,
                             rank_within + rank_term, rvt_index + rvt_offset,
                             prior * pass_inference->ways[ml][count]);
  }
}

// One thread's share of the work across the build, scatter, and valuation
// phases.
typedef struct PassInferenceWorker {
  PassInference *pass_inference;
  const Game *game;
  const Equity *leave_values;
  Equity *leave_max;
  Equity *play_scores;
  Equity *rack_best;
  const uint32_t *rank_terms;
  uint32_t size_starts[RACK_SIZE + 1];
  uint32_t full_rack_start;
  int rank_term_stride;
  int current_subset_size;
  double temperature;
  double bonus;
  int number_of_workers;
  _Atomic int *next_unit;
  _Atomic uint32_t *next_small;
  _Atomic uint32_t *next_chunk;
  _Atomic uint32_t *next_rack;
} PassInferenceWorker;

static void *pass_inference_build_worker(void *uncasted_worker) {
  const PassInferenceWorker *worker =
      (const PassInferenceWorker *)uncasted_worker;
  census_play_scores_build_claimed(
      worker->game, worker->pass_inference->lattice,
      worker->pass_inference->pool, worker->play_scores,
      worker->number_of_workers > 1 ? worker->pass_inference->num_letters : 1,
      worker->next_unit, CENSUS_ALL_LANES);
  return NULL;
}

typedef struct PassSubsetMaxContext {
  const PassInference *pass_inference;
  const Equity *leave_values;
  const Equity *prev_max;
  Equity *dest_max;
  const uint32_t *rank_terms;
  const int *pool_after;
  int stride;
  uint32_t cur_size_start;
  uint32_t prev_size_start;
  bool is_full_rack;
  int target_size;
  MachineLetter letters[RACK_SIZE];
  uint8_t counts[RACK_SIZE];
  uint8_t unplaced[RACK_SIZE];
  uint32_t orig_terms[RACK_SIZE];
  uint32_t dec_terms[RACK_SIZE];
} PassSubsetMaxContext;

// Computes max_{ml in S} prev_max[S - {ml}] (and leave_values[S] when S is
// not a full rack) in O(number_of_letters) rank-term lookups using the
// running prefix/suffix decomposition.
static void pass_subset_max_leaf(const PassSubsetMaxContext *context,
                                 int number_of_letters, uint32_t rank_within) {
  const uint32_t *rank_terms = context->rank_terms;
  const int stride = context->stride;
  Equity best =
      context->is_full_rack
          ? EQUITY_MIN_VALUE
          : context->leave_values[context->cur_size_start + rank_within];
  uint32_t prefix_minus1 = 0;
  uint32_t suffix_unchanged = rank_within;
  for (int letter_idx = 0; letter_idx < number_of_letters; letter_idx++) {
    suffix_unchanged -= context->orig_terms[letter_idx];
    const uint32_t sub_within =
        prefix_minus1 +
        pass_rank_term(rank_terms, stride, context->letters[letter_idx],
                       context->unplaced[letter_idx] - 1,
                       context->counts[letter_idx] - 1) +
        suffix_unchanged;
    const Equity candidate =
        context->prev_max[context->prev_size_start + sub_within];
    if (candidate > best) {
      best = candidate;
    }
    prefix_minus1 += context->dec_terms[letter_idx];
  }
  if (context->is_full_rack) {
    context->dest_max[rank_within] = best;
  } else {
    context->dest_max[context->cur_size_start + rank_within] = best;
  }
}

static void pass_subset_max_walk(PassSubsetMaxContext *context, int ml,
                                 int remaining, int number_of_letters,
                                 uint32_t rank_within) {
  if (remaining == 0) {
    pass_subset_max_leaf(context, number_of_letters, rank_within);
    return;
  }
  const PassInference *pass_inference = context->pass_inference;
  if (ml == pass_inference->num_letters ||
      context->pool_after[ml] < remaining) {
    return;
  }
  const int pool_count = pass_inference->pool[ml];
  const int max_count = pool_count < remaining ? pool_count : remaining;
  const int min_count = remaining > context->pool_after[ml + 1]
                            ? remaining - context->pool_after[ml + 1]
                            : 0;
  if (min_count == 0) {
    pass_subset_max_walk(context, ml + 1, remaining, number_of_letters,
                         rank_within);
  }
  const int start_count = min_count > 1 ? min_count : 1;
  context->letters[number_of_letters] = (MachineLetter)ml;
  context->unplaced[number_of_letters] = (uint8_t)remaining;
  for (int count = start_count; count <= max_count; count++) {
    const uint32_t orig_term =
        pass_rank_term(context->rank_terms, context->stride, ml, remaining,
                       count);
    const uint32_t dec_term =
        count < remaining ? pass_rank_term(context->rank_terms, context->stride,
                                           ml, remaining - 1, count)
                          : 0;
    context->counts[number_of_letters] = (uint8_t)count;
    context->orig_terms[number_of_letters] = orig_term;
    context->dec_terms[number_of_letters] = dec_term;
    pass_subset_max_walk(context, ml + 1, remaining - count,
                         number_of_letters + 1, rank_within + orig_term);
  }
}

static void *pass_subset_max_worker(void *uncasted_worker) {
  const PassInferenceWorker *worker =
      (const PassInferenceWorker *)uncasted_worker;
  const PassInference *pass_inference = worker->pass_inference;
  const int num_letters = pass_inference->num_letters;
  const int target_size = worker->current_subset_size;
  int pool_after[CENSUS_MAX_LETTERS + 1];
  pool_after[num_letters] = 0;
  for (int ml = num_letters - 1; ml >= 0; ml--) {
    pool_after[ml] = pool_after[ml + 1] + pass_inference->pool[ml];
  }
  PassSubsetMaxContext context = {
      .pass_inference = pass_inference,
      .leave_values = worker->leave_values,
      .prev_max = worker->leave_max,
      .dest_max =
          target_size == (RACK_SIZE) ? worker->rack_best : worker->leave_max,
      .rank_terms = worker->rank_terms,
      .pool_after = pool_after,
      .stride = worker->rank_term_stride,
      .cur_size_start = worker->size_starts[target_size],
      .prev_size_start = worker->size_starts[target_size - 1],
      .is_full_rack = target_size == (RACK_SIZE),
      .target_size = target_size,
  };
  while (true) {
    const int first_ml =
        atomic_fetch_add_explicit(worker->next_unit, 1, memory_order_relaxed);
    if (first_ml >= num_letters) {
      return NULL;
    }
    const int pool_count = pass_inference->pool[first_ml];
    if (pool_count == 0 || pool_after[first_ml] < target_size) {
      continue;
    }
    const int max_count = pool_count < target_size ? pool_count : target_size;
    context.letters[0] = (MachineLetter)first_ml;
    context.unplaced[0] = (uint8_t)target_size;
    for (int count = 1; count <= max_count; count++) {
      const uint32_t orig_term = pass_rank_term(
          context.rank_terms, context.stride, first_ml, target_size, count);
      const uint32_t dec_term =
          count < target_size
              ? pass_rank_term(context.rank_terms, context.stride, first_ml,
                               target_size - 1, count)
              : 0;
      context.counts[0] = (uint8_t)count;
      context.orig_terms[0] = orig_term;
      context.dec_terms[0] = dec_term;
      pass_subset_max_walk(&context, first_ml + 1, target_size - count, 1,
                           orig_term);
    }
  }
}

typedef struct PassScatterContext {
  const uint32_t *rank_terms;
  int rank_term_stride;
  const Equity *leave_values;
  Equity *rack_best;
  int num_letters;
  Equity played_value;
  int keep_size;
  uint32_t keep_start;
  const uint8_t *played_tally;
  const uint8_t *played_before;
  const uint32_t *played_tails;
  const uint8_t *available;
  const uint32_t *suffix_capacity;
} PassScatterContext;

static inline void pass_scatter_leaf(const PassScatterContext *context, int ml,
                                     uint32_t keep_terms, uint32_t rack_terms,
                                     bool shared) {
  const uint32_t *played_tail =
      context->played_tails +
      ((size_t)context->keep_size * (size_t)(context->num_letters + 1));
  const uint32_t full_rack_offset = rack_terms + played_tail[ml];
  const Equity candidate =
      context->played_value +
      context->leave_values[context->keep_start + keep_terms];
  Equity *best = &context->rack_best[full_rack_offset];
  if (shared) {
    catomic_max_int32(best, candidate);
    return;
  }
  const Equity current = *best;
  *best = candidate > current ? candidate : current;
}

static void pass_scatter_keep_plain(const PassScatterContext *context, int ml,
                                    int remaining, uint32_t keep_terms,
                                    uint32_t rack_terms);
static void pass_scatter_keep_shared(const PassScatterContext *context, int ml,
                                     int remaining, uint32_t keep_terms,
                                     uint32_t rack_terms);

static inline void pass_scatter_keep(const PassScatterContext *context, int ml,
                                     int remaining, uint32_t keep_terms,
                                     uint32_t rack_terms, bool shared) {
  const int num_letters = context->num_letters;
  const int kept = context->keep_size - remaining;
  const uint32_t *played_tail =
      context->played_tails + ((size_t)kept * (size_t)(num_letters + 1));
  const int unplaced_after_played = (RACK_SIZE) - kept;
  for (int next = ml;
       next < num_letters && (int)context->suffix_capacity[next] >= remaining;
       next++) {
    int capacity = context->available[next];
    if (capacity == 0) {
      continue;
    }
    if (capacity > remaining) {
      capacity = remaining;
    }
    const uint32_t skipped = played_tail[ml] - played_tail[next];
    const int unplaced = unplaced_after_played - context->played_before[next];
    const int played = context->played_tally[next];
    const int stride = context->rank_term_stride;
    const uint32_t *keep_letter_terms =
        context->rank_terms +
        ((size_t)((next * stride) + remaining) * (size_t)stride);
    const uint32_t *rack_letter_terms =
        context->rank_terms +
        ((size_t)((next * stride) + unplaced) * (size_t)stride) + played;
    for (int count = 1; count <= capacity; count++) {
      const uint32_t next_keep_terms = keep_terms + keep_letter_terms[count];
      const uint32_t next_rack_terms =
          rack_terms + skipped + rack_letter_terms[count];
      if (count == remaining) {
        pass_scatter_leaf(context, next + 1, next_keep_terms, next_rack_terms,
                          shared);
      } else if (shared) {
        pass_scatter_keep_shared(context, next + 1, remaining - count,
                                 next_keep_terms, next_rack_terms);
      } else {
        pass_scatter_keep_plain(context, next + 1, remaining - count,
                                next_keep_terms, next_rack_terms);
      }
    }
  }
}

static void pass_scatter_keep_plain(const PassScatterContext *context, int ml,
                                    int remaining, uint32_t keep_terms,
                                    uint32_t rack_terms) {
  pass_scatter_keep(context, ml, remaining, keep_terms, rack_terms, false);
}

static void pass_scatter_keep_shared(const PassScatterContext *context, int ml,
                                     int remaining, uint32_t keep_terms,
                                     uint32_t rack_terms) {
  pass_scatter_keep(context, ml, remaining, keep_terms, rack_terms, true);
}

static void pass_scatter_chunk(const PassInferenceWorker *worker, bool shared,
                               uint32_t chunk_start, uint32_t chunk_end) {
  const PassInference *pass_inference = worker->pass_inference;
  const CensusLattice *lattice = pass_inference->lattice;
  const int num_letters = pass_inference->num_letters;
  const int stride = worker->rank_term_stride;
  uint8_t played_tally[CENSUS_MAX_LETTERS] = {0};
  uint8_t played_before[CENSUS_MAX_LETTERS] = {0};
  uint32_t played_tails[(RACK_SIZE + 1) * (CENSUS_MAX_LETTERS + 1)] = {0};
  uint8_t available[CENSUS_MAX_LETTERS] = {0};
  uint32_t suffix_capacity[CENSUS_MAX_LETTERS + 1] = {0};
  PassScatterContext context = {
      .rank_terms = worker->rank_terms,
      .rank_term_stride = stride,
      .leave_values = worker->leave_values,
      .rack_best = worker->rack_best,
      .num_letters = num_letters,
      .played_tally = played_tally,
      .played_before = played_before,
      .played_tails = played_tails,
      .available = available,
      .suffix_capacity = suffix_capacity,
  };
  for (uint32_t played_index = chunk_start; played_index < chunk_end;
       played_index++) {
    const Equity played_value = worker->play_scores[played_index];
    if (played_value <= 0) {
      continue;
    }
    census_lattice_unrank(lattice, played_index, played_tally);
    int played_size = 0;
    for (int ml = 0; ml < num_letters; ml++) {
      played_before[ml] = (uint8_t)played_size;
      played_size += played_tally[ml];
    }
    const int keep_size = (RACK_SIZE) - played_size;
    for (int kept = 0; kept <= keep_size; kept++) {
      uint32_t *played_tail =
          played_tails + ((size_t)kept * (size_t)(num_letters + 1));
      played_tail[num_letters] = 0;
      for (int ml = num_letters - 1; ml >= 0; ml--) {
        played_tail[ml] =
            played_tail[ml + 1] +
            pass_rank_term(worker->rank_terms, stride, ml,
                           (RACK_SIZE) - kept - played_before[ml],
                           played_tally[ml]);
      }
    }
    for (int ml = 0; ml < num_letters; ml++) {
      available[ml] = pass_inference->pool[ml] > played_tally[ml]
                          ? (uint8_t)(pass_inference->pool[ml] -
                                      played_tally[ml])
                          : 0;
    }
    suffix_capacity[num_letters] = 0;
    for (int ml = num_letters - 1; ml >= 0; ml--) {
      const uint32_t capped =
          available[ml] < keep_size ? available[ml] : (uint32_t)keep_size;
      suffix_capacity[ml] = suffix_capacity[ml + 1] + capped;
    }
    context.played_value = played_value;
    context.keep_size = keep_size;
    context.keep_start = worker->size_starts[keep_size];
    if (keep_size == 0) {
      pass_scatter_leaf(&context, 0, 0, 0, shared);
    } else if (shared) {
      pass_scatter_keep_shared(&context, 0, keep_size, 0, 0);
    } else {
      pass_scatter_keep_plain(&context, 0, keep_size, 0, 0);
    }
  }
}

static void *pass_inference_scatter_worker(void *uncasted_worker) {
  const PassInferenceWorker *worker =
      (const PassInferenceWorker *)uncasted_worker;
  const CensusLattice *lattice = worker->pass_inference->lattice;
  const uint32_t lattice_size = census_lattice_get_size(lattice);
  const bool shared = worker->number_of_workers > 1;
  const int small_limit =
      PASS_INFERENCE_SCATTER_SINGLE_CLAIM_MAX_SIZE + 1 < (RACK_SIZE)
          ? PASS_INFERENCE_SCATTER_SINGLE_CLAIM_MAX_SIZE + 1
          : (RACK_SIZE);
  const uint32_t small_end = worker->size_starts[small_limit];
  while (true) {
    const uint32_t played_index =
        atomic_fetch_add_explicit(worker->next_small, 1, memory_order_relaxed);
    if (played_index >= small_end) {
      break;
    }
    if (played_index > 0) {
      pass_scatter_chunk(worker, shared, played_index, played_index + 1);
    }
  }
  while (true) {
    const uint32_t chunk_start =
        small_end + atomic_fetch_add_explicit(worker->next_chunk,
                                              PASS_INFERENCE_SCATTER_CHUNK,
                                              memory_order_relaxed);
    if (chunk_start >= lattice_size) {
      return NULL;
    }
    const uint32_t chunk_end =
        lattice_size - chunk_start > PASS_INFERENCE_SCATTER_CHUNK
            ? chunk_start + PASS_INFERENCE_SCATTER_CHUNK
            : lattice_size;
    pass_scatter_chunk(worker, shared, chunk_start, chunk_end);
  }
}

// The static equity of the rack's best play or exchange. The play scores
// start at 0, an exchange of the tiles, so every split of the rack into
// tiles used and tiles kept is worth its play score plus the leave value of
// the tiles kept.
static Equity pass_inference_get_rack_best_equity(
    const PassInferenceWorker *worker, const MachineLetter *letters,
    const uint8_t *counts, int number_of_letters) {
  CensusRackSplitter splitter;
  census_rack_splitter_init(&splitter, worker->pass_inference->lattice, letters,
                            counts, number_of_letters);
  uint32_t played_indexes[CENSUS_MAX_RACK_SPLITS];
  uint32_t kept_indexes[CENSUS_MAX_RACK_SPLITS];
  uint8_t tiles_played[CENSUS_MAX_RACK_SPLITS];
  const int number_of_splits = census_rack_splitter_next(
      &splitter, CENSUS_MAX_RACK_SPLITS, played_indexes, kept_indexes,
      tiles_played, NULL);
  Equity best_equity = EQUITY_MIN_VALUE;
  for (int split_idx = 0; split_idx < number_of_splits; split_idx++) {
    const Equity equity = worker->play_scores[played_indexes[split_idx]] +
                          worker->leave_values[kept_indexes[split_idx]];
    best_equity = equity > best_equity ? equity : best_equity;
  }
  return best_equity;
}

static void pass_inference_value_rack_gather(const PassInferenceWorker *worker,
                                             PassInferenceRack *rack) {
  const PassInference *pass_inference = worker->pass_inference;
  uint8_t tally[CENSUS_MAX_LETTERS];
  census_lattice_unrank(pass_inference->lattice, rack->lattice_index, tally);
  MachineLetter letters[RACK_SIZE];
  uint8_t counts[RACK_SIZE];
  int number_of_letters = 0;
  for (int ml = 0; ml < pass_inference->num_letters; ml++) {
    if (tally[ml] == 0) {
      continue;
    }
    letters[number_of_letters] = (MachineLetter)ml;
    counts[number_of_letters] = tally[ml];
    number_of_letters++;
  }
  rack->best_equity = pass_inference_get_rack_best_equity(
      worker, letters, counts, number_of_letters);
  const double pass_probability =
      1.0 / (1.0 + exp((equity_to_double(rack->best_equity) -
                        equity_to_double(rack->value) - worker->bonus) /
                       worker->temperature));
  rack->mass = rack->prior * pass_probability;
}

static void *pass_inference_rack_gather_worker(void *uncasted_worker) {
  const PassInferenceWorker *worker =
      (const PassInferenceWorker *)uncasted_worker;
  const PassInference *pass_inference = worker->pass_inference;
  const uint32_t number_of_racks = pass_inference->number_of_racks;
  while (true) {
    const uint32_t claim_start = atomic_fetch_add_explicit(
        worker->next_rack, PASS_INFERENCE_CLAIM_SIZE, memory_order_relaxed);
    if (claim_start >= number_of_racks) {
      return NULL;
    }
    const uint32_t claim_end =
        number_of_racks - claim_start < PASS_INFERENCE_CLAIM_SIZE
            ? number_of_racks
            : claim_start + PASS_INFERENCE_CLAIM_SIZE;
    for (uint32_t rack_idx = claim_start; rack_idx < claim_end; rack_idx++) {
      pass_inference_value_rack_gather(worker,
                                       &pass_inference->racks[rack_idx]);
    }
  }
}

static void *
pass_inference_rack_scatter_finalize_worker(void *uncasted_worker) {
  const PassInferenceWorker *worker =
      (const PassInferenceWorker *)uncasted_worker;
  const PassInference *pass_inference = worker->pass_inference;
  const uint32_t number_of_racks = pass_inference->number_of_racks;
  const uint32_t full_rack_start = worker->full_rack_start;
  const Equity *rack_best = worker->rack_best;
  const double bonus = worker->bonus;
  const double temperature = worker->temperature;
  while (true) {
    const uint32_t claim_start = atomic_fetch_add_explicit(
        worker->next_rack, PASS_INFERENCE_CLAIM_SIZE, memory_order_relaxed);
    if (claim_start >= number_of_racks) {
      return NULL;
    }
    const uint32_t claim_end =
        number_of_racks - claim_start < PASS_INFERENCE_CLAIM_SIZE
            ? number_of_racks
            : claim_start + PASS_INFERENCE_CLAIM_SIZE;
    for (uint32_t rack_idx = claim_start; rack_idx < claim_end; rack_idx++) {
      PassInferenceRack *rack = &pass_inference->racks[rack_idx];
      rack->best_equity = rack_best[rack->lattice_index - full_rack_start];
      const double pass_probability =
          1.0 / (1.0 + exp((equity_to_double(rack->best_equity) -
                            equity_to_double(rack->value) - bonus) /
                           temperature));
      rack->mass = rack->prior * pass_probability;
    }
  }
}

// Pushes the error and returns true if the pass cannot be inferred from.
static bool pass_inference_has_invalid_args(const PassInferenceArgs *args,
                                            ErrorStack *error_stack) {
  const Game *game = args->game;
  const LetterDistribution *ld = game_get_ld(game);
  const int num_letters = ld_get_size(ld);
  const RackValueTable *rack_value_table = args->rack_value_table;
  const char *unsupported = NULL;
  if (!(args->temperature > 0.0)) {
    unsupported = "the passer's temperature is not above zero";
  } else if (game_get_variant(game) != GAME_VARIANT_CLASSIC) {
    unsupported = "the game is not a classic game";
  } else if (!game_get_data_is_shared(game, PLAYERS_DATA_TYPE_KWG)) {
    unsupported = "the players have different lexica";
  } else if (num_letters > BIT_RACK_MAX_ALPHABET_SIZE) {
    unsupported = "the letter distribution has too many letters";
  } else if (board_get_tiles_played(game_get_board(game)) == 0) {
    unsupported = "the board is empty";
  } else if (game_get_real_bag_size(game) < (RACK_SIZE)) {
    unsupported = "the bag is too small for the passer to have exchanged";
  }
  if (unsupported != NULL) {
    error_stack_push(
        error_stack, ERROR_STATUS_PASS_INFERENCE_UNSUPPORTED_GAME,
        get_formatted_string("cannot infer a rack from this pass: %s",
                             unsupported));
    return true;
  }
  bool same_distribution = rack_value_table->num_letters == num_letters;
  for (int ml = 0; same_distribution && ml < num_letters; ml++) {
    same_distribution = rack_value_table->letter_counts[ml] ==
                        ld_get_dist(ld, (MachineLetter)ml);
  }
  const int passer_index = game_get_player_on_turn_index(game);
  if (!same_distribution ||
      rack_value_table_get_klv_hash(rack_value_table) !=
          klv_get_hash(player_get_klv(game_get_player(game, passer_index)))) {
    error_stack_push(
        error_stack, ERROR_STATUS_PASS_INFERENCE_TABLE_MISMATCH,
        string_duplicate("cannot infer a rack from this pass: the rack value "
                         "table was made for another letter distribution or "
                         "other leaves than the passer's"));
    return true;
  }
  return false;
}

PassInference *pass_inference_create(const PassInferenceArgs *args,
                                     ErrorStack *error_stack) {
  if (pass_inference_has_invalid_args(args, error_stack)) {
    return NULL;
  }
  const Game *game = args->game;
  const int num_letters = ld_get_size(game_get_ld(game));
  CensusLattice *lattice =
      census_lattice_create(num_letters, RACK_SIZE, error_stack);
  if (lattice == NULL) {
    return NULL;
  }
  PassInference *pass_inference = calloc_or_die(1, sizeof(PassInference));
  pass_inference->lattice = lattice;
  pass_inference->num_letters = num_letters;

  // Build an L1-resident copy of the lattice's rank terms for fast inline
  // indexing during enumeration, subset-max DP, and sparse play-score scatter.
  const int stride = (RACK_SIZE) + 1;
  uint32_t *rank_terms =
      malloc_or_die((size_t)num_letters * (size_t)stride * (size_t)stride *
                    sizeof(uint32_t));
  for (int ml = 0; ml < num_letters; ml++) {
    for (int unplaced = 0; unplaced <= (RACK_SIZE); unplaced++) {
      for (int count = 0; count <= (RACK_SIZE); count++) {
        rank_terms[((ml * stride) + unplaced) * stride + count] =
            census_lattice_rank_term(lattice, (MachineLetter)ml, unplaced,
                                     count);
      }
    }
  }

  // The passer could hold any tiles of the bag and of the rack the game has
  // them holding.
  const int passer_index = game_get_player_on_turn_index(game);
  const Player *passer = game_get_player(game, passer_index);
  const Rack *passer_rack = player_get_rack(passer);
  const Bag *bag = game_get_bag(game);
  int pool_after[CENSUS_MAX_LETTERS + 1];
  pool_after[num_letters] = 0;
  for (int ml = num_letters - 1; ml >= 0; ml--) {
    const int pool_count = bag_get_letter(bag, (MachineLetter)ml) +
                           rack_get_letter(passer_rack, (MachineLetter)ml);
    pass_inference->pool[ml] = (uint8_t)pool_count;
    pool_after[ml] = pool_after[ml + 1] + pool_count;
    double ways = 1.0;
    for (int count = 0; count <= (RACK_SIZE); count++) {
      pass_inference->ways[ml][count] = ways;
      ways = ways * (double)(pool_count - count) / (double)(count + 1);
    }
  }
  const uint32_t full_rack_start = census_lattice_get_full_rack_start(lattice);
  const PassEnumContext enum_context = {
      .pass_inference = pass_inference,
      .rack_value_table = args->rack_value_table,
      .rank_terms = rank_terms,
      .pool_after = pool_after,
      .full_rack_start = full_rack_start,
      .stride = stride,
  };
  pass_inference_add_racks(&enum_context, 0, RACK_SIZE, 0, 0, 1.0);

  const uint32_t lattice_size = census_lattice_get_size(lattice);
  Equity *leave_values = malloc_or_die(sizeof(Equity) * lattice_size);
  census_leaves_from_klv(lattice, player_get_klv(passer), leave_values);
  // Every play score starts at 0, the score of exchanging the tiles: the bag
  // lets the passer exchange any of them.
  Equity *play_scores = calloc_or_die(lattice_size, sizeof(Equity));

  const int number_of_workers = args->num_threads < 1 ? 1 : args->num_threads;
  const bool use_scatter =
      pass_inference->number_of_racks >= PASS_INFERENCE_SCATTER_MIN_RACKS &&
      lattice_size <= PASS_INFERENCE_SCATTER_MAX_LATTICE_SIZE;
  Equity *leave_max = NULL;
  Equity *rack_best = NULL;
  if (use_scatter) {
    leave_max = malloc_or_die(sizeof(Equity) * full_rack_start);
    leave_max[0] = leave_values[0];
    rack_best =
        malloc_or_die(sizeof(Equity) * (lattice_size - full_rack_start));
  }

  _Atomic int next_unit;
  atomic_init(&next_unit, 0);
  _Atomic uint32_t next_small;
  atomic_init(&next_small, 0);
  _Atomic uint32_t next_chunk;
  atomic_init(&next_chunk, 0);
  _Atomic uint32_t next_rack;
  atomic_init(&next_rack, 0);
  PassInferenceWorker *workers =
      malloc_or_die(sizeof(PassInferenceWorker) * (size_t)number_of_workers);
  for (int worker_idx = 0; worker_idx < number_of_workers; worker_idx++) {
    workers[worker_idx] = (PassInferenceWorker){
        .pass_inference = pass_inference,
        .game = game,
        .leave_values = leave_values,
        .leave_max = leave_max,
        .play_scores = play_scores,
        .rack_best = rack_best,
        .rank_terms = rank_terms,
        .full_rack_start = full_rack_start,
        .rank_term_stride = stride,
        .current_subset_size = 0,
        .temperature = args->temperature,
        .bonus = args->bonus,
        .number_of_workers = number_of_workers,
        .next_unit = &next_unit,
        .next_small = &next_small,
        .next_chunk = &next_chunk,
        .next_rack = &next_rack,
    };
    for (int size = 0; size <= (RACK_SIZE); size++) {
      workers[worker_idx].size_starts[size] =
          census_lattice_get_size_start(lattice, size);
    }
  }
  census_run_phase(workers, sizeof(PassInferenceWorker), number_of_workers,
                   pass_inference_build_worker);
  if (use_scatter) {
    for (int subset_size = 1; subset_size <= (RACK_SIZE); subset_size++) {
      atomic_store_explicit(&next_unit, 0, memory_order_relaxed);
      for (int worker_idx = 0; worker_idx < number_of_workers; worker_idx++) {
        workers[worker_idx].current_subset_size = subset_size;
      }
      census_run_phase(workers, sizeof(PassInferenceWorker), number_of_workers,
                       pass_subset_max_worker);
    }
    census_run_phase(workers, sizeof(PassInferenceWorker), number_of_workers,
                     pass_inference_scatter_worker);
    census_run_phase(workers, sizeof(PassInferenceWorker), number_of_workers,
                     pass_inference_rack_scatter_finalize_worker);
  } else {
    census_run_phase(workers, sizeof(PassInferenceWorker), number_of_workers,
                     pass_inference_rack_gather_worker);
  }
  free(workers);
  free(rack_best);
  free(leave_max);
  free(play_scores);
  free(leave_values);
  free(rank_terms);

  // Sum the totals in the racks' canonical order, so they do not depend on
  // the number of threads.
  for (uint32_t rack_idx = 0; rack_idx < pass_inference->number_of_racks;
       rack_idx++) {
    const PassInferenceRack *rack = &pass_inference->racks[rack_idx];
    pass_inference->total_prior += rack->prior;
    pass_inference->total_mass += rack->mass;
  }
  return pass_inference;
}

void pass_inference_destroy(PassInference *pass_inference) {
  if (!pass_inference) {
    return;
  }
  census_lattice_destroy(pass_inference->lattice);
  free(pass_inference->racks);
  free(pass_inference);
}

uint32_t
pass_inference_get_number_of_racks(const PassInference *pass_inference) {
  return pass_inference->number_of_racks;
}

void pass_inference_get_rack(const PassInference *pass_inference,
                             uint32_t rack_idx, Rack *rack) {
  uint8_t tally[CENSUS_MAX_LETTERS];
  census_lattice_unrank(pass_inference->lattice,
                        pass_inference->racks[rack_idx].lattice_index, tally);
  rack_set_dist_size_and_reset(rack, pass_inference->num_letters);
  for (int ml = 0; ml < pass_inference->num_letters; ml++) {
    if (tally[ml] > 0) {
      rack_add_letters(rack, (MachineLetter)ml, tally[ml]);
    }
  }
}

uint32_t pass_inference_find_rack(const PassInference *pass_inference,
                                  const Rack *rack) {
  if (rack_get_dist_size(rack) != pass_inference->num_letters ||
      rack_get_total_letters(rack) != (RACK_SIZE)) {
    return UINT32_MAX;
  }
  uint8_t tally[CENSUS_MAX_LETTERS] = {0};
  for (int ml = 0; ml < pass_inference->num_letters; ml++) {
    const int count = rack_get_letter(rack, (MachineLetter)ml);
    if (count > pass_inference->pool[ml]) {
      return UINT32_MAX;
    }
    tally[ml] = (uint8_t)count;
  }
  const uint32_t lattice_index =
      census_lattice_rank(pass_inference->lattice, tally);
  // The racks are in the order of their lattice indexes.
  uint32_t low = 0;
  uint32_t high = pass_inference->number_of_racks;
  while (low < high) {
    const uint32_t middle = low + ((high - low) / 2);
    if (pass_inference->racks[middle].lattice_index < lattice_index) {
      low = middle + 1;
    } else {
      high = middle;
    }
  }
  if (low < pass_inference->number_of_racks &&
      pass_inference->racks[low].lattice_index == lattice_index) {
    return low;
  }
  return UINT32_MAX;
}

Equity pass_inference_get_value(const PassInference *pass_inference,
                                uint32_t rack_idx) {
  return pass_inference->racks[rack_idx].value;
}

Equity pass_inference_get_best_equity(const PassInference *pass_inference,
                                      uint32_t rack_idx) {
  return pass_inference->racks[rack_idx].best_equity;
}

double pass_inference_get_prior(const PassInference *pass_inference,
                                uint32_t rack_idx) {
  return pass_inference->racks[rack_idx].prior;
}

double pass_inference_get_mass(const PassInference *pass_inference,
                               uint32_t rack_idx) {
  return pass_inference->racks[rack_idx].mass;
}

double pass_inference_get_total_prior(const PassInference *pass_inference) {
  return pass_inference->total_prior;
}

double pass_inference_get_total_mass(const PassInference *pass_inference) {
  return pass_inference->total_mass;
}

double pass_inference_get_probability(const PassInference *pass_inference,
                                      uint32_t rack_idx) {
  return pass_inference->racks[rack_idx].mass / pass_inference->total_mass;
}
