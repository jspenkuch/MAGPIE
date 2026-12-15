#include "rack_info_table_maker.h"

#include "../compat/cpthread.h"
#include "../compat/cpthread_defs.h"
#include "../def/bit_rack_defs.h"
#include "../def/board_defs.h"
#include "../def/equity_defs.h"
#include "../def/klv_defs.h"
#include "../def/kwg_defs.h"
#include "../def/letter_distribution_defs.h"
#include "../def/rack_defs.h"
#include "../def/wmp_defs.h"
#include "../ent/bit_rack.h"
#include "../ent/equity.h"
#include "../ent/klv.h"
#include "../ent/kwg.h"
#include "../ent/letter_distribution.h"
#include "../ent/rack_info_table.h"
#include "../ent/wmp.h"
#include "../util/io_util.h"
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

// Minimum number of hash buckets and builder tuning constants
enum {
  RIT_MIN_BUCKETS = 16,
  RIT_PHASE1_CHUNK_SIZE = 256,
  RIT_SUBRACK_WMP_NP_EXISTS_BIT = 1U,
};

static inline uint32_t next_power_of_2(uint32_t n) {
  if (n == 0) {
    return 1;
  }
  n--;
  n |= n >> 1;
  n |= n >> 2;
  n |= n >> 4;
  n |= n >> 8;
  n |= n >> 16;
  return n + 1;
}

static inline int rit_maker_ctz32(uint32_t x) {
#if defined(__has_builtin) && __has_builtin(__builtin_ctz)
  return __builtin_ctz(x);
#else
  int bit_idx = 0;
  while ((x & 1U) == 0U) {
    x >>= 1;
    bit_idx++;
  }
  return bit_idx;
#endif
}

static inline uint32_t rit_cap_mask(int cap) {
  if (cap <= 1) {
    return 0U;
  }
  if (cap >= BIT_RACK_MAX_ALPHABET_SIZE) {
    return ~1U;
  }
  return ((1U << cap) - 1U) & ~1U;
}

// ============================================================================
// Rack enumeration
// ============================================================================

static void count_racks_recursive(const LetterDistribution *ld, int ld_size,
                                  int ml, int remaining, uint32_t *count) {
  if (remaining == 0) {
    (*count)++;
    return;
  }
  if (ml >= ld_size) {
    return;
  }
  int max_this = ld_get_dist(ld, ml);
  if (max_this > remaining) {
    max_this = remaining;
  }
  for (int num = 0; num <= max_this; num++) {
    count_racks_recursive(ld, ld_size, ml + 1, remaining - num, count);
  }
}

static uint32_t count_all_racks(const LetterDistribution *ld) {
  uint32_t count = 0;
  count_racks_recursive(ld, ld_get_size(ld), 0, RACK_SIZE, &count);
  return count;
}

int64_t rack_info_table_file_bytes(const LetterDistribution *ld) {
  const uint32_t total_racks = count_all_racks(ld);
  uint32_t num_buckets =
      total_racks > 0 ? next_power_of_2(total_racks) : RIT_MIN_BUCKETS;
  if (num_buckets < RIT_MIN_BUCKETS) {
    num_buckets = RIT_MIN_BUCKETS;
  }
  // The header (4 bytes of version and sizes, then the bucket and entry
  // counts), the bucket starts, the entries and the inputs trailer, as the
  // table is written.
  return 12 + ((int64_t)num_buckets + 1) * (int64_t)sizeof(uint32_t) +
         (int64_t)total_racks * (int64_t)sizeof(RackInfoTableEntry) +
         (int64_t)RIT_INPUTS_UINT32S * (int64_t)sizeof(uint32_t);
}

static void enumerate_racks_recursive(const LetterDistribution *ld, int ld_size,
                                      int ml, int remaining, BitRack *current,
                                      BitRack *out_racks, uint32_t *index) {
  if (remaining == 0) {
    out_racks[*index] = *current;
    (*index)++;
    return;
  }
  if (ml >= ld_size) {
    return;
  }
  int max_this = ld_get_dist(ld, ml);
  if (max_this > remaining) {
    max_this = remaining;
  }
  for (int num = 0; num <= max_this; num++) {
    enumerate_racks_recursive(ld, ld_size, ml + 1, remaining - num, current,
                              out_racks, index);
    if (num < max_this) {
      bit_rack_add_letter(current, ml);
    }
  }
  for (int num = 0; num < max_this; num++) {
    bit_rack_take_letter(current, ml);
  }
}

static inline bool rit_bit_rack_is_empty(const BitRack *bit_rack) {
  return (bit_rack_get_low_64(bit_rack) | bit_rack_get_high_64(bit_rack)) ==
         0ULL;
}

static inline uint32_t rit_open_addr_capacity(uint32_t num_entries) {
  // Maintain <= 75% load factor with at least one guaranteed empty slot.
  uint32_t capacity = next_power_of_2(num_entries + num_entries / 3U + 1U);
  if (capacity < RIT_MIN_BUCKETS) {
    capacity = RIT_MIN_BUCKETS;
  }
  return capacity;
}

static Equity klv_get_bit_rack_leave_value(const KLV *klv,
                                           const BitRack *bit_rack,
                                           int ld_size) {
  uint32_t node_index = kwg_get_dawg_root_node_index(klv_get_kwg(klv));
  uint32_t word_index = 0;
  uint64_t low = bit_rack_get_low_64(bit_rack);
  uint64_t high = bit_rack_get_high_64(bit_rack);
  const int low_limit = ld_size < 16 ? ld_size : 16;
  for (int ml = 0; low != 0ULL && ml < low_limit; ml++) {
    const int count = (int)(low & 0xFU);
    low >>= BIT_RACK_BITS_PER_LETTER;
    for (int tile_idx = 0; tile_idx < count; tile_idx++) {
      uint32_t sibling_word_index;
      node_index = increment_node_to_ml(klv, node_index, word_index,
                                        &sibling_word_index, (MachineLetter)ml);
      word_index = sibling_word_index;
      uint32_t child_word_index;
      node_index = follow_arc(klv, node_index, word_index, &child_word_index);
      word_index = child_word_index;
      if (word_index == KLV_UNFOUND_INDEX) {
        return 0;
      }
    }
  }
  for (int ml = 16; high != 0ULL && ml < ld_size; ml++) {
    const int count = (int)(high & 0xFU);
    high >>= BIT_RACK_BITS_PER_LETTER;
    for (int tile_idx = 0; tile_idx < count; tile_idx++) {
      uint32_t sibling_word_index;
      node_index = increment_node_to_ml(klv, node_index, word_index,
                                        &sibling_word_index, (MachineLetter)ml);
      word_index = sibling_word_index;
      uint32_t child_word_index;
      node_index = follow_arc(klv, node_index, word_index, &child_word_index);
      word_index = child_word_index;
      if (word_index == KLV_UNFOUND_INDEX) {
        return 0;
      }
    }
  }
  if (word_index == KLV_UNFOUND_INDEX) {
    return 0;
  }
  return klv_get_indexed_leave_value(klv, word_index - 1U);
}

// ============================================================================
// Precomputed per-subrack cache (sizes 1..RACK_SIZE-1) and fast pt_mask
//
// Each canonical subrack of size 1..RACK_SIZE-1 is shared across hundreds to
// thousands of full racks. Precomputing (np_exists, pt_mask, leave_value) once
// per unique subrack in a single-indirection open-addressing flat hash table
// eliminates both redundant WMP probes and redundant KLV DAWG walks during
// per-rack entry computation.
// ============================================================================

typedef struct SubrackWmpSlot {
  BitRack subrack;
  // Bit 0: nonplaythrough word exists for this subrack (played_size).
  // Bits 1..cap-1: playthrough mask for word_length = played_size + 1
  // (0 when played_size < playthrough_min_played_size or wmp == NULL).
  uint32_t info;
  // KLV leave value for this subrack (fits in the 4-byte alignment padding).
  Equity leave_value;
} SubrackWmpSlot;

typedef struct SubrackWmpTable {
  SubrackWmpSlot *slots;
  uint32_t capacity;
  uint32_t mask;
} SubrackWmpTable;

// Compute the bitmask of concrete letters ml in [1, cap - 1] such that
// (bit_rack + ml) anagrams to a valid word of length word_length.
static uint32_t compute_subrack_pt_mask(const WMP *wmp, const BitRack *bit_rack,
                                        int word_length, int cap) {
  if (word_length < MINIMUM_WORD_LENGTH || word_length > BOARD_DIM ||
      cap <= 1) {
    return 0U;
  }
  const uint32_t cap_mask = rit_cap_mask(cap);
  const int num_blanks = bit_rack_get_letter(bit_rack, BLANK_MACHINE_LETTER);
  if (num_blanks == 0) {
    // 0 blanks: (bit_rack + ml) exists iff (bit_rack + BLANK) is in
    // blank_map_entries with bit ml set in blank_letters.
    BitRack query = *bit_rack;
    bit_rack_add_letter(&query, BLANK_MACHINE_LETTER);
    const WMPEntry *blank_entry = wmp_get_word_entry(wmp, &query, word_length);
    if (blank_entry == NULL) {
      return 0U;
    }
    return blank_entry->blank_letters & cap_mask;
  }
  if (num_blanks == 1) {
    // 1 blank: gate with a single 2-blank lookup (bit_rack + BLANK). Note
    // that double_blank_map_entries stores only first_blank_letters
    // (ml1 <= ml2), NOT all completing letters. For each ml1 in
    // first_blank_letters (< cap), look up (bit_rack + ml1) in
    // blank_map_entries and union {ml1} | second_blanks.
    BitRack query = *bit_rack;
    bit_rack_add_letter(&query, BLANK_MACHINE_LETTER);
    const WMPEntry *dbl_entry = wmp_get_word_entry(wmp, &query, word_length);
    if (dbl_entry == NULL) {
      return 0U;
    }
    uint32_t first_blanks = dbl_entry->first_blank_letters & cap_mask;
    uint32_t result = first_blanks;
    const WMPForLength *wfl = &wmp->wfls[word_length];
    while (first_blanks != 0U && (result & cap_mask) != cap_mask) {
      const MachineLetter ml1 = (MachineLetter)rit_maker_ctz32(first_blanks);
      first_blanks &= first_blanks - 1U;
      BitRack one_blank_query = *bit_rack;
      bit_rack_add_letter(&one_blank_query, ml1);
      const WMPEntry *blank_entry =
          wfl_get_present_blank_entry(wfl, &one_blank_query);
      if (blank_entry != NULL) {
        result |= blank_entry->blank_letters;
      }
    }
    return result & cap_mask;
  }
  if (num_blanks == 2) {
    uint32_t bitmask = 0U;
    for (int ml_candidate = 1; ml_candidate < cap; ml_candidate++) {
      BitRack query = *bit_rack;
      bit_rack_add_letter(&query, (MachineLetter)ml_candidate);
      if (wmp_get_word_entry(wmp, &query, word_length) != NULL) {
        bitmask |= (1U << ml_candidate);
      }
    }
    return bitmask;
  }
  return 0U;
}

static SubrackWmpTable *
subrack_wmp_table_create_skeleton(const LetterDistribution *ld,
                                  int subrack_size) {
  SubrackWmpTable *table =
      (SubrackWmpTable *)calloc_or_die(1, sizeof(SubrackWmpTable));
  uint32_t total = 0;
  count_racks_recursive(ld, ld_get_size(ld), 0, subrack_size, &total);
  const uint32_t capacity = rit_open_addr_capacity(total);
  table->capacity = capacity;
  table->mask = capacity - 1U;
  table->slots =
      (SubrackWmpSlot *)calloc_or_die((size_t)capacity, sizeof(SubrackWmpSlot));
  if (total == 0) {
    return table;
  }

  BitRack *all_subracks = malloc_or_die((size_t)total * sizeof(BitRack));
  BitRack current = bit_rack_create_empty();
  uint32_t fill_index = 0;
  enumerate_racks_recursive(ld, ld_get_size(ld), 0, subrack_size, &current,
                            all_subracks, &fill_index);

  const uint32_t mask = table->mask;
  for (uint32_t subrack_idx = 0; subrack_idx < total; subrack_idx++) {
    uint32_t slot_idx =
        (uint32_t)(bit_rack_mix_to_64(&all_subracks[subrack_idx]) & mask);
    while (!rit_bit_rack_is_empty(&table->slots[slot_idx].subrack)) {
      slot_idx = (slot_idx + 1U) & mask;
    }
    table->slots[slot_idx].subrack = all_subracks[subrack_idx];
  }

  free(all_subracks);
  return table;
}

static void subrack_wmp_table_destroy(SubrackWmpTable *table) {
  if (table == NULL) {
    return;
  }
  free(table->slots);
  free(table);
}

static inline const SubrackWmpSlot *
subrack_wmp_table_lookup(const SubrackWmpTable *table, const BitRack *subrack) {
  const uint32_t mask = table->mask;
  uint32_t slot_idx = (uint32_t)(bit_rack_mix_to_64(subrack) & mask);
  while (true) {
    const SubrackWmpSlot *slot = &table->slots[slot_idx];
    if (bit_rack_equals(&slot->subrack, subrack)) {
      return slot;
    }
    if (rit_bit_rack_is_empty(&slot->subrack)) {
      return NULL;
    }
    slot_idx = (slot_idx + 1U) & mask;
  }
}

typedef struct {
  SubrackWmpTable *const *tables;
  const KLV *klv;
  const WMP *wmp;
  int ld_size;
  int cap;
  uint8_t playthrough_min_played_size;
  int thread_idx;
  int num_threads;
} SubrackWmpPopulateArg;

static void *populate_subrack_wmp_tables_thread(void *arg) {
  const SubrackWmpPopulateArg *pop_arg = (const SubrackWmpPopulateArg *)arg;
  const uint32_t num_threads = (uint32_t)pop_arg->num_threads;
  const uint32_t tid = (uint32_t)pop_arg->thread_idx;
  for (int subrack_size = 1; subrack_size < RACK_SIZE; subrack_size++) {
    const SubrackWmpTable *table = pop_arg->tables[subrack_size];
    if (table == NULL || table->capacity == 0) {
      continue;
    }
    const uint32_t total = table->capacity;
    const uint32_t chunk = total / num_threads;
    const uint32_t remainder = total % num_threads;
    const uint32_t start = tid * chunk + (tid < remainder ? tid : remainder);
    const uint32_t end = start + chunk + (tid < remainder ? 1U : 0U);

    const bool check_np = pop_arg->wmp != NULL &&
                          subrack_size >= MINIMUM_WORD_LENGTH &&
                          subrack_size <= BOARD_DIM;
    const int word_length = subrack_size + 1;
    const bool check_pt =
        pop_arg->wmp != NULL &&
        subrack_size >= (int)pop_arg->playthrough_min_played_size &&
        word_length >= MINIMUM_WORD_LENGTH && word_length <= BOARD_DIM;

    for (uint32_t slot_idx = start; slot_idx < end; slot_idx++) {
      SubrackWmpSlot *slot = &table->slots[slot_idx];
      if (rit_bit_rack_is_empty(&slot->subrack)) {
        continue;
      }
      slot->leave_value = klv_get_bit_rack_leave_value(
          pop_arg->klv, &slot->subrack, pop_arg->ld_size);
      uint32_t info = 0U;
      if (check_np && wmp_get_word_entry(pop_arg->wmp, &slot->subrack,
                                         subrack_size) != NULL) {
        info |= RIT_SUBRACK_WMP_NP_EXISTS_BIT;
      }
      if (check_pt) {
        info |= compute_subrack_pt_mask(pop_arg->wmp, &slot->subrack,
                                        word_length, pop_arg->cap);
      }
      slot->info = info;
    }
  }
  return NULL;
}

static void build_subrack_wmp_tables(SubrackWmpTable *tables[RACK_SIZE],
                                     const KLV *klv, const WMP *wmp,
                                     const LetterDistribution *ld,
                                     uint8_t playthrough_min_played_size,
                                     int num_threads) {
  tables[0] = NULL;
  for (int subrack_size = 1; subrack_size < RACK_SIZE; subrack_size++) {
    tables[subrack_size] = subrack_wmp_table_create_skeleton(ld, subrack_size);
  }
  const int ld_size = ld_get_size(ld);
  const int cap = ld_size < BIT_RACK_MAX_ALPHABET_SIZE
                      ? ld_size
                      : BIT_RACK_MAX_ALPHABET_SIZE;

  if (num_threads <= 1) {
    SubrackWmpPopulateArg arg = {
        .tables = tables,
        .klv = klv,
        .wmp = wmp,
        .ld_size = ld_size,
        .cap = cap,
        .playthrough_min_played_size = playthrough_min_played_size,
        .thread_idx = 0,
        .num_threads = 1,
    };
    populate_subrack_wmp_tables_thread(&arg);
  } else {
    cpthread_t *threads =
        malloc_or_die((size_t)num_threads * sizeof(cpthread_t));
    SubrackWmpPopulateArg *args =
        malloc_or_die((size_t)num_threads * sizeof(SubrackWmpPopulateArg));
    for (int thread_idx = 0; thread_idx < num_threads; thread_idx++) {
      args[thread_idx] = (SubrackWmpPopulateArg){
          .tables = tables,
          .klv = klv,
          .wmp = wmp,
          .ld_size = ld_size,
          .cap = cap,
          .playthrough_min_played_size = playthrough_min_played_size,
          .thread_idx = thread_idx,
          .num_threads = num_threads,
      };
      cpthread_create(&threads[thread_idx], populate_subrack_wmp_tables_thread,
                      &args[thread_idx]);
    }
    for (int thread_idx = 0; thread_idx < num_threads; thread_idx++) {
      cpthread_join(threads[thread_idx]);
    }
    free(threads);
    free(args);
  }
}

// ============================================================================
// Multi-playthrough bitvec Phase 1 temp tables (tp=6, tp=7)
//
// For each tp value N in {6, 7} we want, per blankless 7-tile rack R, a
// length-indexed bitvec where bit L in slot k is set iff there exists a word
// M of length (N + 1 + k) such that some N-tile subrack S of R satisfies
// S ⊆ M and L ∈ (M - S).
//
// Phase 1 runs before Step 6: build blankless TempSubrackTables for N = 6, 7
// and walk the WMP's blankless word_map_entries in parallel across
// num_threads, ORing (M - S)'s letter mask into
// TempSubrackTable[N][S].result[W - (N + 1)] atomically.
//
// Then Step 6 pulls read-only from TempSubrackTable[1] (tp=7, 1 lookup for R)
// and TempSubrackTable[0] (tp=6, <= 7 lookups for R - {ml}) directly inside
// compute_entry_for_rack while `entry` is hot in L1 cache.
// ============================================================================

typedef struct TempSubrackEntry {
  BitRack subrack;
  // Per-length bitvec slots, sized for the largest tp range (tp=6). For
  // tp=7 the unused tail slots stay at 0.
  _Atomic uint32_t result[RIT_MULTI_PT_TP6_NUM_WORD_LENGTHS];
} TempSubrackEntry;

typedef struct TempSubrackTable {
  TempSubrackEntry *slots;
  uint32_t capacity;
  uint32_t mask;
} TempSubrackTable;

// Build an open-addressing flat hash table of every blankless canonical
// N-tile multiset allowed by the LD. Each occupied slot has a zero-initialised
// `result[NUM_LENGTHS]` ready for the per-word atomic OR pass.
static TempSubrackTable *temp_subrack_table_create(const LetterDistribution *ld,
                                                   int subrack_size) {
  TempSubrackTable *table =
      (TempSubrackTable *)calloc_or_die(1, sizeof(TempSubrackTable));
  uint32_t total = 0;
  count_racks_recursive(ld, ld_get_size(ld), 1, subrack_size, &total);
  const uint32_t capacity = rit_open_addr_capacity(total);
  table->capacity = capacity;
  table->mask = capacity - 1U;
  table->slots = (TempSubrackEntry *)calloc_or_die((size_t)capacity,
                                                   sizeof(TempSubrackEntry));
  if (total == 0) {
    return table;
  }

  BitRack *all_subracks = malloc_or_die((size_t)total * sizeof(BitRack));
  BitRack current = bit_rack_create_empty();
  uint32_t fill_index = 0;
  enumerate_racks_recursive(ld, ld_get_size(ld), 1, subrack_size, &current,
                            all_subracks, &fill_index);

  const uint32_t mask = table->mask;
  for (uint32_t subrack_idx = 0; subrack_idx < total; subrack_idx++) {
    uint32_t slot_idx =
        (uint32_t)(bit_rack_mix_to_64(&all_subracks[subrack_idx]) & mask);
    while (!rit_bit_rack_is_empty(&table->slots[slot_idx].subrack)) {
      slot_idx = (slot_idx + 1U) & mask;
    }
    TempSubrackEntry *entry = &table->slots[slot_idx];
    entry->subrack = all_subracks[subrack_idx];
    for (int slot_word_idx = 0;
         slot_word_idx < RIT_MULTI_PT_TP6_NUM_WORD_LENGTHS; slot_word_idx++) {
      atomic_init(&entry->result[slot_word_idx], 0U);
    }
  }
  free(all_subracks);
  return table;
}

static void temp_subrack_table_destroy(TempSubrackTable *table) {
  if (table == NULL) {
    return;
  }
  free(table->slots);
  free(table);
}

// Look up the entry for `subrack` in `table`, or NULL if not present.
static inline TempSubrackEntry *
temp_subrack_table_lookup(const TempSubrackTable *table,
                          const BitRack *subrack) {
  const uint32_t mask = table->mask;
  uint32_t slot_idx = (uint32_t)(bit_rack_mix_to_64(subrack) & mask);
  while (true) {
    TempSubrackEntry *entry = &table->slots[slot_idx];
    if (bit_rack_equals(&entry->subrack, subrack)) {
      return entry;
    }
    if (rit_bit_rack_is_empty(&entry->subrack)) {
      return NULL;
    }
    slot_idx = (slot_idx + 1U) & mask;
  }
}

// Configuration for one tp level. Encapsulates everything that varies
// between tp=6 and tp=7 so the OR machinery below can be written once.
typedef struct {
  int subrack_size; // 6 or 7
  int min_word_length;
  int num_word_lengths;
  int max_word_length;
} MultiPtTpConfig;

static const MultiPtTpConfig MULTI_PT_TP_CONFIGS[2] = {
    {RACK_SIZE - 1, RIT_MULTI_PT_TP6_MIN_WORD_LENGTH,
     RIT_MULTI_PT_TP6_NUM_WORD_LENGTHS, RIT_MULTI_PT_TP6_MAX_WORD_LENGTH},
    {RACK_SIZE, RIT_MULTI_PT_TP7_MIN_WORD_LENGTH,
     RIT_MULTI_PT_TP7_NUM_WORD_LENGTHS, RIT_MULTI_PT_TP7_MAX_WORD_LENGTH},
};
enum { NUM_MULTI_PT_TP_CONFIGS = 2 };

typedef struct {
  const MachineLetter *present_mls;
  const uint8_t *present_counts;
  const uint8_t *suffix_total;
  const BitRack *suffix_bit_rack;
  const uint32_t *suffix_mask;
  int num_present;
  int len_idx;
  TempSubrackTable *temp_table;
} SubmultisetWalkState;

static inline void submultiset_walk_emit(const SubmultisetWalkState *state,
                                         const BitRack *subrack,
                                         uint32_t remaining_mask) {
  TempSubrackEntry *entry =
      temp_subrack_table_lookup(state->temp_table, subrack);
  if (entry != NULL) {
    const uint32_t current = atomic_load_explicit(
        &entry->result[state->len_idx], memory_order_relaxed);
    if ((current & remaining_mask) != remaining_mask) {
      atomic_fetch_or_explicit(&entry->result[state->len_idx], remaining_mask,
                               memory_order_relaxed);
    }
  }
}

// Recursively enumerate every k-tile submultiset S of the word's present
// distinct letters (<= 15), maintaining BitRack S and the remaining-letter
// mask (M - S) incrementally. At each leaf, atomically OR remaining_mask into
// temp_table[S].result[len_idx].
static void submultiset_walk_recursive(const SubmultisetWalkState *state,
                                       int present_idx, int tiles_remaining,
                                       BitRack subrack,
                                       uint32_t remaining_mask) {
  if (tiles_remaining == 0) {
    submultiset_walk_emit(state, &subrack, remaining_mask);
    return;
  }
  if (present_idx >= state->num_present) {
    return;
  }
  if (tiles_remaining == (int)state->suffix_total[present_idx]) {
    bit_rack_add_bit_rack(&subrack, &state->suffix_bit_rack[present_idx]);
    submultiset_walk_emit(state, &subrack,
                          remaining_mask & ~state->suffix_mask[present_idx]);
    return;
  }
  if (tiles_remaining == 1) {
    for (int idx = present_idx; idx < state->num_present; idx++) {
      const MachineLetter ml = state->present_mls[idx];
      BitRack leaf_subrack = subrack;
      bit_rack_add_letter(&leaf_subrack, ml);
      const uint32_t leaf_mask = state->present_counts[idx] == 1
                                     ? (remaining_mask & ~(1U << ml))
                                     : remaining_mask;
      submultiset_walk_emit(state, &leaf_subrack, leaf_mask);
    }
    return;
  }
  const MachineLetter ml = state->present_mls[present_idx];
  const int count = (int)state->present_counts[present_idx];
  const int rem_after = (int)state->suffix_total[present_idx + 1];
  const int min_take =
      tiles_remaining > rem_after ? tiles_remaining - rem_after : 0;
  const int max_take = count < tiles_remaining ? count : tiles_remaining;

  BitRack next_subrack = subrack;
  if (min_take > 0) {
    bit_rack_set_letter_count(&next_subrack, ml, (uint8_t)min_take);
  }
  for (int take = min_take; take <= max_take; take++) {
    const uint32_t next_mask =
        take == count ? (remaining_mask & ~(1U << ml)) : remaining_mask;
    submultiset_walk_recursive(state, present_idx + 1, tiles_remaining - take,
                               next_subrack, next_mask);
    if (take < max_take) {
      bit_rack_add_letter(&next_subrack, ml);
    }
  }
}

typedef struct {
  const WMP *wmp;
  TempSubrackTable *temp_tables[NUM_MULTI_PT_TP_CONFIGS];
  _Atomic uint32_t next_wmp_idx[BOARD_DIM + 1];
} Phase1Shared;

static void *phase1_accumulate_thread(void *arg) {
  Phase1Shared *shared = (Phase1Shared *)arg;
  const int min_word_length = RIT_MULTI_PT_TP6_MIN_WORD_LENGTH;
  const int max_word_length = RIT_MULTI_PT_TP7_MAX_WORD_LENGTH;

  for (int word_length = min_word_length; word_length <= max_word_length;
       word_length++) {
    if (word_length > shared->wmp->board_dim) {
      break;
    }
    const WMPForLength *wfl = &shared->wmp->wfls[word_length];
    const uint32_t num_entries = wfl->num_word_entries;
    if (num_entries == 0) {
      continue;
    }
    while (true) {
      const uint32_t start = atomic_fetch_add_explicit(
          &shared->next_wmp_idx[word_length], RIT_PHASE1_CHUNK_SIZE,
          memory_order_relaxed);
      if (start >= num_entries) {
        break;
      }
      const uint32_t remaining = num_entries - start;
      const uint32_t end = start + (remaining < RIT_PHASE1_CHUNK_SIZE
                                        ? remaining
                                        : RIT_PHASE1_CHUNK_SIZE);

      for (uint32_t wmp_idx = start; wmp_idx < end; wmp_idx++) {
        const WMPEntry *wmp_entry = &wfl->word_map_entries[wmp_idx];
        const BitRack word_bit_rack = wmp_entry_read_bit_rack(wmp_entry);
        if (bit_rack_get_letter(&word_bit_rack, BLANK_MACHINE_LETTER) != 0) {
          continue;
        }

        MachineLetter present_mls[BIT_RACK_MAX_ALPHABET_SIZE];
        uint8_t present_counts[BIT_RACK_MAX_ALPHABET_SIZE];
        uint8_t suffix_total[BIT_RACK_MAX_ALPHABET_SIZE + 1];
        BitRack suffix_bit_rack[BIT_RACK_MAX_ALPHABET_SIZE + 1];
        uint32_t suffix_mask[BIT_RACK_MAX_ALPHABET_SIZE + 1];
        int num_present = 0;

        uint64_t half =
            bit_rack_get_low_64(&word_bit_rack) >> BIT_RACK_BITS_PER_LETTER;
        for (int ml = 1; half != 0ULL && ml < 16; ml++) {
          const uint8_t count = (uint8_t)(half & 0xFU);
          if (count != 0U) {
            present_mls[num_present] = (MachineLetter)ml;
            present_counts[num_present] = count;
            num_present++;
          }
          half >>= BIT_RACK_BITS_PER_LETTER;
        }
        half = bit_rack_get_high_64(&word_bit_rack);
        for (int ml = 16; half != 0ULL && ml < BIT_RACK_MAX_ALPHABET_SIZE;
             ml++) {
          const uint8_t count = (uint8_t)(half & 0xFU);
          if (count != 0U) {
            present_mls[num_present] = (MachineLetter)ml;
            present_counts[num_present] = count;
            num_present++;
          }
          half >>= BIT_RACK_BITS_PER_LETTER;
        }

        suffix_total[num_present] = 0;
        suffix_bit_rack[num_present] = bit_rack_create_empty();
        suffix_mask[num_present] = 0U;
        for (int idx = num_present - 1; idx >= 0; idx--) {
          suffix_total[idx] =
              (uint8_t)(suffix_total[idx + 1] + present_counts[idx]);
          suffix_bit_rack[idx] = suffix_bit_rack[idx + 1];
          bit_rack_set_letter_count(&suffix_bit_rack[idx], present_mls[idx],
                                    present_counts[idx]);
          suffix_mask[idx] =
              suffix_mask[idx + 1] | (1U << present_mls[idx]);
        }

        const BitRack empty_subrack = bit_rack_create_empty();
        const uint32_t full_letter_mask = suffix_mask[0];
        for (int cfg_idx = 0; cfg_idx < NUM_MULTI_PT_TP_CONFIGS; cfg_idx++) {
          const MultiPtTpConfig *cfg = &MULTI_PT_TP_CONFIGS[cfg_idx];
          if (word_length < cfg->min_word_length ||
              word_length > cfg->max_word_length ||
              cfg->subrack_size > (int)suffix_total[0]) {
            continue;
          }
          const SubmultisetWalkState state = {
              .present_mls = present_mls,
              .present_counts = present_counts,
              .suffix_total = suffix_total,
              .suffix_bit_rack = suffix_bit_rack,
              .suffix_mask = suffix_mask,
              .num_present = num_present,
              .len_idx = word_length - cfg->min_word_length,
              .temp_table = shared->temp_tables[cfg_idx],
          };
          submultiset_walk_recursive(&state, 0, cfg->subrack_size,
                                     empty_subrack, full_letter_mask);
        }
      }
    }
  }
  return NULL;
}

static void build_multi_pt_temp_tables(
    const WMP *wmp, const LetterDistribution *ld, int num_threads,
    TempSubrackTable *temp_tables[NUM_MULTI_PT_TP_CONFIGS]) {
  for (int cfg_idx = 0; cfg_idx < NUM_MULTI_PT_TP_CONFIGS; cfg_idx++) {
    const MultiPtTpConfig *cfg = &MULTI_PT_TP_CONFIGS[cfg_idx];
    temp_tables[cfg_idx] = temp_subrack_table_create(ld, cfg->subrack_size);
  }

  Phase1Shared shared;
  shared.wmp = wmp;
  for (int cfg_idx = 0; cfg_idx < NUM_MULTI_PT_TP_CONFIGS; cfg_idx++) {
    shared.temp_tables[cfg_idx] = temp_tables[cfg_idx];
  }
  for (int len = 0; len <= BOARD_DIM; len++) {
    atomic_init(&shared.next_wmp_idx[len], 0U);
  }

  if (num_threads <= 1) {
    phase1_accumulate_thread(&shared);
  } else {
    cpthread_t *threads =
        malloc_or_die((size_t)num_threads * sizeof(cpthread_t));
    for (int thread_idx = 0; thread_idx < num_threads; thread_idx++) {
      cpthread_create(&threads[thread_idx], phase1_accumulate_thread, &shared);
    }
    for (int thread_idx = 0; thread_idx < num_threads; thread_idx++) {
      cpthread_join(threads[thread_idx]);
    }
    free(threads);
  }
}

// ============================================================================
// Per-rack entry computation
//
// For a given rack, recursively enumerate every canonical subrack using the
// same walk as generate_exchange_moves in move_gen.c, and at every terminal
// fill in (a) the leave value for the leave multiset (indexed by the
// LeaveMap canonical index) and, when the table has playthrough coverage
// for this played size, (b) OR a bitmask of letters L such that (played
// subrack + {L}) anagrams to a valid word of length (played_size + 1)
// into entry->playthrough_union[leave_size]. The union collapses the
// per-canonical-subrack data that shadow can actually consume: shadow
// tracks tiles_played as a count, not a specific subrack, so a
// leave_size-indexed OR is the right granularity.
// ============================================================================

typedef struct {
  uint8_t leave_idx;
  uint8_t leave_size;
} NonplaythroughHit;

typedef struct {
  const SubrackWmpTable *const *subrack_wmp_tables;
  MachineLetter present_mls[RACK_SIZE];
  uint8_t present_counts[RACK_SIZE];
  uint8_t present_base[RACK_SIZE];
  uint8_t comp_counts[RACK_SIZE];
  int num_present;
  RackInfoTableEntry *entry;
  // 32-bit leave values computed during recursion, packed to 24-bit at end.
  Equity leaves_temp[RACK_INFO_TABLE_LEAVES_PER_ENTRY];
  bool leave_out_of_range;
  // Track the overall best exchange across all leave sizes.
  Equity best_exchange_equity;
  int best_exchange_tiles_exchanged;
  MachineLetter best_exchange_strip[RACK_SIZE];
  // Deferred nonplaythrough best-leave updates (resolved once leaves_temp is
  // complete).
  NonplaythroughHit np_hits[RACK_INFO_TABLE_LEAVES_PER_ENTRY];
  int num_np_hits;
} EntryComputeState;

// Enumerate every canonical proper non-empty submultiset S of the full rack R
// (1 <= |S| <= RACK_SIZE - 1). One SubrackWmpTable lookup per S yields both
// S's KLV leave value (when L = S, exchanged = R - S) and S's WMP
// (np_exists, pt_mask) (when played = S, leave = R - S).
static void compute_entry_subracks_recursive(EntryComputeState *state,
                                             int present_idx,
                                             BitRack sub_bit_rack, int sub_size,
                                             int idx_as_leave,
                                             int idx_comp_as_leave) {
  if (present_idx == state->num_present) {
    if (sub_size == 0 || sub_size == RACK_SIZE) {
      return;
    }
    const SubrackWmpSlot *slot = subrack_wmp_table_lookup(
        state->subrack_wmp_tables[sub_size], &sub_bit_rack);
    if (slot == NULL) {
      return;
    }

    // (a) Treat S as the leave (leave_size = sub_size, exchanged = R - S).
    const Equity value = slot->leave_value;
    state->leaves_temp[idx_as_leave] = value;
    if (value < RACK_INFO_TABLE_LEAVE_MIN ||
        value > RACK_INFO_TABLE_LEAVE_MAX) {
      state->leave_out_of_range = true;
    }
    if (value > state->entry->best_leaves[sub_size]) {
      state->entry->best_leaves[sub_size] = value;
    }

    const int tiles_exchanged = RACK_SIZE - sub_size;
    if (value >= state->best_exchange_equity) {
      bool update_best_exchange = false;
      if (value > state->best_exchange_equity) {
        update_best_exchange = true;
      } else if (tiles_exchanged < state->best_exchange_tiles_exchanged) {
        update_best_exchange = true;
      } else if (tiles_exchanged == state->best_exchange_tiles_exchanged) {
        MachineLetter current_strip[RACK_SIZE] = {0};
        int strip_idx = 0;
        for (int idx = 0; idx < state->num_present; idx++) {
          const int count = (int)state->comp_counts[idx];
          const MachineLetter strip_ml = state->present_mls[idx];
          for (int copy_idx = 0; copy_idx < count; copy_idx++) {
            current_strip[strip_idx++] = strip_ml;
          }
        }
        for (int cmp_idx = 0; cmp_idx < tiles_exchanged; cmp_idx++) {
          if (current_strip[cmp_idx] < state->best_exchange_strip[cmp_idx]) {
            update_best_exchange = true;
            break;
          }
          if (current_strip[cmp_idx] > state->best_exchange_strip[cmp_idx]) {
            break;
          }
        }
      }
      if (update_best_exchange) {
        state->best_exchange_equity = value;
        state->best_exchange_tiles_exchanged = tiles_exchanged;
        int strip_idx = 0;
        for (int idx = 0; idx < state->num_present; idx++) {
          const int count = (int)state->comp_counts[idx];
          const MachineLetter strip_ml = state->present_mls[idx];
          for (int copy_idx = 0; copy_idx < count; copy_idx++) {
            state->best_exchange_strip[strip_idx++] = strip_ml;
          }
        }
      }
    }

    // (b) Treat S as the played subrack (played_size = sub_size,
    // leave = R - S, leave_size = tiles_exchanged).
    const uint32_t info = slot->info;
    if ((info & RIT_SUBRACK_WMP_NP_EXISTS_BIT) != 0U) {
      state->entry->nonplaythrough_has_word_of_length_bitmask |=
          (uint8_t)(1U << sub_size);
      state->np_hits[state->num_np_hits].leave_idx = (uint8_t)idx_comp_as_leave;
      state->np_hits[state->num_np_hits].leave_size = (uint8_t)tiles_exchanged;
      state->num_np_hits++;
    }
    state->entry->playthrough_union[tiles_exchanged] |=
        (info & ~RIT_SUBRACK_WMP_NP_EXISTS_BIT);
    return;
  }

  const MachineLetter ml = state->present_mls[present_idx];
  const int count = (int)state->present_counts[present_idx];
  const int base = (int)state->present_base[present_idx];
  BitRack next_sub = sub_bit_rack;
  for (int take = 0; take <= count; take++) {
    const int comp = count - take;
    state->comp_counts[present_idx] = (uint8_t)comp;
    const int next_idx_leave =
        idx_as_leave | (int)(((1U << take) - 1U) << base);
    const int next_idx_comp =
        idx_comp_as_leave | (int)(((1U << comp) - 1U) << base);
    compute_entry_subracks_recursive(state, present_idx + 1, next_sub,
                                     sub_size + take, next_idx_leave,
                                     next_idx_comp);
    if (take < count) {
      bit_rack_add_letter(&next_sub, ml);
    }
  }
}

static void compute_entry_for_rack(
    const WMP *wmp, const LetterDistribution *ld,
    uint8_t playthrough_min_played_size,
    const SubrackWmpTable *const *subrack_wmp_tables,
    const TempSubrackTable *const *multi_pt_temp_tables,
    const BitRack *bit_rack, RackInfoTableEntry *entry) {
  const int ld_size = ld_get_size(ld);
  const int cap = ld_size < BIT_RACK_MAX_ALPHABET_SIZE
                      ? ld_size
                      : BIT_RACK_MAX_ALPHABET_SIZE;

  memset(entry->leaves_packed, 0, RACK_INFO_TABLE_LEAVES_PACKED_BYTES);
  memset(entry->playthrough_union, 0,
         RACK_INFO_TABLE_UNIONS_PER_ENTRY * sizeof(uint32_t));
  memset(entry->multi_pt_tp7_bitvec, 0,
         RIT_MULTI_PT_TP7_NUM_WORD_LENGTHS * sizeof(uint32_t));
  memset(entry->multi_pt_tp6_bitvec, 0,
         RIT_MULTI_PT_TP6_NUM_WORD_LENGTHS * sizeof(uint32_t));
  entry->nonplaythrough_has_word_of_length_bitmask = 0;
  memset(entry->pad, 0, sizeof(entry->pad));
  entry->num_bingo_words = 0;
  memset(entry->bingo_words, 0, sizeof(entry->bingo_words));
  memset(entry->best_exchange_strip, 0, sizeof(entry->best_exchange_strip));
  entry->best_exchange_tiles_exchanged = 0;
  for (int leave_idx = 0;
       leave_idx < RACK_INFO_TABLE_NONPLAYTHROUGH_BEST_LEAVES_PER_ENTRY;
       leave_idx++) {
    entry->nonplaythrough_best_leave_values[leave_idx] = EQUITY_INITIAL_VALUE;
  }
  for (int bl_idx = 0; bl_idx < RACK_INFO_TABLE_BEST_LEAVES_PER_ENTRY;
       bl_idx++) {
    entry->best_leaves[bl_idx] = EQUITY_INITIAL_VALUE;
  }

  EntryComputeState state = {
      .subrack_wmp_tables = subrack_wmp_tables,
      .entry = entry,
      .best_exchange_equity = 0,
      .best_exchange_tiles_exchanged = RACK_SIZE,
  };

  // Extract present letters and canonical LeaveMap bit bases directly from the
  // BitRack halves (at most RACK_SIZE distinct letters).
  uint8_t base_offset = 0;
  int full_strip_idx = 0;
  uint64_t low = bit_rack_get_low_64(bit_rack);
  const int low_limit = ld_size < 16 ? ld_size : 16;
  for (int ml = 0; low != 0ULL && ml < low_limit; ml++) {
    const uint8_t count = (uint8_t)(low & 0xFU);
    low >>= BIT_RACK_BITS_PER_LETTER;
    if (count != 0U) {
      const int idx = state.num_present++;
      state.present_mls[idx] = (MachineLetter)ml;
      state.present_counts[idx] = count;
      state.present_base[idx] = base_offset;
      base_offset = (uint8_t)(base_offset + count);
      for (uint8_t copy_idx = 0; copy_idx < count; copy_idx++) {
        state.best_exchange_strip[full_strip_idx++] = (MachineLetter)ml;
      }
    }
  }
  uint64_t high = bit_rack_get_high_64(bit_rack);
  for (int ml = 16; high != 0ULL && ml < ld_size; ml++) {
    const uint8_t count = (uint8_t)(high & 0xFU);
    high >>= BIT_RACK_BITS_PER_LETTER;
    if (count != 0U) {
      const int idx = state.num_present++;
      state.present_mls[idx] = (MachineLetter)ml;
      state.present_counts[idx] = count;
      state.present_base[idx] = base_offset;
      base_offset = (uint8_t)(base_offset + count);
      for (uint8_t copy_idx = 0; copy_idx < count; copy_idx++) {
        state.best_exchange_strip[full_strip_idx++] = (MachineLetter)ml;
      }
    }
  }

  // Handle played_size == RACK_SIZE (empty leave: leave_idx = 0, value = 0).
  entry->best_leaves[0] = 0;
  if (wmp != NULL) {
    if (RACK_SIZE >= MINIMUM_WORD_LENGTH && RACK_SIZE <= BOARD_DIM) {
      const WMPEntry *np_wmp_entry =
          wmp_get_word_entry(wmp, bit_rack, RACK_SIZE);
      if (np_wmp_entry != NULL) {
        entry->nonplaythrough_has_word_of_length_bitmask |=
            (uint8_t)(1U << RACK_SIZE);
        entry->nonplaythrough_best_leave_values[0] = 0;
        MachineLetter buf[WMP_RESULT_BUFFER_SIZE + WMP_WORD_BUFFER_SLACK_BYTES];
        const int bytes = wmp_entry_write_words_to_buffer(
            np_wmp_entry, wmp, bit_rack, RACK_SIZE, buf);
        const int num_words = bytes / RACK_SIZE;
        if (num_words > 0 && num_words <= RIT_MAX_INLINE_BINGO_WORDS) {
          entry->num_bingo_words = (uint8_t)num_words;
          memcpy(entry->bingo_words, buf, (size_t)num_words * RACK_SIZE);
        }
      }
    }
    if (RACK_SIZE >= (int)playthrough_min_played_size) {
      const int word_length = RACK_SIZE + 1;
      if (word_length >= MINIMUM_WORD_LENGTH && word_length <= BOARD_DIM) {
        entry->playthrough_union[0] =
            compute_subrack_pt_mask(wmp, bit_rack, word_length, cap);
      }
    }
  }

  // Enumerate all canonical proper non-empty subracks S (sizes 1..RACK_SIZE-1).
  compute_entry_subracks_recursive(&state, 0, bit_rack_create_empty(), 0, 0, 0);

  // Resolve deferred nonplaythrough best-leave updates using leaves_temp.
  for (int hit_idx = 0; hit_idx < state.num_np_hits; hit_idx++) {
    const Equity leave_val = state.leaves_temp[state.np_hits[hit_idx].leave_idx];
    const int leave_size = (int)state.np_hits[hit_idx].leave_size;
    if (leave_val > entry->nonplaythrough_best_leave_values[leave_size]) {
      entry->nonplaythrough_best_leave_values[leave_size] = leave_val;
    }
  }

  // Pack 32-bit leave values to 24-bit in the entry.
  if (state.leave_out_of_range) {
    log_fatal("leave value out of 24-bit range during RIT construction");
  }
  for (int leave_idx = 0; leave_idx < RACK_INFO_TABLE_LEAVES_PER_ENTRY;
       leave_idx++) {
    rack_info_table_entry_pack_leave(entry, leave_idx,
                                     state.leaves_temp[leave_idx]);
  }

  // Pull precomputed multi-playthrough bitvecs (tp=6, tp=7) for blankless
  // racks from the read-only Phase 1 temp tables while `entry` is hot in L1.
  if (wmp != NULL &&
      bit_rack_get_letter(bit_rack, BLANK_MACHINE_LETTER) == 0) {
    const TempSubrackEntry *tp7_entry =
        temp_subrack_table_lookup(multi_pt_temp_tables[1], bit_rack);
    if (tp7_entry != NULL) {
      for (int len_idx = 0; len_idx < RIT_MULTI_PT_TP7_NUM_WORD_LENGTHS;
           len_idx++) {
        entry->multi_pt_tp7_bitvec[len_idx] = atomic_load_explicit(
            &tp7_entry->result[len_idx], memory_order_relaxed);
      }
    }
    for (int present_idx = 0; present_idx < state.num_present; present_idx++) {
      BitRack sub6 = *bit_rack;
      bit_rack_take_letter(&sub6, state.present_mls[present_idx]);
      const TempSubrackEntry *tp6_entry =
          temp_subrack_table_lookup(multi_pt_temp_tables[0], &sub6);
      if (tp6_entry != NULL) {
        for (int len_idx = 0; len_idx < RIT_MULTI_PT_TP6_NUM_WORD_LENGTHS;
             len_idx++) {
          entry->multi_pt_tp6_bitvec[len_idx] |= atomic_load_explicit(
              &tp6_entry->result[len_idx], memory_order_relaxed);
        }
      }
    }
  }

  // Copy the overall best exchange into the entry.
  if (state.best_exchange_tiles_exchanged > 0) {
    memcpy(entry->best_exchange_strip, state.best_exchange_strip,
           state.best_exchange_tiles_exchanged * sizeof(MachineLetter));
    entry->best_exchange_tiles_exchanged =
        (uint8_t)state.best_exchange_tiles_exchanged;
  }
}

// ============================================================================
// Thread work for parallel entry computation
// ============================================================================

typedef struct {
  const WMP *wmp;
  const LetterDistribution *ld;
  const SubrackWmpTable *const *subrack_wmp_tables;
  const TempSubrackTable *const *multi_pt_temp_tables;
  uint8_t playthrough_min_played_size;
  RackInfoTableEntry *entries;
  uint32_t start;
  uint32_t end;
} EntryComputeArg;

static void *compute_entries_thread(void *arg) {
  const EntryComputeArg *compute_arg = (const EntryComputeArg *)arg;
  for (uint32_t entry_idx = compute_arg->start; entry_idx < compute_arg->end;
       entry_idx++) {
    RackInfoTableEntry *entry = &compute_arg->entries[entry_idx];
    const BitRack bit_rack = rack_info_table_entry_read_bit_rack(entry);
    compute_entry_for_rack(
        compute_arg->wmp, compute_arg->ld,
        compute_arg->playthrough_min_played_size,
        compute_arg->subrack_wmp_tables, compute_arg->multi_pt_temp_tables,
        &bit_rack, entry);
  }
  return NULL;
}

// ============================================================================
// Main construction function
// ============================================================================

RackInfoTable *make_rack_info_table(const KLV *klv, const WMP *wmp,
                                    const LetterDistribution *ld,
                                    int num_threads,
                                    uint8_t playthrough_min_played_size) {
  if (num_threads <= 0) {
    num_threads = 1;
  }

  // If the WMP is NULL, or the caller asked for no coverage, clamp the
  // coverage to empty so no playthrough work runs.
  uint8_t effective_min = playthrough_min_played_size;
  if (wmp == NULL || effective_min > RACK_SIZE) {
    effective_min = (uint8_t)(RACK_SIZE + 1);
  }

  // 1. Count total racks
  const uint32_t total_racks = count_all_racks(ld);
  if (total_racks == 0) {
    RackInfoTable *rit =
        (RackInfoTable *)calloc_or_die(1, sizeof(RackInfoTable));
    rit->instance_id = rack_info_table_next_instance_id();
    rit->version = RIT_VERSION;
    rit->rack_size = (uint8_t)RACK_SIZE;
    rit->playthrough_min_played_size = effective_min;
    rit->num_buckets = RIT_MIN_BUCKETS;
    rit->num_entries = 0;
    rit->bucket_starts =
        (uint32_t *)calloc_or_die(RIT_MIN_BUCKETS + 1, sizeof(uint32_t));
    rit->entries = NULL;
    rit->name = NULL;
    return rit;
  }

  // 2. Enumerate all racks into a temporary array
  BitRack *all_racks = malloc_or_die((size_t)total_racks * sizeof(BitRack));
  BitRack current = bit_rack_create_empty();
  uint32_t fill_index = 0;
  enumerate_racks_recursive(ld, ld_get_size(ld), 0, RACK_SIZE, &current,
                            all_racks, &fill_index);

  // 3. Determine bucket count and count per bucket
  uint32_t num_buckets = next_power_of_2(total_racks);
  if (num_buckets < RIT_MIN_BUCKETS) {
    num_buckets = RIT_MIN_BUCKETS;
  }

  uint32_t *bucket_counts = calloc_or_die(num_buckets, sizeof(uint32_t));
  for (uint32_t rack_idx = 0; rack_idx < total_racks; rack_idx++) {
    const uint32_t bucket =
        bit_rack_get_bucket_index(&all_racks[rack_idx], num_buckets);
    bucket_counts[bucket]++;
  }

  // 4. Build bucket_starts via prefix sum
  uint32_t *bucket_starts = malloc_or_die((num_buckets + 1) * sizeof(uint32_t));
  uint32_t offset = 0;
  for (uint32_t bucket_idx = 0; bucket_idx < num_buckets; bucket_idx++) {
    bucket_starts[bucket_idx] = offset;
    offset += bucket_counts[bucket_idx];
  }
  bucket_starts[num_buckets] = offset;

  // 5. Allocate entries and assign racks to buckets
  RackInfoTableEntry *entries =
      malloc_or_die((size_t)total_racks * sizeof(RackInfoTableEntry));
  memset(bucket_counts, 0, num_buckets * sizeof(uint32_t));

  for (uint32_t rack_idx = 0; rack_idx < total_racks; rack_idx++) {
    const uint32_t bucket =
        bit_rack_get_bucket_index(&all_racks[rack_idx], num_buckets);
    const uint32_t entry_idx = bucket_starts[bucket] + bucket_counts[bucket]++;
    rack_info_table_entry_write_bit_rack(&entries[entry_idx],
                                         &all_racks[rack_idx]);
  }

  free(bucket_counts);
  free(all_racks);

  // 5b. Precompute per-subrack (np_exists, pt_mask, leave_value) cache for
  // sizes 1..RACK_SIZE-1 and multi-pt Phase 1 temp tables (tp=6, tp=7) in
  // parallel before Step 6.
  SubrackWmpTable *subrack_wmp_tables[RACK_SIZE] = {NULL};
  const SubrackWmpTable *subrack_wmp_tables_const[RACK_SIZE] = {NULL};
  build_subrack_wmp_tables(subrack_wmp_tables, klv, wmp, ld, effective_min,
                           num_threads);
  for (int subrack_size = 1; subrack_size < RACK_SIZE; subrack_size++) {
    subrack_wmp_tables_const[subrack_size] = subrack_wmp_tables[subrack_size];
  }

  TempSubrackTable *multi_pt_temp_tables[NUM_MULTI_PT_TP_CONFIGS] = {NULL};
  const TempSubrackTable *multi_pt_temp_tables_const[NUM_MULTI_PT_TP_CONFIGS] = {
      NULL};
  if (wmp != NULL) {
    build_multi_pt_temp_tables(wmp, ld, num_threads, multi_pt_temp_tables);
    for (int cfg_idx = 0; cfg_idx < NUM_MULTI_PT_TP_CONFIGS; cfg_idx++) {
      multi_pt_temp_tables_const[cfg_idx] = multi_pt_temp_tables[cfg_idx];
    }
  }

  // 6. Compute per-entry data sequentially per thread slice (parallel)
  if (num_threads == 1 || total_racks < (uint32_t)num_threads) {
    EntryComputeArg arg = {
        .wmp = wmp,
        .ld = ld,
        .subrack_wmp_tables = subrack_wmp_tables_const,
        .multi_pt_temp_tables = multi_pt_temp_tables_const,
        .playthrough_min_played_size = effective_min,
        .entries = entries,
        .start = 0,
        .end = total_racks,
    };
    compute_entries_thread(&arg);
  } else {
    cpthread_t *threads =
        malloc_or_die((size_t)num_threads * sizeof(cpthread_t));
    EntryComputeArg *args =
        malloc_or_die((size_t)num_threads * sizeof(EntryComputeArg));

    const uint32_t chunk = total_racks / (uint32_t)num_threads;
    uint32_t remainder = total_racks % (uint32_t)num_threads;

    uint32_t start = 0;
    for (int thread_idx = 0; thread_idx < num_threads; thread_idx++) {
      uint32_t this_chunk = chunk + (remainder > 0 ? 1 : 0);
      if (remainder > 0) {
        remainder--;
      }
      args[thread_idx] = (EntryComputeArg){
          .wmp = wmp,
          .ld = ld,
          .subrack_wmp_tables = subrack_wmp_tables_const,
          .multi_pt_temp_tables = multi_pt_temp_tables_const,
          .playthrough_min_played_size = effective_min,
          .entries = entries,
          .start = start,
          .end = start + this_chunk,
      };
      cpthread_create(&threads[thread_idx], compute_entries_thread,
                      &args[thread_idx]);
      start += this_chunk;
    }

    for (int thread_idx = 0; thread_idx < num_threads; thread_idx++) {
      cpthread_join(threads[thread_idx]);
    }

    free(threads);
    free(args);
  }

  for (int subrack_size = 1; subrack_size < RACK_SIZE; subrack_size++) {
    subrack_wmp_table_destroy(subrack_wmp_tables[subrack_size]);
  }
  for (int cfg_idx = 0; cfg_idx < NUM_MULTI_PT_TP_CONFIGS; cfg_idx++) {
    temp_subrack_table_destroy(multi_pt_temp_tables[cfg_idx]);
  }

  // 7. Build the RackInfoTable
  RackInfoTable *rit = (RackInfoTable *)calloc_or_die(1, sizeof(RackInfoTable));
  rit->instance_id = rack_info_table_next_instance_id();
  rit->version = RIT_VERSION;
  rit->rack_size = (uint8_t)RACK_SIZE;
  rit->playthrough_min_played_size = effective_min;
  rit->num_buckets = num_buckets;
  rit->num_entries = total_racks;
  rit->bucket_starts = bucket_starts;
  rit->entries = entries;
  rit->name = NULL;

  return rit;
}
