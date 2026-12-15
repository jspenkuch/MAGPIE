#include "transposition_table_test.h"

#include "../src/compat/memory_info.h"
#include "../src/def/board_defs.h"
#include "../src/def/rack_defs.h"
#include "../src/ent/transposition_table.h"
#include "../src/ent/xoshiro.h"
#include "../src/ent/zobrist.h"
#include "../src/impl/peg_memory.h"
#include "../src/util/io_util.h"
#include <assert.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

// A large table is zeroed in slices on several threads. Three slices and a
// remainder that is not a whole slice must leave every byte zero, and a table
// zeroed this way starts empty.
static void test_transposition_table_parallel_zero(void) {
  const size_t bytes = (3 * (size_t)TT_ZERO_MIN_SLICE_BYTES) + 47;
  unsigned char *buffer = malloc_or_die(bytes);
  memset(buffer, 0xAB, bytes);
  tt_zero_table(buffer, bytes, 3);
  const unsigned char zeros[4096] = {0};
  for (size_t offset = 0; offset < bytes; offset += sizeof(zeros)) {
    const size_t span =
        bytes - offset < sizeof(zeros) ? bytes - offset : sizeof(zeros);
    assert(memcmp(buffer + offset, zeros, span) == 0);
  }
  free(buffer);

  TranspositionTable *tt =
      transposition_table_create_with_threads(0, TT_MIN_SIZE_POWER, 4);
  assert(tt->size_power_of_2 == TT_MIN_SIZE_POWER);
  const uint64_t num_elems = (uint64_t)1 << tt->size_power_of_2;
  for (uint64_t elem_idx = 0; elem_idx < num_elems; elem_idx += 4099) {
    assert(atomic_load(&tt->table[elem_idx * 2]) == 0);
    assert(atomic_load(&tt->table[(elem_idx * 2) + 1]) == 0);
  }
  assert(atomic_load(&tt->table[(num_elems * 2) - 1]) == 0);
  assert(!ttentry_valid(transposition_table_lookup(tt, 0x123456789ULL)));
  transposition_table_destroy(tt);
}

static void test_transposition_table_tie_breaking_rotation(void) {
  TranspositionTable *tt = transposition_table_create(0);
  const uint64_t bucket_bits = 0x13579ULL & tt->bucket_mask;

  // Fill all TT_BUCKET_SIZE slots with equal-rank (impure depth 3) entries.
  // Use sequential top-byte values 0..TT_BUCKET_SIZE-1 so each lands in its
  // corresponding starting slot in an empty bucket.
  uint64_t initial_hashes[TT_BUCKET_SIZE];
  for (int slot_idx = 0; slot_idx < TT_BUCKET_SIZE; slot_idx++) {
    initial_hashes[slot_idx] =
        ((uint64_t)slot_idx << 56) |
        ((uint64_t)(slot_idx + 1) << tt->index_bits) | bucket_bits;
    TTEntry entry;
    ttentry_reset(&entry);
    entry.score = (int16_t)(10 + slot_idx);
    entry.flag_and_depth = (uint8_t)((TT_EXACT << 6) | 3);
    transposition_table_store(tt, initial_hashes[slot_idx], entry);
  }
  for (int slot_idx = 0; slot_idx < TT_BUCKET_SIZE; slot_idx++) {
    assert(ttentry_valid(
        transposition_table_lookup(tt, initial_hashes[slot_idx])));
  }

  // Now evict one entry at a time using incoming hashes whose top byte
  // selects each distinct slot 0..TT_BUCKET_SIZE-1; every original entry
  // should eventually be evicted (not just slot 0 repeatedly).
  int evicted_count = 0;
  for (int target_slot = 0; target_slot < TT_BUCKET_SIZE; target_slot++) {
    const uint64_t challenger_hash =
        ((uint64_t)target_slot << 56) |
        ((uint64_t)(100 + target_slot) << tt->index_bits) | bucket_bits;
    TTEntry challenger;
    ttentry_reset(&challenger);
    challenger.score = (int16_t)(100 + target_slot);
    challenger.flag_and_depth = (uint8_t)((TT_EXACT << 6) | 3);
    transposition_table_store(tt, challenger_hash, challenger);
    assert(ttentry_score(transposition_table_lookup(tt, challenger_hash)) ==
           100 + target_slot);
  }
  for (int slot_idx = 0; slot_idx < TT_BUCKET_SIZE; slot_idx++) {
    if (!ttentry_valid(
            transposition_table_lookup(tt, initial_hashes[slot_idx]))) {
      evicted_count++;
    }
  }
  assert(evicted_count == TT_BUCKET_SIZE);
  transposition_table_destroy(tt);
}

static void test_transposition_table_pure_priority(void) {
  TranspositionTable *tt = transposition_table_create(0);
  const uint64_t bucket_bits = 0x2468AULL & tt->bucket_mask;

  // Populate bucket with:
  //   slot 0: pure depth 1 (rank 6)
  //   slot 1: impure depth 2 (rank 5 — lowest, should be evicted first)
  //   slot 2: pure depth 4 (rank 12)
  //   slot 3: impure depth 5 (rank 11)
  const uint8_t depths[TT_BUCKET_SIZE] = {
      (uint8_t)(TT_PURE_BIT | 1),
      2,
      (uint8_t)(TT_PURE_BIT | 4),
      5,
  };
  uint64_t hashes[TT_BUCKET_SIZE + 1];
  for (int slot_idx = 0; slot_idx <= TT_BUCKET_SIZE; slot_idx++) {
    hashes[slot_idx] =
        ((uint64_t)(slot_idx + 1) << tt->index_bits) | bucket_bits;
  }
  for (int slot_idx = 0; slot_idx < TT_BUCKET_SIZE; slot_idx++) {
    TTEntry entry;
    ttentry_reset(&entry);
    entry.score = (int16_t)(20 + slot_idx);
    entry.flag_and_depth = (uint8_t)((TT_EXACT << 6) | depths[slot_idx]);
    transposition_table_store(tt, hashes[slot_idx], entry);
  }

  const TTEntry pure_lu = transposition_table_lookup(tt, hashes[0]);
  assert(ttentry_valid(pure_lu));
  assert(ttentry_is_pure(pure_lu));
  assert(ttentry_search_depth(pure_lu) == 1);

  const TTEntry impure_lu = transposition_table_lookup(tt, hashes[1]);
  assert(ttentry_valid(impure_lu));
  assert(!ttentry_is_pure(impure_lu));
  assert(ttentry_search_depth(impure_lu) == 2);

  // Storing a new entry must evict impure depth 2 (hashes[1]), preserving
  // pure depth 1 (hashes[0]), pure depth 4 (hashes[2]), and impure depth 5.
  TTEntry incoming;
  ttentry_reset(&incoming);
  incoming.score = 88;
  incoming.flag_and_depth = (uint8_t)((TT_EXACT << 6) | 3);
  transposition_table_store(tt, hashes[TT_BUCKET_SIZE], incoming);

  assert(ttentry_score(
             transposition_table_lookup(tt, hashes[TT_BUCKET_SIZE])) == 88);
  assert(!ttentry_valid(transposition_table_lookup(tt, hashes[1])));
  assert(ttentry_valid(transposition_table_lookup(tt, hashes[0])));
  assert(ttentry_valid(transposition_table_lookup(tt, hashes[2])));
  assert(ttentry_valid(transposition_table_lookup(tt, hashes[3])));

  transposition_table_destroy(tt);
}

static void test_transposition_table_store_prefer_deeper(void) {
  TranspositionTable *tt = transposition_table_create(0);
  const uint64_t key = 0xA1B2C3D4E5F60718ULL;

  // Initial impure depth-5 exact entry.
  TTEntry d5_exact;
  ttentry_reset(&d5_exact);
  d5_exact.score = 42;
  d5_exact.flag_and_depth = (uint8_t)((TT_EXACT << 6) | 5);
  d5_exact.tiny_move = 111;
  transposition_table_store_prefer_deeper(tt, key, d5_exact);

  // Shallower impure entry (depth 3) must NOT overwrite depth 5.
  TTEntry d3_exact;
  ttentry_reset(&d3_exact);
  d3_exact.score = -10;
  d3_exact.flag_and_depth = (uint8_t)((TT_EXACT << 6) | 3);
  d3_exact.tiny_move = 222;
  transposition_table_store_prefer_deeper(tt, key, d3_exact);
  TTEntry lu = transposition_table_lookup(tt, key);
  assert(ttentry_score(lu) == 42);
  assert(ttentry_search_depth(lu) == 5);
  assert(ttentry_flag(lu) == TT_EXACT);

  // Equal-depth bound must NOT degrade TT_EXACT.
  TTEntry d5_lower;
  ttentry_reset(&d5_lower);
  d5_lower.score = 50;
  d5_lower.flag_and_depth = (uint8_t)((TT_LOWER << 6) | 5);
  d5_lower.tiny_move = 333;
  transposition_table_store_prefer_deeper(tt, key, d5_lower);
  lu = transposition_table_lookup(tt, key);
  assert(ttentry_score(lu) == 42);
  assert(ttentry_flag(lu) == TT_EXACT);

  // Strictly deeper impure bound (depth 6) DOES overwrite depth 5 exact.
  TTEntry d6_upper;
  ttentry_reset(&d6_upper);
  d6_upper.score = 35;
  d6_upper.flag_and_depth = (uint8_t)((TT_UPPER << 6) | 6);
  d6_upper.tiny_move = 444;
  transposition_table_store_prefer_deeper(tt, key, d6_upper);
  lu = transposition_table_lookup(tt, key);
  assert(ttentry_score(lu) == 35);
  assert(ttentry_search_depth(lu) == 6);
  assert(ttentry_flag(lu) == TT_UPPER);

  // Equal-depth TT_EXACT DOES upgrade TT_UPPER.
  TTEntry d6_exact;
  ttentry_reset(&d6_exact);
  d6_exact.score = 33;
  d6_exact.flag_and_depth = (uint8_t)((TT_EXACT << 6) | 6);
  d6_exact.tiny_move = 555;
  transposition_table_store_prefer_deeper(tt, key, d6_exact);
  lu = transposition_table_lookup(tt, key);
  assert(ttentry_score(lu) == 33);
  assert(ttentry_flag(lu) == TT_EXACT);

  // Pure depth-2 bound upgrades impure depth-6 exact.
  TTEntry pure_d2_lower;
  ttentry_reset(&pure_d2_lower);
  pure_d2_lower.score = 30;
  pure_d2_lower.flag_and_depth = (uint8_t)((TT_LOWER << 6) | TT_PURE_BIT | 2);
  pure_d2_lower.tiny_move = 666;
  transposition_table_store_prefer_deeper(tt, key, pure_d2_lower);
  lu = transposition_table_lookup(tt, key);
  assert(ttentry_is_pure(lu));
  assert(ttentry_score(lu) == 30);
  assert(ttentry_search_depth(lu) == 2);

  // Deeper impure entry (depth 20) must NOT clobber pure entry.
  TTEntry d20_exact;
  ttentry_reset(&d20_exact);
  d20_exact.score = 99;
  d20_exact.flag_and_depth = (uint8_t)((TT_EXACT << 6) | 20);
  d20_exact.tiny_move = 777;
  transposition_table_store_prefer_deeper(tt, key, d20_exact);
  lu = transposition_table_lookup(tt, key);
  assert(ttentry_is_pure(lu));
  assert(ttentry_score(lu) == 30);

  // Pure TT_EXACT upgrades pure TT_LOWER, and pure TT_UPPER cannot downgrade
  // it back.
  TTEntry pure_d2_exact;
  ttentry_reset(&pure_d2_exact);
  pure_d2_exact.score = 31;
  pure_d2_exact.flag_and_depth = (uint8_t)((TT_EXACT << 6) | TT_PURE_BIT | 2);
  pure_d2_exact.tiny_move = 888;
  transposition_table_store_prefer_deeper(tt, key, pure_d2_exact);
  lu = transposition_table_lookup(tt, key);
  assert(ttentry_is_pure(lu));
  assert(ttentry_flag(lu) == TT_EXACT);
  assert(ttentry_score(lu) == 31);

  TTEntry pure_d5_upper;
  ttentry_reset(&pure_d5_upper);
  pure_d5_upper.score = 40;
  pure_d5_upper.flag_and_depth = (uint8_t)((TT_UPPER << 6) | TT_PURE_BIT | 5);
  pure_d5_upper.tiny_move = 999;
  transposition_table_store_prefer_deeper(tt, key, pure_d5_upper);
  lu = transposition_table_lookup(tt, key);
  assert(ttentry_is_pure(lu));
  assert(ttentry_flag(lu) == TT_EXACT);
  assert(ttentry_score(lu) == 31);

  transposition_table_destroy(tt);
}

void test_transposition_table(void) {
  test_transposition_table_parallel_zero();
  test_transposition_table_tie_breaking_rotation();
  test_transposition_table_pure_priority();
  test_transposition_table_store_prefer_deeper();
  const uint64_t zobrist_bytes =
      sizeof(Zobrist) + prng_allocation_size() +
      ((uint64_t)BOARD_DIM * BOARD_DIM * sizeof(uint64_t *)) +
      ((uint64_t)BOARD_DIM * BOARD_DIM * ZOBRIST_MAX_LETTERS * 2 *
       sizeof(uint64_t)) +
      (2ULL * ZOBRIST_MAX_LETTERS * sizeof(uint64_t *)) +
      (2ULL * ZOBRIST_MAX_LETTERS * (RACK_SIZE + 1) * sizeof(uint64_t));
  assert(zobrist_allocation_size() == zobrist_bytes);
  // PEG workers share one endgame table: the per-worker fraction scaled by the
  // largest power of two not above the worker count. One worker keeps its own.
  for (int workers = 1; workers <= 40; workers++) {
    int largest_power_of_two = 1;
    while (largest_power_of_two * 2 <= workers) {
      largest_power_of_two *= 2;
    }
    const double shared_fraction = peg_memory_shared_fraction(0.01, workers);
    assert(shared_fraction == 0.01 * largest_power_of_two);
    assert(shared_fraction <= 0.01 * workers);
    (void)shared_fraction;
  }
  assert(peg_memory_shared_fraction(0.05, 1) == 0.05);
  if (search_memory_is_bounded()) {
    const uint64_t budget_base = get_search_memory_budget_base();
    assert(budget_base == 256ULL * 1024 * 1024);
    // Deep PEG sizes its shared endgame table from a table per worker plus the
    // helper. Check actual allocations, including ABDADA storage, at every
    // supported count: the per-worker tables fit the budget together, and the
    // shared table has no more entries than they would.
    for (int budget_mb = 16; budget_mb <= 32; budget_mb *= 2) {
      const int capacity = peg_memory_max_tables((double)budget_mb / 256);
      assert(capacity >= 33);
      double worker_fraction = 0;
      const bool over_budget = peg_memory_worker_fraction(
          (double)budget_mb / 256, capacity + 1, &worker_fraction);
      assert(!over_budget);
      (void)over_budget;
      for (int workers = 1; workers <= capacity; workers++) {
        const bool fits = peg_memory_worker_fraction((double)budget_mb / 256,
                                                     workers, &worker_fraction);
        assert(fits);
        (void)fits;
        TranspositionTable *worker_tt = transposition_table_create_with_minimum(
            worker_fraction, PEG_TT_MIN_SIZE_POWER);
        const uint64_t bytes =
            ((uint64_t)TTENTRY_SIZE_BYTES << worker_tt->size_power_of_2) +
            NPROC_SIZE * sizeof(atomic_uchar) + sizeof(TranspositionTable) +
            zobrist_bytes;
        assert(bytes * workers <= (uint64_t)budget_mb * 1024 * 1024);
        TranspositionTable *shared_tt = transposition_table_create_with_minimum(
            peg_memory_shared_fraction(worker_fraction, workers),
            PEG_TT_MIN_SIZE_POWER);
        assert(((uint64_t)1 << shared_tt->size_power_of_2) <=
               ((uint64_t)workers << worker_tt->size_power_of_2));
        assert(shared_tt->size_power_of_2 >= worker_tt->size_power_of_2);
        transposition_table_destroy(shared_tt);
        transposition_table_destroy(worker_tt);
      }
      TranspositionTable *endgame_tt =
          transposition_table_create((double)budget_mb / 256);
      assert(((uint64_t)TTENTRY_SIZE_BYTES << endgame_tt->size_power_of_2) ==
             (uint64_t)budget_mb * 1024 * 1024);
      transposition_table_destroy(endgame_tt);
    }
  }
  // Passing 0 clamps to the platform minimum.
  TranspositionTable *tt = transposition_table_create(0);
  assert(tt->size_power_of_2 == TT_MIN_SIZE_POWER);

  // The top bits are set so this hash would be lost if the stored bits were
  // reconstructed and compared in full: only 40 hash bits are stored, so
  // small tables (WASM, size_power=21) drop the top bits of the hash.
  const uint64_t base_hash = 0xF234567890ABCDEFULL;

  TTEntry entry;
  ttentry_reset(&entry);
  entry.score = 12;
  entry.flag_and_depth = 128 + 64 + 23;
  transposition_table_store(tt, base_hash, entry);

  TTEntry lu_entry = transposition_table_lookup(tt, base_hash);
  assert(ttentry_depth(lu_entry) == 23);
  assert(ttentry_flag(lu_entry) == TT_UPPER);
  assert(ttentry_score(lu_entry) == 12);

  assert(atomic_load(&tt->t2_collisions) == 0);
  // Create a type-2 collision: same index bits, different stored hash.
  // Offset by 2^size_power so the index wraps to the same slot.
  const uint64_t collision_hash = base_hash + (1ULL << tt->size_power_of_2);
  TTEntry te = transposition_table_lookup(tt, collision_hash);
  assert(te.fifth_byte == 0);
  assert(te.top_4_bytes == 0);
  assert(te.flag_and_depth == 0);
  assert(te.score == 0);
  assert(te.tiny_move == 0);
  assert(atomic_load(&tt->t2_collisions) == 1);

  // Another lookup, but not a collision (different index).
  TTEntry te2 = transposition_table_lookup(tt, base_hash + 1);
  assert(te2.fifth_byte == 0);
  assert(te2.top_4_bytes == 0);
  assert(te2.flag_and_depth == 0);
  assert(te2.score == 0);
  assert(te2.tiny_move == 0);
  assert(atomic_load(&tt->t2_collisions) == 1);
  assert(atomic_load(&tt->lookups) == 3);

  // Entries whose hashes share a bucket but differ in the stored bits coexist,
  // up to the bucket size.
  const uint64_t bucket_bits = 0x5A5A5AULL & tt->bucket_mask;
  uint64_t bucket_hashes[TT_BUCKET_SIZE + 1];
  for (int i = 0; i <= TT_BUCKET_SIZE; i++) {
    bucket_hashes[i] = ((uint64_t)(i + 1) << tt->index_bits) | bucket_bits;
  }
  for (int i = 0; i < TT_BUCKET_SIZE; i++) {
    TTEntry e;
    ttentry_reset(&e);
    e.score = (int16_t)i;
    e.flag_and_depth = (uint8_t)((TT_EXACT << 6) + 5 * (i + 1));
    transposition_table_store(tt, bucket_hashes[i], e);
  }
  for (int i = 0; i < TT_BUCKET_SIZE; i++) {
    const TTEntry e = transposition_table_lookup(tt, bucket_hashes[i]);
    assert(ttentry_valid(e));
    assert(ttentry_score(e) == i);
    assert(ttentry_depth(e) == 5 * (i + 1));
  }

  // Storing the same position again replaces its entry in place.
  TTEntry same;
  ttentry_reset(&same);
  same.score = 99;
  same.flag_and_depth = (TT_LOWER << 6) + 1;
  transposition_table_store(tt, bucket_hashes[1], same);
  const TTEntry same_lu = transposition_table_lookup(tt, bucket_hashes[1]);
  assert(ttentry_score(same_lu) == 99);
  assert(ttentry_depth(same_lu) == 1);
  assert(ttentry_valid(transposition_table_lookup(tt, bucket_hashes[0])));

  // A new position in a full bucket evicts the shallowest entry (now the one
  // that was just overwritten with depth 1) and keeps the deeper ones.
  TTEntry extra;
  ttentry_reset(&extra);
  extra.score = 77;
  extra.flag_and_depth = (TT_EXACT << 6) + 30;
  transposition_table_store(tt, bucket_hashes[TT_BUCKET_SIZE], extra);
  assert(ttentry_score(transposition_table_lookup(
             tt, bucket_hashes[TT_BUCKET_SIZE])) == 77);
  assert(!ttentry_valid(transposition_table_lookup(tt, bucket_hashes[1])));
  for (int i = 0; i < TT_BUCKET_SIZE; i++) {
    if (i != 1) {
      assert(ttentry_valid(transposition_table_lookup(tt, bucket_hashes[i])));
    }
  }

  transposition_table_destroy(tt);
}