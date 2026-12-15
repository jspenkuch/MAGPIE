#include "wmp_maker.h"

#include "../compat/cpthread.h"
#include "../compat/cpthread_defs.h"
#include "../compat/memory_info.h"
#include "../def/bit_rack_defs.h"
#include "../def/board_defs.h"
#include "../def/letter_distribution_defs.h"
#include "../def/thread_control_defs.h"
#include "../def/wmp_defs.h"
#include "../ent/bit_rack.h"
#include "../ent/dictionary_word.h"
#include "../ent/kwg.h"
#include "../ent/letter_distribution.h"
#include "../ent/thread_control.h"
#include "../ent/wmp.h"
#include "../util/io_util.h"
#include "kwg_maker.h"
#include <assert.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

struct WMPBuildProgress {
  cpthread_mutex_t mutex;
  ThreadControl *thread_control;
  wmp_build_stage_t stage;
  int completed;
  int total;
};

WMPBuildProgress *wmp_build_progress_create(void) {
  WMPBuildProgress *progress = calloc_or_die(1, sizeof(*progress));
  cpthread_mutex_init(&progress->mutex);
  progress->thread_control = thread_control_create();
  thread_control_set_status(progress->thread_control,
                            THREAD_CONTROL_STATUS_STARTED);
  return progress;
}

void wmp_build_progress_destroy(WMPBuildProgress *progress) {
  if (progress) {
    thread_control_destroy(progress->thread_control);
    free(progress);
  }
}

void wmp_build_progress_cancel(WMPBuildProgress *progress) {
  if (progress) {
    thread_control_stop(progress->thread_control);
  }
}

bool wmp_build_progress_is_cancelled(const WMPBuildProgress *progress) {
  return progress && thread_control_get_status(progress->thread_control) ==
                         THREAD_CONTROL_STATUS_USER_INTERRUPT;
}

void wmp_build_progress_set_stage(WMPBuildProgress *progress,
                                  wmp_build_stage_t stage, int total) {
  if (progress) {
    cpthread_mutex_lock(&progress->mutex);
    progress->stage = stage;
    progress->completed = 0;
    progress->total = total;
    cpthread_mutex_unlock(&progress->mutex);
  }
}

static void wmp_build_progress_complete(WMPBuildProgress *progress) {
  if (progress) {
    cpthread_mutex_lock(&progress->mutex);
    progress->completed++;
    cpthread_mutex_unlock(&progress->mutex);
  }
}

void wmp_build_progress_snapshot(WMPBuildProgress *progress,
                                 wmp_build_stage_t *stage, int *completed,
                                 int *total) {
  cpthread_mutex_lock(&progress->mutex);
  *stage = progress->stage;
  *completed = progress->completed;
  *total = progress->total;
  cpthread_mutex_unlock(&progress->mutex);
}

// ============================================================================
// Utility functions
// ============================================================================

// Minimum number of hash buckets for WMP tables
enum { MIN_BUCKETS = 16 };

// Round up to next power of 2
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

// Count trailing zeros - returns position of lowest set bit
static inline int bit_ctz32(uint32_t x) {
#if defined(__has_builtin) && __has_builtin(__builtin_ctz)
  return __builtin_ctz(x);
#else
  int index = 0;
  while ((x & 1) == 0) {
    x >>= 1;
    index++;
  }
  return index;
#endif
}

// Get a bitmask of which letters (0-31) are present in the BitRack
static inline uint32_t bit_rack_get_letter_mask(const BitRack *bit_rack) {
  uint64_t low = bit_rack_get_low_64(bit_rack);
  uint64_t high = bit_rack_get_high_64(bit_rack);
  uint32_t mask = 0;
  for (int i = 0; i < 16; i++) {
    if (low & 0xF) {
      mask |= 1U << i;
    }
    low >>= 4;
  }
  for (int i = 0; i < 16; i++) {
    if (high & 0xF) {
      mask |= 1U << (i + 16);
    }
    high >>= 4;
  }
  return mask;
}

// Software prefetch hint
#if defined(__GNUC__) || defined(__clang__)
#define PREFETCH(addr) __builtin_prefetch(addr, 0, 1)
#else
#define PREFETCH(addr) (void)(addr)
#endif

// Prefetch distance (number of elements ahead to prefetch)
enum { PREFETCH_DISTANCE = 16 };

// Number of radix passes needed based on alphabet size
// Each letter uses 4 bits, so bytes_needed = ceil(alphabet_size * 4 / 8)
static inline int radix_passes_for_alphabet(int alphabet_size) {
  // alphabet_size letters * 4 bits per letter / 8 bits per byte, rounded up
  return (alphabet_size * BIT_RACK_BITS_PER_LETTER + 7) / 8;
}

// ============================================================================
// Sort pair structures - use a union for buffer reuse
// ============================================================================

typedef struct WordPair {
  BitRack bit_rack;
  uint32_t word_index;
} WordPair;

typedef struct BlankPair {
  BitRack bit_rack;
  uint32_t blank_letter_bit;
} BlankPair;

typedef struct DoubleBlankPair {
  BitRack bit_rack;
  uint32_t word_count;
  uint16_t packed_pair; // ml1 | (ml2 << 8)
} DoubleBlankPair;

// All pair types have the same size (24 bytes with alignment)
// This allows buffer reuse across phases
static_assert(sizeof(WordPair) == sizeof(BlankPair), "Pair sizes must match");
static_assert(sizeof(WordPair) == sizeof(DoubleBlankPair),
              "WordPair and DoubleBlankPair sizes must match");

// ============================================================================
// Radix sort implementations with prefetching
//
// Uses LSD (Least-Significant-Digit) radix sort for 128-bit BitRack keys.
// The number of passes is alphabet-aware: English (27 letters × 4 bits = 108
// bits) needs 14 passes instead of 16, reducing work by ~12%.
// ============================================================================

static void radix_pass_word_pairs(WordPair *src, WordPair *dst, uint32_t count,
                                  int byte_idx) {
  uint32_t counts[256] = {0};

  // Count phase with prefetching
  for (uint32_t i = 0; i < count; i++) {
    if (i + PREFETCH_DISTANCE < count) {
      PREFETCH(&src[i + PREFETCH_DISTANCE]);
    }
    uint8_t byte;
    if (byte_idx < 8) {
      byte = (bit_rack_get_low_64(&src[i].bit_rack) >> (byte_idx * 8)) & 0xFF;
    } else {
      byte = (bit_rack_get_high_64(&src[i].bit_rack) >> ((byte_idx - 8) * 8)) &
             0xFF;
    }
    counts[byte]++;
  }

  // Prefix sum
  uint32_t total = 0;
  for (int b = 0; b < 256; b++) {
    uint32_t c = counts[b];
    counts[b] = total;
    total += c;
  }

  // Scatter phase with prefetching
  for (uint32_t i = 0; i < count; i++) {
    if (i + PREFETCH_DISTANCE < count) {
      PREFETCH(&src[i + PREFETCH_DISTANCE]);
    }
    uint8_t byte;
    if (byte_idx < 8) {
      byte = (bit_rack_get_low_64(&src[i].bit_rack) >> (byte_idx * 8)) & 0xFF;
    } else {
      byte = (bit_rack_get_high_64(&src[i].bit_rack) >> ((byte_idx - 8) * 8)) &
             0xFF;
    }
    dst[counts[byte]++] = src[i];
  }
}

static void radix_sort_word_pairs(WordPair *pairs, WordPair *temp,
                                  uint32_t count, int num_passes) {
  if (count <= 1) {
    return;
  }
  for (int pass = 0; pass < num_passes; pass++) {
    if (pass % 2 == 0) {
      radix_pass_word_pairs(pairs, temp, count, pass);
    } else {
      radix_pass_word_pairs(temp, pairs, count, pass);
    }
  }
  // If odd number of passes, result is in temp - copy back
  if (num_passes % 2 == 1) {
    memcpy(pairs, temp, count * sizeof(WordPair));
  }
}

static void radix_pass_blank_pairs(BlankPair *src, BlankPair *dst,
                                   uint32_t count, int byte_idx) {
  uint32_t counts[256] = {0};

  for (uint32_t i = 0; i < count; i++) {
    if (i + PREFETCH_DISTANCE < count) {
      PREFETCH(&src[i + PREFETCH_DISTANCE]);
    }
    uint8_t byte;
    if (byte_idx < 8) {
      byte = (bit_rack_get_low_64(&src[i].bit_rack) >> (byte_idx * 8)) & 0xFF;
    } else {
      byte = (bit_rack_get_high_64(&src[i].bit_rack) >> ((byte_idx - 8) * 8)) &
             0xFF;
    }
    counts[byte]++;
  }

  uint32_t total = 0;
  for (int b = 0; b < 256; b++) {
    uint32_t c = counts[b];
    counts[b] = total;
    total += c;
  }

  for (uint32_t i = 0; i < count; i++) {
    if (i + PREFETCH_DISTANCE < count) {
      PREFETCH(&src[i + PREFETCH_DISTANCE]);
    }
    uint8_t byte;
    if (byte_idx < 8) {
      byte = (bit_rack_get_low_64(&src[i].bit_rack) >> (byte_idx * 8)) & 0xFF;
    } else {
      byte = (bit_rack_get_high_64(&src[i].bit_rack) >> ((byte_idx - 8) * 8)) &
             0xFF;
    }
    dst[counts[byte]++] = src[i];
  }
}

static void radix_sort_blank_pairs(BlankPair *pairs, BlankPair *temp,
                                   uint32_t count, int num_passes) {
  if (count <= 1) {
    return;
  }
  for (int pass = 0; pass < num_passes; pass++) {
    if (pass % 2 == 0) {
      radix_pass_blank_pairs(pairs, temp, count, pass);
    } else {
      radix_pass_blank_pairs(temp, pairs, count, pass);
    }
  }
  // If odd number of passes, result is in temp - copy back
  if (num_passes % 2 == 1) {
    memcpy(pairs, temp, count * sizeof(BlankPair));
  }
}

static void radix_pass_double_blank_pairs(const DoubleBlankPair *src,
                                          DoubleBlankPair *dst, uint32_t count,
                                          int byte_idx) {
  uint32_t counts[256] = {0};

  for (uint32_t pair_idx = 0; pair_idx < count; pair_idx++) {
    if (pair_idx + PREFETCH_DISTANCE < count) {
      PREFETCH(&src[pair_idx + PREFETCH_DISTANCE]);
    }
    uint8_t byte;
    if (byte_idx < 8) {
      byte =
          (bit_rack_get_low_64(&src[pair_idx].bit_rack) >> (byte_idx * 8)) &
          0xFF;
    } else {
      byte = (bit_rack_get_high_64(&src[pair_idx].bit_rack) >>
              ((byte_idx - 8) * 8)) &
             0xFF;
    }
    counts[byte]++;
  }

  uint32_t total = 0;
  for (int bucket_idx = 0; bucket_idx < 256; bucket_idx++) {
    const uint32_t bucket_count = counts[bucket_idx];
    counts[bucket_idx] = total;
    total += bucket_count;
  }

  for (uint32_t pair_idx = 0; pair_idx < count; pair_idx++) {
    if (pair_idx + PREFETCH_DISTANCE < count) {
      PREFETCH(&src[pair_idx + PREFETCH_DISTANCE]);
    }
    uint8_t byte;
    if (byte_idx < 8) {
      byte =
          (bit_rack_get_low_64(&src[pair_idx].bit_rack) >> (byte_idx * 8)) &
          0xFF;
    } else {
      byte = (bit_rack_get_high_64(&src[pair_idx].bit_rack) >>
              ((byte_idx - 8) * 8)) &
             0xFF;
    }
    dst[counts[byte]++] = src[pair_idx];
  }
}

static void radix_sort_double_blank_pairs(DoubleBlankPair *pairs,
                                          DoubleBlankPair *temp, uint32_t count,
                                          int num_bitrack_passes) {
  if (count <= 1) {
    return;
  }
  // Sort by BitRack only: within a BitRack run every emitted (ml1, ml2) pair
  // comes from a distinct blankless word rack, and both the bitwise OR of
  // first_blank_letters and the sum of word_count are commutative/associative.
  for (int pass = 0; pass < num_bitrack_passes; pass++) {
    if (pass % 2 == 0) {
      radix_pass_double_blank_pairs(pairs, temp, count, pass);
    } else {
      radix_pass_double_blank_pairs(temp, pairs, count, pass);
    }
  }
  // If odd number of passes, result is in temp - copy back
  if (num_bitrack_passes % 2 == 1) {
    memcpy(pairs, temp, count * sizeof(DoubleBlankPair));
  }
}

// ============================================================================
// Shared scratch buffer for each word length
//
// Each word length gets its own scratch buffers, allowing all lengths to be
// processed in parallel. The buffers are reused across phases 1-3 to avoid
// repeated allocations. WordPair, BlankPair, and DoubleBlankPair are all the
// same size (verified by static_assert), enabling buffer reuse.
// ============================================================================

typedef struct {
  // Pre-allocated buffers that can be reused across phases
  void *scratch1;      // Used as pairs array
  void *scratch2;      // Used as temp array for sorting
  size_t scratch_size; // Size in bytes of each scratch buffer

  // Bucket counts buffer (reused across phases)
  uint32_t *bucket_counts;
  uint32_t bucket_counts_size;

  // Unique racks and their word counts extracted from word phase (shared
  // between blank and double-blank)
  BitRack *unique_racks;
  uint32_t *unique_word_counts;
  uint32_t num_unique_racks;

  // Number of radix passes needed (based on alphabet size)
  int radix_passes;
} LengthScratchBuffers;

// ============================================================================
// Thread limiting semaphore
//
// Counting semaphore that limits concurrent threads to the user's -threads N
// setting. Threads acquire before starting work and release when done. This
// allows the main thread to launch new work as soon as any thread finishes,
// providing better load balancing than a fixed thread pool.
// ============================================================================

typedef struct {
  cpthread_mutex_t mutex;
  cpthread_cond_t cond;
  int count;
  int max_count;
} ThreadSemaphore;

static void thread_sem_init(ThreadSemaphore *sem, int max_count) {
  cpthread_mutex_init(&sem->mutex);
  cpthread_cond_init(&sem->cond);
  sem->count = max_count;
  sem->max_count = max_count;
}

static void thread_sem_acquire(ThreadSemaphore *sem) {
  cpthread_mutex_lock(&sem->mutex);
  while (sem->count == 0) {
    cpthread_cond_wait(&sem->cond, &sem->mutex);
  }
  sem->count--;
  cpthread_mutex_unlock(&sem->mutex);
}

static void thread_sem_release(ThreadSemaphore *sem) {
  cpthread_mutex_lock(&sem->mutex);
  sem->count++;
  cpthread_cond_signal(&sem->cond);
  cpthread_mutex_unlock(&sem->mutex);
}

static bool wmp_build_cancelled_release(const WMPBuildProgress *progress,
                                        ThreadSemaphore *sem) {
  if (!wmp_build_progress_is_cancelled(progress)) {
    return false;
  }
  if (sem) {
    thread_sem_release(sem);
  }
  return true;
}

// ============================================================================
// Phase 1: Build word entries and extract unique racks
// ============================================================================

typedef struct {
  const DictionaryWordList *words;
  WMPForLength *wfl;
  WordPair *pairs;
  WordPair *temp;
  LengthScratchBuffers *scratch;
  WMPBuildProgress *progress;
  ThreadSemaphore *sem; // NULL if running single-threaded
  int length;
  uint32_t pair_count;
} WordBuildArg;

static void *build_words_and_extract_racks(void *arg) {
  WordBuildArg *a = (WordBuildArg *)arg;
  if (wmp_build_cancelled_release(a->progress, a->sem)) {
    return NULL;
  }
  WordPair *pairs = a->pairs;
  WordPair *temp = a->temp;
  uint32_t count = a->pair_count;
  WMPForLength *wfl = a->wfl;
  const DictionaryWordList *words = a->words;
  const int word_length = a->length;
  LengthScratchBuffers *scratch = a->scratch;

  // Sort pairs
  radix_sort_word_pairs(pairs, temp, count, scratch->radix_passes);

  // Count unique bit_racks
  uint32_t num_unique = 0;
  if (count > 0) {
    num_unique = 1;
    for (uint32_t i = 1; i < count; i++) {
      if (!bit_rack_equals(&pairs[i].bit_rack, &pairs[i - 1].bit_rack)) {
        num_unique++;
      }
    }
  }

  // Extract unique racks and word counts for blank/double-blank phases
  // (stored in scratch)
  scratch->num_unique_racks = num_unique;
  scratch->unique_racks =
      malloc_or_die(sizeof(BitRack) * (num_unique > 0 ? num_unique : 1));
  scratch->unique_word_counts =
      malloc_or_die(sizeof(uint32_t) * (num_unique > 0 ? num_unique : 1));
  if (count > 0) {
    uint32_t rack_idx = 0;
    uint32_t run_start = 0;
    for (uint32_t pair_idx = 1; pair_idx <= count; pair_idx++) {
      const bool is_end =
          (pair_idx == count) ||
          !bit_rack_equals(&pairs[pair_idx].bit_rack,
                           &pairs[pair_idx - 1].bit_rack);
      if (is_end) {
        scratch->unique_racks[rack_idx] = pairs[run_start].bit_rack;
        scratch->unique_word_counts[rack_idx] = pair_idx - run_start;
        rack_idx++;
        run_start = pair_idx;
      }
    }
  }

  // Build word entries
  wfl->num_word_buckets = next_power_of_2(num_unique);
  if (wfl->num_word_buckets < MIN_BUCKETS) {
    wfl->num_word_buckets = MIN_BUCKETS;
  }

  // Resize bucket_counts if needed
  if (wfl->num_word_buckets > scratch->bucket_counts_size) {
    free(scratch->bucket_counts);
    scratch->bucket_counts = calloc(wfl->num_word_buckets, sizeof(uint32_t));
    scratch->bucket_counts_size = wfl->num_word_buckets;
  } else {
    memset(scratch->bucket_counts, 0, wfl->num_word_buckets * sizeof(uint32_t));
  }
  uint32_t *bucket_counts = scratch->bucket_counts;

  const uint32_t max_inline = max_inlined_words(word_length);
  uint32_t num_uninlined_letters = 0;

  if (count > 0) {
    uint32_t run_start = 0;
    for (uint32_t i = 1; i <= count; i++) {
      bool is_end = (i == count) || !bit_rack_equals(&pairs[i].bit_rack,
                                                     &pairs[i - 1].bit_rack);
      if (is_end) {
        uint32_t words_in_run = i - run_start;
        bucket_counts[bit_rack_get_bucket_index(&pairs[run_start].bit_rack,
                                                wfl->num_word_buckets)]++;
        if (words_in_run > max_inline) {
          num_uninlined_letters += words_in_run * word_length;
        }
        run_start = i;
      }
    }
  }

  wfl->num_word_entries = num_unique;
  wfl->word_map_entries = malloc_or_die(num_unique * sizeof(WMPEntry));
  wfl->num_uninlined_words = num_uninlined_letters / word_length;
  wfl->word_letters =
      malloc_or_die(num_uninlined_letters > 0 ? num_uninlined_letters : 1);
  wfl->word_bucket_starts =
      malloc_or_die((wfl->num_word_buckets + 1) * sizeof(uint32_t));

  uint32_t offset = 0;
  for (uint32_t b = 0; b < wfl->num_word_buckets; b++) {
    wfl->word_bucket_starts[b] = offset;
    offset += bucket_counts[b];
  }
  wfl->word_bucket_starts[wfl->num_word_buckets] = offset;

  memset(bucket_counts, 0, wfl->num_word_buckets * sizeof(uint32_t));

  if (count > 0) {
    uint32_t letter_offset = 0;
    uint32_t run_start = 0;
    for (uint32_t i = 1; i <= count; i++) {
      bool is_end = (i == count) || !bit_rack_equals(&pairs[i].bit_rack,
                                                     &pairs[i - 1].bit_rack);
      if (is_end) {
        uint32_t words_in_run = i - run_start;
        BitRack rack = pairs[run_start].bit_rack;
        uint32_t bucket_idx =
            bit_rack_get_bucket_index(&rack, wfl->num_word_buckets);
        uint32_t entry_idx =
            wfl->word_bucket_starts[bucket_idx] + bucket_counts[bucket_idx]++;

        WMPEntry *entry = &wfl->word_map_entries[entry_idx];
        wmp_entry_write_bit_rack(entry, &rack);

        if (words_in_run <= max_inline) {
          memset(entry->bucket_or_inline, 0, WMP_INLINE_VALUE_BYTES);
          for (uint32_t j = 0; j < words_in_run; j++) {
            const DictionaryWord *word = dictionary_word_list_get_word(
                words, (int)pairs[run_start + j].word_index);
            memcpy(entry->bucket_or_inline + (size_t)j * word_length,
                   dictionary_word_get_word(word), word_length);
          }
        } else {
          memset(entry->bucket_or_inline, 0, WMP_INLINE_VALUE_BYTES);
          entry->word_start = letter_offset;
          entry->num_words = words_in_run;
          for (uint32_t j = 0; j < words_in_run; j++) {
            const DictionaryWord *word = dictionary_word_list_get_word(
                words, (int)pairs[run_start + j].word_index);
            memcpy(wfl->word_letters + letter_offset,
                   dictionary_word_get_word(word), word_length);
            letter_offset += word_length;
          }
        }
        run_start = i;
      }
    }
  }

  wmp_build_progress_complete(a->progress);
  if (a->sem) {
    thread_sem_release(a->sem);
  }
  return NULL;
}

// ============================================================================
// Phase 2: Build blank entries using scratch buffers
// ============================================================================

typedef struct {
  LengthScratchBuffers *scratch;
  WMPForLength *wfl;
  int length;
  WMPBuildProgress *progress;
  ThreadSemaphore *sem;
} BlankBuildArg;

static void *build_blank_entries_direct(void *arg) {
  BlankBuildArg *a = (BlankBuildArg *)arg;
  if (wmp_build_cancelled_release(a->progress, a->sem)) {
    return NULL;
  }
  LengthScratchBuffers *scratch = a->scratch;
  const BitRack *unique_racks = scratch->unique_racks;
  uint32_t num_racks = scratch->num_unique_racks;
  WMPForLength *wfl = a->wfl;

  // Estimate max pairs and check scratch buffer size
  size_t max_pairs = (size_t)num_racks * (size_t)a->length;
  size_t needed_size = sizeof(BlankPair) * max_pairs;

  // Reuse scratch buffers if large enough, otherwise reallocate
  if (needed_size > scratch->scratch_size) {
    free(scratch->scratch1);
    free(scratch->scratch2);
    scratch->scratch1 = malloc_or_die(needed_size);
    scratch->scratch2 = malloc_or_die(needed_size);
    scratch->scratch_size = needed_size;
  }

  BlankPair *pairs = (BlankPair *)scratch->scratch1;
  BlankPair *temp = (BlankPair *)scratch->scratch2;
  uint32_t num_pairs = 0;

  // Generate all (bit_rack_with_blank, letter_bit) pairs
  for (uint32_t r = 0; r < num_racks; r++) {
    BitRack rack = unique_racks[r];
    uint32_t present = bit_rack_get_letter_mask(&rack) & ~1U;
    while (present) {
      MachineLetter ml = (MachineLetter)bit_ctz32(present);
      present &= present - 1;
      bit_rack_take_letter(&rack, ml);
      bit_rack_add_letter(&rack, BLANK_MACHINE_LETTER);
      pairs[num_pairs].bit_rack = rack;
      pairs[num_pairs].blank_letter_bit = 1U << ml;
      num_pairs++;
      bit_rack_take_letter(&rack, BLANK_MACHINE_LETTER);
      bit_rack_add_letter(&rack, ml);
    }
  }

  // Sort
  radix_sort_blank_pairs(pairs, temp, num_pairs, scratch->radix_passes);

  // Count unique BitRacks
  uint32_t num_unique = 0;
  if (num_pairs > 0) {
    num_unique = 1;
    for (uint32_t i = 1; i < num_pairs; i++) {
      if (!bit_rack_equals(&pairs[i].bit_rack, &pairs[i - 1].bit_rack)) {
        num_unique++;
      }
    }
  }

  // Determine bucket count
  wfl->num_blank_buckets = next_power_of_2(num_unique);
  if (wfl->num_blank_buckets < MIN_BUCKETS) {
    wfl->num_blank_buckets = MIN_BUCKETS;
  }

  // Resize bucket_counts if needed
  if (wfl->num_blank_buckets > scratch->bucket_counts_size) {
    free(scratch->bucket_counts);
    scratch->bucket_counts = calloc(wfl->num_blank_buckets, sizeof(uint32_t));
    scratch->bucket_counts_size = wfl->num_blank_buckets;
  } else {
    memset(scratch->bucket_counts, 0,
           wfl->num_blank_buckets * sizeof(uint32_t));
  }
  uint32_t *bucket_counts = scratch->bucket_counts;

  if (num_pairs > 0) {
    const BitRack *prev = &pairs[0].bit_rack;
    bucket_counts[bit_rack_get_bucket_index(prev, wfl->num_blank_buckets)]++;
    for (uint32_t i = 1; i < num_pairs; i++) {
      if (!bit_rack_equals(&pairs[i].bit_rack, prev)) {
        prev = &pairs[i].bit_rack;
        bucket_counts[bit_rack_get_bucket_index(prev,
                                                wfl->num_blank_buckets)]++;
      }
    }
  }

  // Allocate final arrays
  wfl->num_blank_entries = num_unique;
  wfl->blank_map_entries = malloc_or_die(num_unique * sizeof(WMPEntry));
  wfl->blank_bucket_starts =
      malloc_or_die((wfl->num_blank_buckets + 1) * sizeof(uint32_t));

  // Compute bucket starts
  uint32_t offset = 0;
  for (uint32_t b = 0; b < wfl->num_blank_buckets; b++) {
    wfl->blank_bucket_starts[b] = offset;
    offset += bucket_counts[b];
  }
  wfl->blank_bucket_starts[wfl->num_blank_buckets] = offset;

  // Reset for insertion
  memset(bucket_counts, 0, wfl->num_blank_buckets * sizeof(uint32_t));

  // Write entries directly
  if (num_pairs > 0) {
    BitRack current_rack = pairs[0].bit_rack;
    uint32_t current_bits = pairs[0].blank_letter_bit;

    for (uint32_t i = 1; i <= num_pairs; i++) {
      bool is_end = (i == num_pairs) ||
                    !bit_rack_equals(&pairs[i].bit_rack, &current_rack);
      if (!is_end) {
        current_bits |= pairs[i].blank_letter_bit;
      } else {
        uint32_t bucket_idx =
            bit_rack_get_bucket_index(&current_rack, wfl->num_blank_buckets);
        uint32_t entry_idx =
            wfl->blank_bucket_starts[bucket_idx] + bucket_counts[bucket_idx]++;
        WMPEntry *entry = &wfl->blank_map_entries[entry_idx];
        memset(entry->bucket_or_inline, 0, WMP_INLINE_VALUE_BYTES);
        entry->blank_letters = current_bits;
        wmp_entry_write_bit_rack(entry, &current_rack);

        if (i < num_pairs) {
          current_rack = pairs[i].bit_rack;
          current_bits = pairs[i].blank_letter_bit;
        }
      }
    }
  }

  wmp_build_progress_complete(a->progress);
  if (a->sem) {
    thread_sem_release(a->sem);
  }
  return NULL;
}

// ============================================================================
// Phase 3: Build double-blank entries using scratch buffers
// ============================================================================

typedef struct {
  LengthScratchBuffers *scratch;
  WMPForLength *wfl;
  int length;
  uint32_t max_word_lookup_bytes;
  WMPBuildProgress *progress;
  ThreadSemaphore *sem;
} DoubleBlankBuildArg;

static void *build_double_blank_entries_direct(void *arg) {
  DoubleBlankBuildArg *a = (DoubleBlankBuildArg *)arg;
  a->max_word_lookup_bytes = 0;
  if (wmp_build_cancelled_release(a->progress, a->sem)) {
    return NULL;
  }
  LengthScratchBuffers *scratch = a->scratch;
  const BitRack *unique_racks = scratch->unique_racks;
  const uint32_t *unique_word_counts = scratch->unique_word_counts;
  uint32_t num_racks = scratch->num_unique_racks;
  WMPForLength *wfl = a->wfl;
  int length = a->length;

  // Estimate max pairs
  size_t max_pairs = (size_t)num_racks * (size_t)length * (size_t)length / 2;
  size_t needed_size = sizeof(DoubleBlankPair) * max_pairs;

  // Reuse scratch buffers if large enough
  if (needed_size > scratch->scratch_size) {
    free(scratch->scratch1);
    free(scratch->scratch2);
    scratch->scratch1 = malloc_or_die(needed_size);
    scratch->scratch2 = malloc_or_die(needed_size);
    scratch->scratch_size = needed_size;
  }

  DoubleBlankPair *pairs = (DoubleBlankPair *)scratch->scratch1;
  DoubleBlankPair *temp = (DoubleBlankPair *)scratch->scratch2;
  uint32_t num_pairs = 0;

  // Generate all (bit_rack_with_two_blanks, packed_pair, word_count) tuples
  for (uint32_t rack_idx = 0; rack_idx < num_racks; rack_idx++) {
    BitRack rack = unique_racks[rack_idx];
    const uint32_t rack_word_count = unique_word_counts[rack_idx];
    uint32_t present1 = bit_rack_get_letter_mask(&rack) & ~1U;
    while (present1) {
      MachineLetter ml1 = (MachineLetter)bit_ctz32(present1);
      present1 &= present1 - 1;
      bit_rack_take_letter(&rack, ml1);
      bit_rack_add_letter(&rack, BLANK_MACHINE_LETTER);

      uint32_t present2 =
          bit_rack_get_letter_mask(&rack) & ~((1U << ml1) - 1) & ~1U;
      while (present2) {
        MachineLetter ml2 = (MachineLetter)bit_ctz32(present2);
        present2 &= present2 - 1;
        bit_rack_take_letter(&rack, ml2);
        bit_rack_add_letter(&rack, BLANK_MACHINE_LETTER);

        pairs[num_pairs].bit_rack = rack;
        pairs[num_pairs].word_count = rack_word_count;
        pairs[num_pairs].packed_pair = (uint16_t)ml1 | ((uint16_t)ml2 << 8);
        num_pairs++;

        bit_rack_take_letter(&rack, BLANK_MACHINE_LETTER);
        bit_rack_add_letter(&rack, ml2);
      }

      bit_rack_take_letter(&rack, BLANK_MACHINE_LETTER);
      bit_rack_add_letter(&rack, ml1);
    }
  }

  // Sort
  radix_sort_double_blank_pairs(pairs, temp, num_pairs, scratch->radix_passes);

  // Count unique BitRacks
  uint32_t num_unique = 0;
  if (num_pairs > 0) {
    num_unique = 1;
    for (uint32_t i = 1; i < num_pairs; i++) {
      if (!bit_rack_equals(&pairs[i].bit_rack, &pairs[i - 1].bit_rack)) {
        num_unique++;
      }
    }
  }

  // Determine bucket count
  wfl->num_double_blank_buckets = next_power_of_2(num_unique);
  if (wfl->num_double_blank_buckets < MIN_BUCKETS) {
    wfl->num_double_blank_buckets = MIN_BUCKETS;
  }

  // Resize bucket_counts if needed
  if (wfl->num_double_blank_buckets > scratch->bucket_counts_size) {
    free(scratch->bucket_counts);
    scratch->bucket_counts =
        calloc(wfl->num_double_blank_buckets, sizeof(uint32_t));
    scratch->bucket_counts_size = wfl->num_double_blank_buckets;
  } else {
    memset(scratch->bucket_counts, 0,
           wfl->num_double_blank_buckets * sizeof(uint32_t));
  }
  uint32_t *bucket_counts = scratch->bucket_counts;

  if (num_pairs > 0) {
    const BitRack *prev = &pairs[0].bit_rack;
    bucket_counts[bit_rack_get_bucket_index(prev,
                                            wfl->num_double_blank_buckets)]++;
    for (uint32_t i = 1; i < num_pairs; i++) {
      if (!bit_rack_equals(&pairs[i].bit_rack, prev)) {
        prev = &pairs[i].bit_rack;
        bucket_counts[bit_rack_get_bucket_index(
            prev, wfl->num_double_blank_buckets)]++;
      }
    }
  }

  // Allocate final arrays
  wfl->num_double_blank_entries = num_unique;
  wfl->double_blank_map_entries = malloc_or_die(num_unique * sizeof(WMPEntry));
  wfl->double_blank_bucket_starts =
      malloc_or_die((wfl->num_double_blank_buckets + 1) * sizeof(uint32_t));

  // Compute bucket starts
  uint32_t offset = 0;
  for (uint32_t b = 0; b < wfl->num_double_blank_buckets; b++) {
    wfl->double_blank_bucket_starts[b] = offset;
    offset += bucket_counts[b];
  }
  wfl->double_blank_bucket_starts[wfl->num_double_blank_buckets] = offset;

  // Reset for insertion
  memset(bucket_counts, 0, wfl->num_double_blank_buckets * sizeof(uint32_t));

  // Write entries directly and compute this length's max word lookup bytes
  uint32_t local_max_bytes = 0;
  if (num_pairs > 0) {
    uint32_t run_start = 0;
    for (uint32_t pair_idx = 1; pair_idx <= num_pairs; pair_idx++) {
      const bool is_end =
          (pair_idx == num_pairs) ||
          !bit_rack_equals(&pairs[pair_idx].bit_rack,
                           &pairs[pair_idx - 1].bit_rack);
      if (is_end) {
        const BitRack rack = pairs[run_start].bit_rack;
        uint32_t first_blank_letters = 0;
        uint32_t total_words = 0;
        for (uint32_t run_idx = run_start; run_idx < pair_idx; run_idx++) {
          first_blank_letters |= 1U << (pairs[run_idx].packed_pair & 0xFF);
          total_words += pairs[run_idx].word_count;
        }
        const uint32_t lookup_bytes = total_words * (uint32_t)length;
        if (lookup_bytes > local_max_bytes) {
          local_max_bytes = lookup_bytes;
        }

        const uint32_t bucket_idx =
            bit_rack_get_bucket_index(&rack, wfl->num_double_blank_buckets);
        const uint32_t entry_idx = wfl->double_blank_bucket_starts[bucket_idx] +
                                   bucket_counts[bucket_idx]++;
        WMPEntry *entry = &wfl->double_blank_map_entries[entry_idx];
        memset(entry->bucket_or_inline, 0, WMP_INLINE_VALUE_BYTES);
        entry->first_blank_letters = first_blank_letters;
        wmp_entry_write_bit_rack(entry, &rack);

        run_start = pair_idx;
      }
    }
  }
  a->max_word_lookup_bytes = local_max_bytes;

  wmp_build_progress_complete(a->progress);
  if (a->sem) {
    thread_sem_release(a->sem);
  }
  return NULL;
}

// ============================================================================
// Phase 4: Build runtime word lookup indexes and Bloom filters
// ============================================================================

typedef struct {
  WMPForLength *wfl;
  WMPBuildProgress *progress;
  ThreadSemaphore *sem;
} IndexBuildArg;

static void *build_word_index_thread(void *arg) {
  const IndexBuildArg *index_arg = (const IndexBuildArg *)arg;
  if (wmp_build_cancelled_release(index_arg->progress, index_arg->sem)) {
    return NULL;
  }
  wfl_build_word_index(index_arg->wfl);
  wmp_build_progress_complete(index_arg->progress);
  if (index_arg->sem) {
    thread_sem_release(index_arg->sem);
  }
  return NULL;
}

// ============================================================================
// Main entry point
//
// WMP construction uses a three-phase parallel approach:
//   Phase 1: Build word entries and extract unique racks (from words list)
//   Phase 2: Build single-blank entries (from unique racks)
//   Phase 3: Build double-blank entries (from unique racks)
//
// Each phase processes word lengths 2-15 in parallel. Lengths are sorted by
// workload (descending) before thread launch so heavy workloads start first,
// improving CPU utilization when there are more lengths than threads.
//
// A counting semaphore limits concurrent threads to respect the user's
// -threads N setting, ensuring politeness on shared machines.
// ============================================================================

// Sort lengths by work descending so heavy workloads (7-8 letter words) start
// first, and light workloads (2-3, 14-15 letter words) fill in gaps later.
static void sort_lengths_by_work(int *lengths, const uint32_t *work,
                                 int count) {
  // Simple insertion sort (count is at most 14)
  for (int i = 1; i < count; i++) {
    int key_len = lengths[i];
    uint32_t key_work = work[key_len];
    int j = i - 1;
    while (j >= 0 && work[lengths[j]] < key_work) {
      lengths[j + 1] = lengths[j];
      j--;
    }
    lengths[j + 1] = key_len;
  }
}

static WMP *make_wmp_from_words_with_options(const DictionaryWordList *words,
                                             const LetterDistribution *ld,
                                             int num_threads,
                                             WMPBuildProgress *progress,
                                             bool build_index) {
  if (ld->distribution[BLANK_MACHINE_LETTER] > 2) {
    log_fatal("cannot create WMP with more than 2 blanks");
    return NULL;
  }

  // Use all cores if num_threads is 0
  if (num_threads <= 0) {
    num_threads = get_num_cores();
  }
  // Cap at BOARD_DIM - 1 (max number of word lengths: 2-15)
  if (num_threads > BOARD_DIM - 1) {
    num_threads = BOARD_DIM - 1;
  }

  const int total_words = dictionary_word_list_get_count(words);

  // Count words by length
  int num_words_by_length[BOARD_DIM + 1] = {0};
  for (int i = 0; i < total_words; i++) {
    const DictionaryWord *word = dictionary_word_list_get_word(words, i);
    num_words_by_length[dictionary_word_get_length(word)]++;
  }

  // Build sorted list of lengths with words (by work descending)
  int sorted_lengths[BOARD_DIM + 1];
  int num_active_lengths = 0;
  for (int len = 2; len <= BOARD_DIM; len++) {
    if (num_words_by_length[len] > 0) {
      sorted_lengths[num_active_lengths++] = len;
    }
  }
  // Sort by pair count descending (heaviest work first)
  uint32_t pair_counts[BOARD_DIM + 1] = {0};

  // Initialize scratch buffers for each length
  LengthScratchBuffers scratch[BOARD_DIM + 1] = {{0}};

  // Pre-allocate word pair buffers (these will be reused for
  // blank/double-blank)
  WordPair *pairs_by_length[BOARD_DIM + 1] = {NULL};
  WordPair *temp_by_length[BOARD_DIM + 1] = {NULL};

  for (int len = 2; len <= BOARD_DIM; len++) {
    if (num_words_by_length[len] > 0) {
      size_t size = sizeof(WordPair) * (size_t)num_words_by_length[len];
      pairs_by_length[len] = malloc_or_die(size);
      temp_by_length[len] = malloc_or_die(size);
      // Initialize scratch with these buffers
      scratch[len].scratch1 = pairs_by_length[len];
      scratch[len].scratch2 = temp_by_length[len];
      scratch[len].scratch_size = size;
      // Initial bucket_counts allocation
      scratch[len].bucket_counts = calloc(MIN_BUCKETS, sizeof(uint32_t));
      scratch[len].bucket_counts_size = MIN_BUCKETS;
      scratch[len].radix_passes = radix_passes_for_alphabet(ld_get_size(ld));
    }
  }

  // Generate pairs and count
  for (int i = 0; i < total_words; i++) {
    const DictionaryWord *word = dictionary_word_list_get_word(words, i);
    uint8_t len = dictionary_word_get_length(word);
    uint32_t idx = pair_counts[len]++;
    pairs_by_length[len][idx].bit_rack =
        bit_rack_create_from_dictionary_word(word);
    pairs_by_length[len][idx].word_index = (uint32_t)i;
  }

  // Now sort lengths by work (pair_counts)
  sort_lengths_by_work(sorted_lengths, pair_counts, num_active_lengths);

  WMP *wmp = calloc_or_die(1, sizeof(WMP));
  wmp->name = NULL;
  wmp->kwg_hash = 0;
  wmp->ld_fingerprint = ld_get_content_fingerprint(ld);
  wmp->version = WMP_VERSION;
  wmp->board_dim = BOARD_DIM;

  // Initialize empty wfls for lengths with no words
  for (int len = 2; len <= BOARD_DIM; len++) {
    if (num_words_by_length[len] == 0) {
      WMPForLength *wfl = &wmp->wfls[len];
      // Word entries
      wfl->num_word_buckets = MIN_BUCKETS;
      wfl->num_word_entries = 0;
      wfl->num_uninlined_words = 0;
      wfl->word_bucket_starts =
          malloc_or_die((wfl->num_word_buckets + 1) * sizeof(uint32_t));
      memset(wfl->word_bucket_starts, 0,
             (wfl->num_word_buckets + 1) * sizeof(uint32_t));
      wfl->word_map_entries = malloc_or_die(sizeof(WMPEntry));
      wfl->word_letters = malloc_or_die(1);
      // Blank entries
      wfl->num_blank_buckets = MIN_BUCKETS;
      wfl->num_blank_entries = 0;
      wfl->blank_bucket_starts =
          malloc_or_die((wfl->num_blank_buckets + 1) * sizeof(uint32_t));
      memset(wfl->blank_bucket_starts, 0,
             (wfl->num_blank_buckets + 1) * sizeof(uint32_t));
      wfl->blank_map_entries = malloc_or_die(sizeof(WMPEntry));
      // Double-blank entries
      wfl->num_double_blank_buckets = MIN_BUCKETS;
      wfl->num_double_blank_entries = 0;
      wfl->double_blank_bucket_starts =
          malloc_or_die((wfl->num_double_blank_buckets + 1) * sizeof(uint32_t));
      memset(wfl->double_blank_bucket_starts, 0,
             (wfl->num_double_blank_buckets + 1) * sizeof(uint32_t));
      wfl->double_blank_map_entries = malloc_or_die(sizeof(WMPEntry));
      // Scratch buffers
      scratch[len].unique_racks = malloc_or_die(sizeof(BitRack));
      scratch[len].num_unique_racks = 0;
      scratch[len].scratch1 = malloc_or_die(sizeof(WordPair));
      scratch[len].scratch2 = malloc_or_die(sizeof(WordPair));
      scratch[len].scratch_size = sizeof(WordPair);
      scratch[len].bucket_counts = calloc(MIN_BUCKETS, sizeof(uint32_t));
      scratch[len].bucket_counts_size = MIN_BUCKETS;
      scratch[len].radix_passes = radix_passes_for_alphabet(ld_get_size(ld));
    }
  }

  // Initialize thread semaphore for limiting concurrency
  ThreadSemaphore sem;
  thread_sem_init(&sem, num_threads);

  wmp_build_progress_set_stage(progress, WMP_BUILD_WORDS, num_active_lengths);
  // Phase 1: Build word entries in parallel and extract unique racks
  // Launch threads in work-descending order for better scheduling
  WordBuildArg word_args[BOARD_DIM + 1];
  cpthread_t word_threads[BOARD_DIM + 1];

  if (num_threads == 1) {
    // Single-threaded: run sequentially in work order
    for (int i = 0; i < num_active_lengths; i++) {
      int len = sorted_lengths[i];
      word_args[len].words = words;
      word_args[len].wfl = &wmp->wfls[len];
      word_args[len].length = len;
      word_args[len].pairs = pairs_by_length[len];
      word_args[len].temp = temp_by_length[len];
      word_args[len].pair_count = pair_counts[len];
      word_args[len].scratch = &scratch[len];
      word_args[len].progress = progress;
      word_args[len].sem = NULL;
      build_words_and_extract_racks(&word_args[len]);
    }
  } else {
    // Multi-threaded: use semaphore to limit concurrent threads
    for (int i = 0; i < num_active_lengths; i++) {
      int len = sorted_lengths[i];
      word_args[len].words = words;
      word_args[len].wfl = &wmp->wfls[len];
      word_args[len].length = len;
      word_args[len].pairs = pairs_by_length[len];
      word_args[len].temp = temp_by_length[len];
      word_args[len].pair_count = pair_counts[len];
      word_args[len].scratch = &scratch[len];
      word_args[len].progress = progress;
      word_args[len].sem = &sem;
      thread_sem_acquire(&sem);
      cpthread_create(&word_threads[len], build_words_and_extract_racks,
                      &word_args[len]);
    }
    for (int i = 0; i < num_active_lengths; i++) {
      cpthread_join(word_threads[sorted_lengths[i]]);
    }
  }

  wmp_build_progress_set_stage(progress, WMP_BUILD_BLANKS, num_active_lengths);
  // Phase 2: Build blank entries in parallel (reusing scratch buffers)
  BlankBuildArg blank_args[BOARD_DIM + 1];
  cpthread_t blank_threads[BOARD_DIM + 1];

  if (num_threads == 1) {
    for (int i = 0; i < num_active_lengths; i++) {
      int len = sorted_lengths[i];
      blank_args[len].scratch = &scratch[len];
      blank_args[len].wfl = &wmp->wfls[len];
      blank_args[len].length = len;
      blank_args[len].progress = progress;
      blank_args[len].sem = NULL;
      build_blank_entries_direct(&blank_args[len]);
    }
  } else {
    for (int i = 0; i < num_active_lengths; i++) {
      int len = sorted_lengths[i];
      blank_args[len].scratch = &scratch[len];
      blank_args[len].wfl = &wmp->wfls[len];
      blank_args[len].length = len;
      blank_args[len].progress = progress;
      blank_args[len].sem = &sem;
      thread_sem_acquire(&sem);
      cpthread_create(&blank_threads[len], build_blank_entries_direct,
                      &blank_args[len]);
    }
    for (int i = 0; i < num_active_lengths; i++) {
      cpthread_join(blank_threads[sorted_lengths[i]]);
    }
  }

  wmp_build_progress_set_stage(progress, WMP_BUILD_DOUBLE_BLANKS,
                               num_active_lengths);
  // Phase 3: Build double-blank entries in parallel (reusing scratch buffers)
  DoubleBlankBuildArg dbl_args[BOARD_DIM + 1];
  cpthread_t dbl_threads[BOARD_DIM + 1];

  if (num_threads == 1) {
    for (int i = 0; i < num_active_lengths; i++) {
      int len = sorted_lengths[i];
      dbl_args[len].scratch = &scratch[len];
      dbl_args[len].wfl = &wmp->wfls[len];
      dbl_args[len].length = len;
      dbl_args[len].progress = progress;
      dbl_args[len].sem = NULL;
      build_double_blank_entries_direct(&dbl_args[len]);
    }
  } else {
    for (int i = 0; i < num_active_lengths; i++) {
      int len = sorted_lengths[i];
      dbl_args[len].scratch = &scratch[len];
      dbl_args[len].wfl = &wmp->wfls[len];
      dbl_args[len].length = len;
      dbl_args[len].progress = progress;
      dbl_args[len].sem = &sem;
      thread_sem_acquire(&sem);
      cpthread_create(&dbl_threads[len], build_double_blank_entries_direct,
                      &dbl_args[len]);
    }
    for (int i = 0; i < num_active_lengths; i++) {
      cpthread_join(dbl_threads[sorted_lengths[i]]);
    }
  }

  // Free scratch buffers
  for (int len = 2; len <= BOARD_DIM; len++) {
    free(scratch[len].scratch1);
    free(scratch[len].scratch2);
    free(scratch[len].bucket_counts);
    free(scratch[len].unique_racks);
    free(scratch[len].unique_word_counts);
  }

  if (wmp_build_progress_is_cancelled(progress)) {
    wmp_destroy(wmp);
    return NULL;
  }

  // Reduce per-length max_word_lookup_bytes computed during Phase 3
  uint32_t max_word_lookup_bytes = 0;
  for (int active_idx = 0; active_idx < num_active_lengths; active_idx++) {
    const int len = sorted_lengths[active_idx];
    if (dbl_args[len].max_word_lookup_bytes > max_word_lookup_bytes) {
      max_word_lookup_bytes = dbl_args[len].max_word_lookup_bytes;
    }
  }
  wmp->max_word_lookup_bytes = max_word_lookup_bytes;

  if (!build_index) {
    return wmp;
  }

  wmp_build_progress_set_stage(progress, WMP_BUILD_INDEXES, BOARD_DIM - 1);
  // Build runtime lookup indexes and Bloom filters in parallel (work-descending
  // order, followed by any empty lengths)
  int all_lengths[BOARD_DIM - 1];
  int num_all_lengths = 0;
  for (int active_idx = 0; active_idx < num_active_lengths; active_idx++) {
    all_lengths[num_all_lengths++] = sorted_lengths[active_idx];
  }
  for (int len = 2; len <= BOARD_DIM; len++) {
    if (num_words_by_length[len] == 0) {
      all_lengths[num_all_lengths++] = len;
    }
  }

  IndexBuildArg index_args[BOARD_DIM + 1];
  cpthread_t index_threads[BOARD_DIM + 1];

  if (num_threads == 1) {
    for (int len_idx = 0; len_idx < num_all_lengths; len_idx++) {
      const int len = all_lengths[len_idx];
      index_args[len].wfl = &wmp->wfls[len];
      index_args[len].progress = progress;
      index_args[len].sem = NULL;
      build_word_index_thread(&index_args[len]);
    }
  } else {
    for (int len_idx = 0; len_idx < num_all_lengths; len_idx++) {
      const int len = all_lengths[len_idx];
      index_args[len].wfl = &wmp->wfls[len];
      index_args[len].progress = progress;
      index_args[len].sem = &sem;
      thread_sem_acquire(&sem);
      cpthread_create(&index_threads[len], build_word_index_thread,
                      &index_args[len]);
    }
    for (int len_idx = 0; len_idx < num_all_lengths; len_idx++) {
      cpthread_join(index_threads[all_lengths[len_idx]]);
    }
  }

  if (wmp_build_progress_is_cancelled(progress)) {
    wmp_destroy(wmp);
    return NULL;
  }

  return wmp;
}

WMP *make_wmp_from_words(const DictionaryWordList *words,
                         const LetterDistribution *ld, int num_threads) {
  return make_wmp_from_words_with_options(words, ld, num_threads, NULL, true);
}

WMP *make_wmp_from_words_no_index(const DictionaryWordList *words,
                                  const LetterDistribution *ld,
                                  int num_threads) {
  return make_wmp_from_words_with_options(words, ld, num_threads, NULL, false);
}

static WMP *make_wmp_from_kwg_with_options(const KWG *kwg,
                                           const LetterDistribution *ld,
                                           int num_threads,
                                           WMPBuildProgress *progress,
                                           bool build_index) {
  wmp_build_progress_set_stage(progress, WMP_BUILD_WORD_LIST, 0);
  DictionaryWordList *words = dictionary_word_list_create();
  kwg_write_words(kwg, kwg_get_dawg_root_node_index(kwg), words, NULL);
  WMP *wmp = make_wmp_from_words_with_options(words, ld, num_threads, progress,
                                              build_index);
  dictionary_word_list_destroy(words);
  if (wmp) {
    wmp->kwg_hash = kwg_get_hash(kwg);
  }
  return wmp;
}

WMP *make_wmp_from_kwg_with_progress(const KWG *kwg,
                                     const LetterDistribution *ld,
                                     int num_threads,
                                     WMPBuildProgress *progress) {
  return make_wmp_from_kwg_with_options(kwg, ld, num_threads, progress, true);
}

WMP *make_wmp_from_kwg(const KWG *kwg, const LetterDistribution *ld,
                       int num_threads) {
  return make_wmp_from_kwg_with_progress(kwg, ld, num_threads, NULL);
}

WMP *make_wmp_from_kwg_no_index(const KWG *kwg, const LetterDistribution *ld,
                                int num_threads) {
  return make_wmp_from_kwg_with_options(kwg, ld, num_threads, NULL, false);
}
