#include "opening_book_builder.h"

#include "../compat/cpthread.h"
#include "../compat/cpthread_defs.h"
#include "../compat/memory_info.h"
#include "../def/rack_defs.h"
#include "../ent/game.h"
#include "../ent/kwg.h"
#include "../ent/letter_distribution.h"
#include "../ent/opening_book.h"
#include "../ent/opening_move.h"
#include "../ent/player.h"
#include "../ent/rack.h"
#include "../util/fnv.h"
#include "../util/io_util.h"
#include "../util/json.h"
#include "../util/string_util.h"
#include "opening_game.h"
#include <math.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define POOLED_FORMAT "magpie-pooled-openings"

enum {
  POOLED_VERSION = 1,
  BUILDER_BATCH_LINES = 4096,
  BUILDER_CHUNK_LINES = 32,
  BUILDER_READ_CHUNK_BYTES = 262144,
  BUILDER_MAX_THREADS = 64,
  BUILDER_PARALLEL_MIN_LINES = 64,
  BUILDER_MAX_SKIP_DEPTH = 8,
  BUILDER_MAX_RACK_BYTES = 64,
  BUILDER_MAX_PLAY_BYTES = 64,
  BUILDER_FAST_SIG_DIGITS = 15,
  BUILDER_FAST_FRAC_DIGITS = 15,
  MOVE_FIELD_MOVE = 1U << 0,
  MOVE_FIELD_SCORE = 1U << 1,
  MOVE_FIELD_ITERATIONS = 1U << 2,
  MOVE_FIELD_VOTES = 1U << 3,
  MOVE_FIELD_WIN_PCT = 1U << 4,
  MOVE_FIELD_UTILITY = 1U << 5,
  MOVE_FIELD_EQUITY = 1U << 6,
  MOVE_FIELD_PLIES = 1U << 7,
  MOVE_FIELDS_REQUIRED = (1U << 8) - 1U,
  RACK_FIELD_RACK = 1U << 0,
  RACK_FIELD_SIMS = 1U << 1,
  RACK_FIELD_TOP_VOTES = 1U << 2,
  RACK_FIELD_RUNNER_UP_VOTES = 1U << 3,
  RACK_FIELD_RANKED = 1U << 4,
  RACK_FIELD_MOVES = 1U << 5,
  RACK_FIELD_NO_CONSENSUS = 1U << 6,
  RACK_FIELDS_REQUIRED = (1U << 6) - 1U,
};

static const double builder_pow10[BUILDER_FAST_FRAC_DIGITS + 1] = {
    1e0,  1e1,  1e2,  1e3,  1e4,  1e5,  1e6,  1e7,
    1e8,  1e9,  1e10, 1e11, 1e12, 1e13, 1e14, 1e15,
};

// What building works through.
typedef struct BookBuilder {
  const char *filename;
  FILE *stream;
  char *line;
  size_t line_capacity;
  int line_number;
  uint64_t source_hash;
  char *settings;
  OpeningGame *opening_game;
  OpeningBookRanker ranker;
  OpeningBookRecord *records;
  OpeningBookInfo info;
} BookBuilder;

typedef struct BuilderBatch {
  char *arena;
  size_t arena_len;
  size_t arena_cap;
  size_t line_offsets[BUILDER_BATCH_LINES];
  int line_numbers[BUILDER_BATCH_LINES];
  uint32_t ranks[BUILDER_BATCH_LINES];
  uint8_t committed[BUILDER_BATCH_LINES];
  int count;
  uint32_t batch_id;
  _Atomic int next_idx;
  _Atomic int error_count;
} BuilderBatch;

typedef struct BuilderPool {
  const BookBuilder *builder;
  _Atomic uint32_t *seen_batch;
  BuilderBatch *batch;
  int num_helpers;
  cpthread_t threads[BUILDER_MAX_THREADS];
  cpthread_mutex_t mutex;
  cpthread_cond_t work_cond;
  cpthread_cond_t done_cond;
  int generation;
  int active_helpers;
  bool shutdown;
} BuilderPool;

static void builder_push_error(ErrorStack *error_stack,
                               const BookBuilder *builder, int line_number,
                               const char *message) {
  if (line_number > 0) {
    error_stack_push(error_stack, ERROR_STATUS_CONVERT_MALFORMED_OPENINGS,
                     get_formatted_string("pooled file %s, line %d: %s",
                                          builder->filename, line_number,
                                          message));
  } else {
    error_stack_push(
        error_stack, ERROR_STATUS_CONVERT_MALFORMED_OPENINGS,
        get_formatted_string("pooled file %s: %s", builder->filename, message));
  }
}

// Reads the next line into builder->line without its line end, adding it to
// the source hash. Returns false at the end of the file.
static bool builder_read_line(BookBuilder *builder) {
  const int64_t length = getline_ignore_carriage_return(
      &builder->line, &builder->line_capacity, builder->stream);
  if (length <= 0) {
    return false;
  }
  if (builder->line[length - 1] == '\n') {
    builder->line[length - 1] = '\0';
  }
  builder->line_number++;
  for (const char *byte = builder->line; *byte != '\0'; byte++) {
    builder->source_hash =
        fnv64a_step(builder->source_hash, (uint64_t)(uint8_t)*byte);
  }
  builder->source_hash = fnv64a_step(builder->source_hash, (uint64_t)'\n');
  return true;
}

// Reads the header line, loads the game it names, and allocates the records.
static void builder_read_header(BookBuilder *builder, const char *data_paths,
                                ErrorStack *error_stack) {
  if (!builder_read_line(builder)) {
    builder_push_error(error_stack, builder, 0, "it is empty");
    return;
  }
  const JsonValue *header = json_parse(builder->line, error_stack);
  if (!error_stack_is_empty(error_stack)) {
    builder_push_error(error_stack, builder, 1, "the header is not JSON");
    return;
  }
  const JsonValue *job = json_object_get(header, "job");
  const JsonValue *job_settings = json_object_get(job, "job");
  const JsonValue *opening_racks = json_object_get(job, "opening_racks");
  const char *format = json_get_string_or_null(header, "format");
  if (format == NULL || !strings_equal(format, POOLED_FORMAT) ||
      json_get_int_or(header, "version", 0) != POOLED_VERSION ||
      job_settings == NULL || opening_racks == NULL) {
    json_destroy(header);
    builder_push_error(error_stack, builder, 1,
                       "not a version 1 magpie-pooled-openings file");
    return;
  }
  const char *lexicon = json_get_string(header, "lexicon", error_stack);
  const char *ld_name =
      json_get_string(job_settings, "letter_distribution", error_stack);
  const char *layout = json_get_string(job_settings, "layout", error_stack);
  const char *variant = json_get_string(job_settings, "variant", error_stack);
  const int64_t bingo_bonus =
      json_get_int(job_settings, "bingo_bonus", error_stack);
  const int64_t rack_size =
      json_get_int(opening_racks, "rack_size", error_stack);
  const int64_t total_racks =
      json_get_int(opening_racks, "total_racks", error_stack);
  if (!error_stack_is_empty(error_stack)) {
    json_destroy(header);
    builder_push_error(error_stack, builder, 1,
                       "the header lacks a setting the book needs");
    return;
  }
  if (rack_size != RACK_SIZE) {
    char *message = get_formatted_string(
        "its racks have %lld tiles, but this build's have %d",
        (long long)rack_size, RACK_SIZE);
    json_destroy(header);
    builder_push_error(error_stack, builder, 1, message);
    free(message);
    return;
  }
  builder->opening_game =
      opening_game_create(data_paths, lexicon, ld_name, layout, variant,
                          (int)bingo_bonus, error_stack);
  json_destroy(header);
  if (!error_stack_is_empty(error_stack)) {
    return;
  }
  builder->settings = string_duplicate(builder->line);
  const Game *game = opening_game_get_game(builder->opening_game);
  opening_book_ranker_init(&builder->ranker, game_get_ld(game));
  const uint64_t num_racks =
      opening_book_ranker_get_num_racks(&builder->ranker);
  if (num_racks > UINT32_MAX || total_racks < 0 ||
      (uint64_t)total_racks > num_racks) {
    builder_push_error(error_stack, builder, 1,
                       "its total_racks is more than the full racks there are");
    return;
  }
  OpeningBookInfo *info = &builder->info;
  info->num_racks = (uint32_t)num_racks;
  info->num_present = (uint32_t)total_racks;
  info->kwg_hash = kwg_get_hash(player_get_kwg(game_get_player(game, 0)));
  info->layout_hash = opening_move_board_layout_hash(game_get_board(game));
  info->ld_hash = ld_get_content_fingerprint(game_get_ld(game));
  info->bingo_bonus = (int32_t)game_get_bingo_bonus(game);
  info->game_variant = (uint32_t)game_get_variant(game);
  builder->records = (OpeningBookRecord *)calloc_or_die(
      num_racks > 0 ? (size_t)num_racks : 1, sizeof(OpeningBookRecord));
}

// Reads an integer field of a rack line in [min, max].
static bool builder_get_int(const JsonValue *object, const char *key,
                            int64_t min, int64_t max, int64_t *value) {
  double number = 0.0;
  if (!json_number(json_object_get(object, key), &number) ||
      !(number >= (double)min && number <= (double)max) ||
      number != (double)(int64_t)number) {
    return false;
  }
  *value = (int64_t)number;
  return true;
}

// Reads one play of `rack` into `book_move` from a parsed JsonValue. Returns
// an error message, which the caller frees, or NULL.
static char *builder_read_move_json(const BookBuilder *builder,
                                    const Rack *rack,
                                    const JsonValue *move_json,
                                    OpeningBookMove *book_move,
                                    ErrorStack *error_stack) {
  const char *play = json_get_string_or_null(move_json, "move");
  if (play == NULL) {
    return string_duplicate("a play has no move");
  }
  if (!opening_game_encode_play_for_rack(builder->opening_game, rack, play,
                                         &book_move->move, error_stack)) {
    error_stack_reset(error_stack);
    return get_formatted_string("'%s' is not a legal play of the rack", play);
  }
  int64_t score = 0;
  int64_t iterations = 0;
  int64_t votes = 0;
  double win_pct = 0.0;
  double utility = 0.0;
  double equity = 0.0;
  const JsonValue *plies = json_object_get(move_json, "plies");
  if (!builder_get_int(move_json, "score", 0, OPENING_MOVE_MAX_SCORE, &score) ||
      !builder_get_int(move_json, "iterations", 1, UINT32_MAX, &iterations) ||
      !builder_get_int(move_json, "votes", 0, UINT8_MAX, &votes) ||
      !json_number(json_object_get(move_json, "win_pct"), &win_pct) ||
      !json_number(json_object_get(move_json, "utility"), &utility) ||
      !json_number(json_object_get(move_json, "equity"), &equity) ||
      !json_is_array(plies) || json_array_length(plies) != OPENING_BOOK_PLIES) {
    return get_formatted_string("'%s' lacks a statistic", play);
  }
  if (score != opening_move_get_score(&book_move->move)) {
    return get_formatted_string("'%s' scores %d, not %lld", play,
                                opening_move_get_score(&book_move->move),
                                (long long)score);
  }
  double ply_scores[OPENING_BOOK_PLIES];
  double ply_bingo_pcts[OPENING_BOOK_PLIES];
  for (int ply_idx = 0; ply_idx < OPENING_BOOK_PLIES; ply_idx++) {
    const JsonValue *ply = json_array_get(plies, ply_idx);
    if (!json_is_array(ply) || json_array_length(ply) != 2 ||
        !json_number(json_array_get(ply, 0), &ply_scores[ply_idx]) ||
        !json_number(json_array_get(ply, 1), &ply_bingo_pcts[ply_idx])) {
      return get_formatted_string("'%s' has a malformed ply", play);
    }
  }
  if (!opening_book_move_set_stats(book_move, (uint32_t)iterations, win_pct,
                                   utility, equity, ply_scores, ply_bingo_pcts,
                                   (int)votes)) {
    return get_formatted_string("'%s' has a statistic out of the book's range",
                                play);
  }
  return NULL;
}

// Parses a rack JSON object into `out_record` and `out_rank` without mutating
// `builder->records`. When `check_duplicate` is true, checks
// `builder->records[rank].num_moves != 0` right after ranking (matching the
// sequential error order). Returns an error message (caller frees) or NULL.
static char *builder_parse_rack_json(const BookBuilder *builder,
                                     const JsonValue *rack_json,
                                     OpeningBookRecord *out_record,
                                     uint32_t *out_rank, bool check_duplicate,
                                     ErrorStack *error_stack) {
  memset(out_record, 0, sizeof(*out_record));
  const char *rack_string = json_get_string_or_null(rack_json, "rack");
  if (rack_string == NULL) {
    return string_duplicate("a line has no rack");
  }
  Rack rack;
  if (!opening_game_parse_rack(builder->opening_game, rack_string, &rack)) {
    return get_formatted_string("'%s' is not a full rack", rack_string);
  }
  uint32_t rank = 0;
  if (!opening_book_ranker_rank(&builder->ranker, &rack, &rank)) {
    return get_formatted_string("'%s' is not a full rack", rack_string);
  }
  *out_rank = rank;
  if (check_duplicate && builder->records[rank].num_moves != 0) {
    return get_formatted_string("%s is given twice", rack_string);
  }
  const JsonValue *moves = json_object_get(rack_json, "moves");
  const int num_moves = json_is_array(moves) ? json_array_length(moves) : 0;
  int64_t sims = 0;
  int64_t top_votes = 0;
  int64_t runner_up_votes = 0;
  int64_t ranked = 0;
  if (num_moves < 1 || num_moves > OPENING_BOOK_MOVES_PER_RACK ||
      !builder_get_int(rack_json, "sims", 1, UINT8_MAX, &sims) ||
      !builder_get_int(rack_json, "top_votes", 0, UINT8_MAX, &top_votes) ||
      !builder_get_int(rack_json, "runner_up_votes", 0, UINT8_MAX,
                       &runner_up_votes) ||
      !builder_get_int(rack_json, "ranked", 0, UINT16_MAX, &ranked)) {
    return get_formatted_string(
        "%s needs 1 to %d plays and its sims, votes and ranked count",
        rack_string, OPENING_BOOK_MOVES_PER_RACK);
  }
  for (int move_idx = 0; move_idx < num_moves; move_idx++) {
    char *message = builder_read_move_json(
        builder, &rack, json_array_get(moves, move_idx),
        &out_record->moves[move_idx], error_stack);
    if (message != NULL) {
      memset(out_record, 0, sizeof(*out_record));
      char *with_rack = get_formatted_string("%s: %s", rack_string, message);
      free(message);
      return with_rack;
    }
  }
  out_record->num_sims = (uint8_t)sims;
  out_record->top_votes = (uint8_t)top_votes;
  out_record->runner_up_votes = (uint8_t)runner_up_votes;
  out_record->flags = json_get_bool_or(rack_json, "no_consensus", false)
                          ? OPENING_BOOK_FLAG_NO_CONSENSUS
                          : 0;
  out_record->num_ranked[0] = (uint8_t)(ranked & 0xFF);
  out_record->num_ranked[1] = (uint8_t)(ranked >> 8);
  out_record->num_moves = (uint8_t)num_moves;
  return NULL;
}

// --- Zero-alloc streaming JSONL rack-line parser ----------------------------

static inline const char *json_skip_ws(const char *cursor) {
  while (*cursor == ' ' || *cursor == '\t' || *cursor == '\r' ||
         *cursor == '\n') {
    cursor++;
  }
  return cursor;
}

// Parses a JSON string with no escape sequences or control characters.
static bool json_parse_plain_string(const char **cursor_ptr,
                                    const char **start_out, size_t *len_out) {
  const char *cursor = *cursor_ptr;
  if (*cursor != '"') {
    return false;
  }
  cursor++;
  const char *start = cursor;
  while (*cursor != '"') {
    const unsigned char ch = (unsigned char)*cursor;
    if (ch < 0x20 || ch == '\\') {
      return false;
    }
    cursor++;
  }
  *start_out = start;
  *len_out = (size_t)(cursor - start);
  *cursor_ptr = cursor + 1;
  return true;
}

// Parses a non-negative plain decimal integer in [min_val, max_val].
static bool json_parse_uint64_range(const char **cursor_ptr, uint64_t min_val,
                                    uint64_t max_val, uint64_t *val_out) {
  const char *cursor = *cursor_ptr;
  if (*cursor < '0' || *cursor > '9') {
    return false;
  }
  if (*cursor == '0' && cursor[1] >= '0' && cursor[1] <= '9') {
    return false;
  }
  uint64_t val = 0;
  while (*cursor >= '0' && *cursor <= '9') {
    const uint64_t digit = (uint64_t)(*cursor - '0');
    if (val > (UINT64_MAX - digit) / 10U) {
      return false;
    }
    val = val * 10U + digit;
    cursor++;
  }
  if (*cursor == '.' || *cursor == 'e' || *cursor == 'E') {
    return false;
  }
  if (val < min_val || val > max_val) {
    return false;
  }
  *val_out = val;
  *cursor_ptr = cursor;
  return true;
}

// Parses a JSON number into `val_out` with bit-exact IEEE-754 parity with
// strtod and zero heap allocations.
static bool json_parse_double_fast(const char **cursor_ptr, double *val_out) {
  const char *start = *cursor_ptr;
  const char *cursor = start;
  bool neg = false;
  if (*cursor == '-') {
    neg = true;
    cursor++;
  }
  if (*cursor < '0' || *cursor > '9') {
    return false;
  }
  uint64_t mantissa = 0;
  int sig_digits = 0;
  int frac_digits = 0;
  bool has_exp = false;
  if (*cursor == '0') {
    cursor++;
    if (*cursor >= '0' && *cursor <= '9') {
      return false;
    }
  } else {
    while (*cursor >= '0' && *cursor <= '9') {
      const uint64_t digit = (uint64_t)(*cursor - '0');
      if (sig_digits < BUILDER_FAST_SIG_DIGITS) {
        mantissa = mantissa * 10U + digit;
      }
      sig_digits++;
      cursor++;
    }
  }
  if (*cursor == '.') {
    cursor++;
    if (*cursor < '0' || *cursor > '9') {
      return false;
    }
    while (*cursor >= '0' && *cursor <= '9') {
      const uint64_t digit = (uint64_t)(*cursor - '0');
      if (sig_digits > 0 || digit != 0) {
        if (sig_digits < BUILDER_FAST_SIG_DIGITS) {
          mantissa = mantissa * 10U + digit;
        }
        sig_digits++;
      }
      frac_digits++;
      cursor++;
    }
  }
  if (*cursor == 'e' || *cursor == 'E') {
    has_exp = true;
    cursor++;
    if (*cursor == '+' || *cursor == '-') {
      cursor++;
    }
    if (*cursor < '0' || *cursor > '9') {
      return false;
    }
    while (*cursor >= '0' && *cursor <= '9') {
      cursor++;
    }
  }

  double value = 0.0;
  if (!has_exp && sig_digits <= BUILDER_FAST_SIG_DIGITS &&
      frac_digits <= BUILDER_FAST_FRAC_DIGITS) {
    value = (double)mantissa / builder_pow10[frac_digits];
    if (neg) {
      value = -value;
    }
  } else {
    char *end = NULL;
    value = strtod(start, &end);
    if (end != cursor || !isfinite(value)) {
      return false;
    }
  }
  *val_out = value;
  *cursor_ptr = cursor;
  return true;
}

static bool json_skip_value(const char **cursor_ptr, int depth) {
  if (depth > BUILDER_MAX_SKIP_DEPTH) {
    return false;
  }
  const char *cursor = json_skip_ws(*cursor_ptr);
  const char ch = *cursor;
  if (ch == '"') {
    const char *str_start = NULL;
    size_t str_len = 0;
    if (!json_parse_plain_string(&cursor, &str_start, &str_len)) {
      return false;
    }
    *cursor_ptr = cursor;
    return true;
  }
  if (ch == '-' || (ch >= '0' && ch <= '9')) {
    double unused = 0.0;
    if (!json_parse_double_fast(&cursor, &unused)) {
      return false;
    }
    *cursor_ptr = cursor;
    return true;
  }
  if (strncmp(cursor, "true", 4) == 0) {
    *cursor_ptr = cursor + 4;
    return true;
  }
  if (strncmp(cursor, "false", 5) == 0) {
    *cursor_ptr = cursor + 5;
    return true;
  }
  if (strncmp(cursor, "null", 4) == 0) {
    *cursor_ptr = cursor + 4;
    return true;
  }
  if (ch == '[') {
    cursor = json_skip_ws(cursor + 1);
    if (*cursor == ']') {
      *cursor_ptr = cursor + 1;
      return true;
    }
    while (true) {
      if (!json_skip_value(&cursor, depth + 1)) {
        return false;
      }
      cursor = json_skip_ws(cursor);
      if (*cursor == ']') {
        *cursor_ptr = cursor + 1;
        return true;
      }
      if (*cursor != ',') {
        return false;
      }
      cursor++;
    }
  }
  if (ch == '{') {
    cursor = json_skip_ws(cursor + 1);
    if (*cursor == '}') {
      *cursor_ptr = cursor + 1;
      return true;
    }
    while (true) {
      cursor = json_skip_ws(cursor);
      const char *key_start = NULL;
      size_t key_len = 0;
      if (!json_parse_plain_string(&cursor, &key_start, &key_len)) {
        return false;
      }
      cursor = json_skip_ws(cursor);
      if (*cursor != ':') {
        return false;
      }
      cursor++;
      if (!json_skip_value(&cursor, depth + 1)) {
        return false;
      }
      cursor = json_skip_ws(cursor);
      if (*cursor == '}') {
        *cursor_ptr = cursor + 1;
        return true;
      }
      if (*cursor != ',') {
        return false;
      }
      cursor++;
    }
  }
  return false;
}

static bool json_key_equals(const char *key, size_t key_len,
                            const char *literal, size_t literal_len) {
  return key_len == literal_len && memcmp(key, literal, literal_len) == 0;
}

static bool builder_parse_move_fast(const BookBuilder *builder,
                                    const Rack *rack, const char **cursor_ptr,
                                    OpeningBookMove *book_move,
                                    ErrorStack *error_stack) {
  const char *cursor = json_skip_ws(*cursor_ptr);
  if (*cursor != '{') {
    return false;
  }
  cursor = json_skip_ws(cursor + 1);
  if (*cursor == '}') {
    return false;
  }

  unsigned int seen_mask = 0;
  char play_buf[BUILDER_MAX_PLAY_BYTES];
  uint64_t score = 0;
  uint64_t iterations = 0;
  uint64_t votes = 0;
  double win_pct = 0.0;
  double utility = 0.0;
  double equity = 0.0;
  double ply_scores[OPENING_BOOK_PLIES];
  double ply_bingo_pcts[OPENING_BOOK_PLIES];

  while (true) {
    const char *key = NULL;
    size_t key_len = 0;
    if (!json_parse_plain_string(&cursor, &key, &key_len)) {
      return false;
    }
    cursor = json_skip_ws(cursor);
    if (*cursor != ':') {
      return false;
    }
    cursor = json_skip_ws(cursor + 1);

    if (json_key_equals(key, key_len, "move", 4)) {
      if ((seen_mask & MOVE_FIELD_MOVE) != 0) {
        return false;
      }
      const char *play_start = NULL;
      size_t play_len = 0;
      if (!json_parse_plain_string(&cursor, &play_start, &play_len) ||
          play_len >= sizeof(play_buf)) {
        return false;
      }
      memcpy(play_buf, play_start, play_len);
      play_buf[play_len] = '\0';
      seen_mask |= MOVE_FIELD_MOVE;
    } else if (json_key_equals(key, key_len, "score", 5)) {
      if ((seen_mask & MOVE_FIELD_SCORE) != 0 ||
          !json_parse_uint64_range(&cursor, 0, OPENING_MOVE_MAX_SCORE,
                                   &score)) {
        return false;
      }
      seen_mask |= MOVE_FIELD_SCORE;
    } else if (json_key_equals(key, key_len, "iterations", 10)) {
      if ((seen_mask & MOVE_FIELD_ITERATIONS) != 0 ||
          !json_parse_uint64_range(&cursor, 1, UINT32_MAX, &iterations)) {
        return false;
      }
      seen_mask |= MOVE_FIELD_ITERATIONS;
    } else if (json_key_equals(key, key_len, "votes", 5)) {
      if ((seen_mask & MOVE_FIELD_VOTES) != 0 ||
          !json_parse_uint64_range(&cursor, 0, UINT8_MAX, &votes)) {
        return false;
      }
      seen_mask |= MOVE_FIELD_VOTES;
    } else if (json_key_equals(key, key_len, "win_pct", 7)) {
      if ((seen_mask & MOVE_FIELD_WIN_PCT) != 0 ||
          !json_parse_double_fast(&cursor, &win_pct)) {
        return false;
      }
      seen_mask |= MOVE_FIELD_WIN_PCT;
    } else if (json_key_equals(key, key_len, "utility", 7)) {
      if ((seen_mask & MOVE_FIELD_UTILITY) != 0 ||
          !json_parse_double_fast(&cursor, &utility)) {
        return false;
      }
      seen_mask |= MOVE_FIELD_UTILITY;
    } else if (json_key_equals(key, key_len, "equity", 6)) {
      if ((seen_mask & MOVE_FIELD_EQUITY) != 0 ||
          !json_parse_double_fast(&cursor, &equity)) {
        return false;
      }
      seen_mask |= MOVE_FIELD_EQUITY;
    } else if (json_key_equals(key, key_len, "plies", 5)) {
      if ((seen_mask & MOVE_FIELD_PLIES) != 0 || *cursor != '[') {
        return false;
      }
      cursor = json_skip_ws(cursor + 1);
      for (int ply_idx = 0; ply_idx < OPENING_BOOK_PLIES; ply_idx++) {
        if (ply_idx > 0) {
          if (*cursor != ',') {
            return false;
          }
          cursor = json_skip_ws(cursor + 1);
        }
        if (*cursor != '[') {
          return false;
        }
        cursor = json_skip_ws(cursor + 1);
        if (!json_parse_double_fast(&cursor, &ply_scores[ply_idx])) {
          return false;
        }
        cursor = json_skip_ws(cursor);
        if (*cursor != ',') {
          return false;
        }
        cursor = json_skip_ws(cursor + 1);
        if (!json_parse_double_fast(&cursor, &ply_bingo_pcts[ply_idx])) {
          return false;
        }
        cursor = json_skip_ws(cursor);
        if (*cursor != ']') {
          return false;
        }
        cursor = json_skip_ws(cursor + 1);
      }
      if (*cursor != ']') {
        return false;
      }
      cursor++;
      seen_mask |= MOVE_FIELD_PLIES;
    } else {
      if (!json_skip_value(&cursor, 1)) {
        return false;
      }
    }

    cursor = json_skip_ws(cursor);
    if (*cursor == '}') {
      cursor++;
      break;
    }
    if (*cursor != ',') {
      return false;
    }
    cursor = json_skip_ws(cursor + 1);
  }

  if ((seen_mask & MOVE_FIELDS_REQUIRED) != MOVE_FIELDS_REQUIRED) {
    return false;
  }
  if (!opening_game_encode_play_for_rack(builder->opening_game, rack, play_buf,
                                         &book_move->move, error_stack)) {
    error_stack_reset(error_stack);
    return false;
  }
  if ((uint64_t)opening_move_get_score(&book_move->move) != score) {
    return false;
  }
  if (!opening_book_move_set_stats(book_move, (uint32_t)iterations, win_pct,
                                   utility, equity, ply_scores, ply_bingo_pcts,
                                   (int)votes)) {
    return false;
  }
  *cursor_ptr = cursor;
  return true;
}

// Fast zero-alloc streaming parser for a pooled-opening JSONL rack line.
// Returns true on full success; returns false on any unexpected syntax, escape,
// or validation error so the caller falls back cleanly to json_parse.
static bool builder_parse_rack_line_fast(const BookBuilder *builder,
                                         const char *line,
                                         OpeningBookRecord *out_record,
                                         uint32_t *out_rank,
                                         ErrorStack *error_stack) {
  memset(out_record, 0, sizeof(*out_record));
  const char *cursor = json_skip_ws(line);
  if (*cursor != '{') {
    return false;
  }
  cursor = json_skip_ws(cursor + 1);
  if (*cursor == '}') {
    return false;
  }

  unsigned int seen_mask = 0;
  Rack rack;
  uint32_t rank = 0;
  uint64_t sims = 0;
  uint64_t top_votes = 0;
  uint64_t runner_up_votes = 0;
  uint64_t ranked = 0;
  int num_moves = 0;
  bool no_consensus = false;

  while (true) {
    const char *key = NULL;
    size_t key_len = 0;
    if (!json_parse_plain_string(&cursor, &key, &key_len)) {
      return false;
    }
    cursor = json_skip_ws(cursor);
    if (*cursor != ':') {
      return false;
    }
    cursor = json_skip_ws(cursor + 1);

    if (json_key_equals(key, key_len, "rack", 4)) {
      if ((seen_mask & RACK_FIELD_RACK) != 0) {
        return false;
      }
      const char *rack_start = NULL;
      size_t rack_len = 0;
      char rack_buf[BUILDER_MAX_RACK_BYTES];
      if (!json_parse_plain_string(&cursor, &rack_start, &rack_len) ||
          rack_len >= sizeof(rack_buf)) {
        return false;
      }
      memcpy(rack_buf, rack_start, rack_len);
      rack_buf[rack_len] = '\0';
      if (!opening_game_parse_rack(builder->opening_game, rack_buf, &rack) ||
          !opening_book_ranker_rank(&builder->ranker, &rack, &rank)) {
        return false;
      }
      seen_mask |= RACK_FIELD_RACK;
    } else if (json_key_equals(key, key_len, "sims", 4)) {
      if ((seen_mask & RACK_FIELD_SIMS) != 0 ||
          !json_parse_uint64_range(&cursor, 1, UINT8_MAX, &sims)) {
        return false;
      }
      seen_mask |= RACK_FIELD_SIMS;
    } else if (json_key_equals(key, key_len, "top_votes", 9)) {
      if ((seen_mask & RACK_FIELD_TOP_VOTES) != 0 ||
          !json_parse_uint64_range(&cursor, 0, UINT8_MAX, &top_votes)) {
        return false;
      }
      seen_mask |= RACK_FIELD_TOP_VOTES;
    } else if (json_key_equals(key, key_len, "runner_up_votes", 15)) {
      if ((seen_mask & RACK_FIELD_RUNNER_UP_VOTES) != 0 ||
          !json_parse_uint64_range(&cursor, 0, UINT8_MAX, &runner_up_votes)) {
        return false;
      }
      seen_mask |= RACK_FIELD_RUNNER_UP_VOTES;
    } else if (json_key_equals(key, key_len, "ranked", 6)) {
      if ((seen_mask & RACK_FIELD_RANKED) != 0 ||
          !json_parse_uint64_range(&cursor, 0, UINT16_MAX, &ranked)) {
        return false;
      }
      seen_mask |= RACK_FIELD_RANKED;
    } else if (json_key_equals(key, key_len, "no_consensus", 12)) {
      if ((seen_mask & RACK_FIELD_NO_CONSENSUS) != 0) {
        return false;
      }
      if (strncmp(cursor, "true", 4) == 0) {
        no_consensus = true;
        cursor += 4;
      } else if (strncmp(cursor, "false", 5) == 0) {
        no_consensus = false;
        cursor += 5;
      } else if (strncmp(cursor, "null", 4) == 0) {
        no_consensus = false;
        cursor += 4;
      } else {
        return false;
      }
      seen_mask |= RACK_FIELD_NO_CONSENSUS;
    } else if (json_key_equals(key, key_len, "moves", 5)) {
      if ((seen_mask & RACK_FIELD_MOVES) != 0 ||
          (seen_mask & RACK_FIELD_RACK) == 0 || *cursor != '[') {
        return false;
      }
      cursor = json_skip_ws(cursor + 1);
      if (*cursor == ']') {
        return false;
      }
      while (true) {
        if (num_moves >= OPENING_BOOK_MOVES_PER_RACK) {
          return false;
        }
        if (!builder_parse_move_fast(builder, &rack, &cursor,
                                     &out_record->moves[num_moves],
                                     error_stack)) {
          return false;
        }
        num_moves++;
        cursor = json_skip_ws(cursor);
        if (*cursor == ']') {
          cursor++;
          break;
        }
        if (*cursor != ',') {
          return false;
        }
        cursor = json_skip_ws(cursor + 1);
      }
      seen_mask |= RACK_FIELD_MOVES;
    } else {
      if (!json_skip_value(&cursor, 1)) {
        return false;
      }
    }

    cursor = json_skip_ws(cursor);
    if (*cursor == '}') {
      cursor++;
      break;
    }
    if (*cursor != ',') {
      return false;
    }
    cursor = json_skip_ws(cursor + 1);
  }

  cursor = json_skip_ws(cursor);
  if (*cursor != '\0' ||
      (seen_mask & RACK_FIELDS_REQUIRED) != RACK_FIELDS_REQUIRED ||
      num_moves < 1) {
    return false;
  }

  out_record->num_sims = (uint8_t)sims;
  out_record->top_votes = (uint8_t)top_votes;
  out_record->runner_up_votes = (uint8_t)runner_up_votes;
  out_record->flags = no_consensus ? OPENING_BOOK_FLAG_NO_CONSENSUS : 0;
  out_record->num_ranked[0] = (uint8_t)(ranked & 0xFF);
  out_record->num_ranked[1] = (uint8_t)(ranked >> 8);
  out_record->num_moves = (uint8_t)num_moves;
  *out_rank = rank;
  return true;
}

// Processes a single batch slice in parallel. Writes validated records directly
// to `builder->records[rank]` using atomic `seen_batch[rank]` CAS.
static void builder_run_batch_worker(const BookBuilder *builder,
                                     _Atomic uint32_t *seen_batch,
                                     BuilderBatch *batch) {
  ErrorStack *worker_errors = error_stack_create();
  const int count = batch->count;
  const uint32_t batch_id = batch->batch_id;
  while (true) {
    const int start_idx = atomic_fetch_add_explicit(
        &batch->next_idx, BUILDER_CHUNK_LINES, memory_order_relaxed);
    if (start_idx >= count) {
      break;
    }
    const int end_idx = start_idx + BUILDER_CHUNK_LINES < count
                            ? start_idx + BUILDER_CHUNK_LINES
                            : count;
    for (int item_idx = start_idx; item_idx < end_idx; item_idx++) {
      const char *line = batch->arena + batch->line_offsets[item_idx];
      OpeningBookRecord local_record;
      uint32_t rank = 0;
      bool parsed = builder_parse_rack_line_fast(builder, line, &local_record,
                                                 &rank, worker_errors);
      if (!parsed) {
        const JsonValue *rack_json = json_parse(line, worker_errors);
        if (error_stack_is_empty(worker_errors)) {
          char *message =
              builder_parse_rack_json(builder, rack_json, &local_record, &rank,
                                      false, worker_errors);
          json_destroy(rack_json);
          if (message == NULL) {
            parsed = true;
          } else {
            free(message);
          }
        } else {
          error_stack_reset(worker_errors);
        }
      }
      if (!parsed) {
        batch->committed[item_idx] = 0;
        atomic_fetch_add_explicit(&batch->error_count, 1, memory_order_relaxed);
        continue;
      }
      uint32_t expected = 0;
      if (atomic_compare_exchange_strong_explicit(
              &seen_batch[rank], &expected, batch_id, memory_order_acq_rel,
              memory_order_acquire)) {
        builder->records[rank] = local_record;
        batch->ranks[item_idx] = rank;
        batch->committed[item_idx] = 1;
      } else {
        batch->committed[item_idx] = 0;
        atomic_fetch_add_explicit(&batch->error_count, 1, memory_order_relaxed);
      }
    }
  }
  error_stack_destroy(worker_errors);
}

static void *builder_pool_worker_main(void *arg) {
  BuilderPool *pool = (BuilderPool *)arg;
  int seen_generation = 0;
  while (true) {
    cpthread_mutex_lock(&pool->mutex);
    while (!pool->shutdown && pool->generation == seen_generation) {
      cpthread_cond_wait(&pool->work_cond, &pool->mutex);
    }
    if (pool->shutdown) {
      cpthread_mutex_unlock(&pool->mutex);
      break;
    }
    seen_generation = pool->generation;
    BuilderBatch *batch = pool->batch;
    cpthread_mutex_unlock(&pool->mutex);

    builder_run_batch_worker(pool->builder, pool->seen_batch, batch);

    cpthread_mutex_lock(&pool->mutex);
    pool->active_helpers--;
    if (pool->active_helpers == 0) {
      cpthread_cond_signal(&pool->done_cond);
    }
    cpthread_mutex_unlock(&pool->mutex);
  }
  return NULL;
}

static void builder_pool_init(BuilderPool *pool, const BookBuilder *builder,
                              _Atomic uint32_t *seen_batch, int num_threads) {
  memset(pool, 0, sizeof(*pool));
  pool->builder = builder;
  pool->seen_batch = seen_batch;
  int clamped = num_threads;
  if (clamped < 1) {
    clamped = 1;
  } else if (clamped > BUILDER_MAX_THREADS) {
    clamped = BUILDER_MAX_THREADS;
  }
  pool->num_helpers = clamped - 1;
  if (pool->num_helpers > 0) {
    cpthread_mutex_init(&pool->mutex);
    cpthread_cond_init(&pool->work_cond);
    cpthread_cond_init(&pool->done_cond);
    for (int thread_idx = 0; thread_idx < pool->num_helpers; thread_idx++) {
      cpthread_create(&pool->threads[thread_idx], builder_pool_worker_main,
                      pool);
    }
  }
}

static void builder_pool_shutdown(BuilderPool *pool) {
  if (pool->num_helpers <= 0) {
    return;
  }
  cpthread_mutex_lock(&pool->mutex);
  pool->shutdown = true;
  cpthread_cond_broadcast(&pool->work_cond);
  cpthread_mutex_unlock(&pool->mutex);
  for (int thread_idx = 0; thread_idx < pool->num_helpers; thread_idx++) {
    cpthread_join(pool->threads[thread_idx]);
  }
}

static void builder_pool_run_batch(BuilderPool *pool, BuilderBatch *batch) {
  atomic_store_explicit(&batch->next_idx, 0, memory_order_relaxed);
  atomic_store_explicit(&batch->error_count, 0, memory_order_relaxed);
  if (pool->num_helpers <= 0 || batch->count < BUILDER_PARALLEL_MIN_LINES) {
    builder_run_batch_worker(pool->builder, pool->seen_batch, batch);
    return;
  }
  cpthread_mutex_lock(&pool->mutex);
  pool->batch = batch;
  pool->active_helpers = pool->num_helpers;
  pool->generation++;
  cpthread_cond_broadcast(&pool->work_cond);
  cpthread_mutex_unlock(&pool->mutex);

  builder_run_batch_worker(pool->builder, pool->seen_batch, batch);

  cpthread_mutex_lock(&pool->mutex);
  while (pool->active_helpers > 0) {
    cpthread_cond_wait(&pool->done_cond, &pool->mutex);
  }
  cpthread_mutex_unlock(&pool->mutex);
}

typedef struct BuilderStreamReader {
  char *carry;
  size_t carry_len;
  size_t carry_cap;
  bool eof;
} BuilderStreamReader;

static void builder_batch_ensure_arena(BuilderBatch *batch, size_t needed) {
  if (needed <= batch->arena_cap) {
    return;
  }
  size_t new_cap =
      batch->arena_cap > 0 ? batch->arena_cap * 2 : BUILDER_READ_CHUNK_BYTES * 4;
  while (new_cap < needed) {
    new_cap *= 2;
  }
  batch->arena = (char *)realloc_or_die(batch->arena, new_cap);
  batch->arena_cap = new_cap;
}

// Reads up to BUILDER_BATCH_LINES non-empty lines directly from
// `builder->stream` into `batch->arena`, updating `builder->line_number` and
// `builder->source_hash` sequentially to match `builder_read_line` identically.
static void builder_read_batch(BookBuilder *builder,
                               BuilderStreamReader *reader,
                               BuilderBatch *batch) {
  batch->count = 0;
  batch->arena_len = 0;
  if (reader->carry_len > 0) {
    builder_batch_ensure_arena(batch, reader->carry_len + 1);
    memcpy(batch->arena, reader->carry, reader->carry_len);
    batch->arena_len = reader->carry_len;
    reader->carry_len = 0;
  }
  size_t scan_pos = 0;
  uint64_t source_hash = builder->source_hash;
  int line_number = builder->line_number;

  while (batch->count < BUILDER_BATCH_LINES) {
    char *newline =
        scan_pos < batch->arena_len
            ? (char *)memchr(batch->arena + scan_pos, '\n',
                             batch->arena_len - scan_pos)
            : NULL;
    while (newline != NULL && batch->count < BUILDER_BATCH_LINES) {
      const size_t nl_pos = (size_t)(newline - batch->arena);
      const size_t line_start = scan_pos;
      size_t line_end = nl_pos;
      if (line_end > line_start && batch->arena[line_end - 1] == '\r') {
        line_end--;
      }
      batch->arena[line_end] = '\0';
      line_number++;
      for (const char *byte = batch->arena + line_start; *byte != '\0';
           byte++) {
        source_hash = fnv64a_step(source_hash, (uint64_t)(uint8_t)*byte);
      }
      source_hash = fnv64a_step(source_hash, (uint64_t)'\n');
      if (batch->arena[line_start] != '\0') {
        batch->line_offsets[batch->count] = line_start;
        batch->line_numbers[batch->count] = line_number;
        batch->count++;
      }
      scan_pos = nl_pos + 1;
      newline = scan_pos < batch->arena_len
                    ? (char *)memchr(batch->arena + scan_pos, '\n',
                                     batch->arena_len - scan_pos)
                    : NULL;
    }
    if (batch->count >= BUILDER_BATCH_LINES) {
      break;
    }
    if (reader->eof) {
      if (scan_pos < batch->arena_len) {
        const size_t line_start = scan_pos;
        size_t line_end = batch->arena_len;
        if (batch->arena[line_end - 1] == '\r') {
          line_end--;
        }
        if (line_end > line_start) {
          builder_batch_ensure_arena(batch, line_end + 1);
          batch->arena[line_end] = '\0';
          line_number++;
          for (const char *byte = batch->arena + line_start; *byte != '\0';
               byte++) {
            source_hash = fnv64a_step(source_hash, (uint64_t)(uint8_t)*byte);
          }
          source_hash = fnv64a_step(source_hash, (uint64_t)'\n');
          if (batch->arena[line_start] != '\0') {
            batch->line_offsets[batch->count] = line_start;
            batch->line_numbers[batch->count] = line_number;
            batch->count++;
          }
        }
        scan_pos = batch->arena_len;
      }
      break;
    }
    builder_batch_ensure_arena(batch,
                               batch->arena_len + BUILDER_READ_CHUNK_BYTES + 1);
    const size_t nread = fread(batch->arena + batch->arena_len, 1,
                               BUILDER_READ_CHUNK_BYTES, builder->stream);
    if (nread == 0) {
      reader->eof = true;
    } else {
      batch->arena_len += nread;
    }
  }

  const size_t leftover = batch->arena_len - scan_pos;
  if (leftover > 0) {
    if (leftover > reader->carry_cap) {
      reader->carry = (char *)realloc_or_die(reader->carry, leftover);
      reader->carry_cap = leftover;
    }
    memcpy(reader->carry, batch->arena + scan_pos, leftover);
    reader->carry_len = leftover;
  }
  builder->source_hash = source_hash;
  builder->line_number = line_number;
}

// Replays a batch sequentially in line order after a worker reported an error
// or duplicate, guaranteeing deterministic reporting of the lowest line_number
// with identical messages to sequential execution.
static void builder_replay_batch_error(BookBuilder *builder,
                                       _Atomic uint32_t *seen_batch,
                                       const BuilderBatch *batch,
                                       ErrorStack *error_stack) {
  for (int item_idx = 0; item_idx < batch->count; item_idx++) {
    if (batch->committed[item_idx] != 0) {
      const uint32_t rank = batch->ranks[item_idx];
      atomic_store_explicit(&seen_batch[rank], 0, memory_order_relaxed);
      memset(&builder->records[rank], 0, sizeof(OpeningBookRecord));
    }
  }
  for (int item_idx = 0; item_idx < batch->count; item_idx++) {
    const char *line = batch->arena + batch->line_offsets[item_idx];
    const int line_number = batch->line_numbers[item_idx];
    const JsonValue *rack_json = json_parse(line, error_stack);
    if (!error_stack_is_empty(error_stack)) {
      builder_push_error(error_stack, builder, line_number, "not JSON");
      return;
    }
    OpeningBookRecord local_record;
    uint32_t rank = 0;
    char *message = builder_parse_rack_json(builder, rack_json, &local_record,
                                            &rank, true, error_stack);
    json_destroy(rack_json);
    if (message != NULL) {
      builder_push_error(error_stack, builder, line_number, message);
      free(message);
      return;
    }
    builder->records[rank] = local_record;
    atomic_store_explicit(&seen_batch[rank], batch->batch_id,
                          memory_order_relaxed);
  }
}

// Reads every rack line in parallel batches. Returns how many there were.
static int builder_read_racks(BookBuilder *builder, ErrorStack *error_stack) {
  const size_t num_racks_slots =
      builder->info.num_racks > 0 ? (size_t)builder->info.num_racks : 1;
  _Atomic uint32_t *seen_batch =
      (_Atomic uint32_t *)calloc_or_die(num_racks_slots, sizeof(*seen_batch));
  BuilderBatch *batch = (BuilderBatch *)calloc_or_die(1, sizeof(*batch));

  int num_threads = 1;
  if (builder->info.num_present >= BUILDER_PARALLEL_MIN_LINES) {
    num_threads = get_num_cores();
    if (num_threads < 1) {
      num_threads = 1;
    }
  }
  BuilderPool pool;
  builder_pool_init(&pool, builder, seen_batch, num_threads);

  BuilderStreamReader reader;
  memset(&reader, 0, sizeof(reader));
  int num_racks = 0;
  uint32_t batch_id = 0;
  while (error_stack_is_empty(error_stack)) {
    builder_read_batch(builder, &reader, batch);
    if (batch->count == 0) {
      break;
    }
    batch_id++;
    batch->batch_id = batch_id;
    builder_pool_run_batch(&pool, batch);
    if (atomic_load_explicit(&batch->error_count, memory_order_relaxed) != 0) {
      builder_replay_batch_error(builder, seen_batch, batch, error_stack);
      break;
    }
    num_racks += batch->count;
  }

  builder_pool_shutdown(&pool);
  free(reader.carry);
  free(batch->arena);
  free(batch);
  free(seen_batch);
  return num_racks;
}

int opening_book_build(const char *data_paths, const char *pooled_filename,
                       const char *book_filename, ErrorStack *error_stack) {
  BookBuilder builder;
  memset(&builder, 0, sizeof(builder));
  builder.filename = pooled_filename;
  builder.source_hash = FNV_64_OFFSET_BASIS;
  builder.stream = fopen_safe(pooled_filename, "rb", error_stack);
  if (!error_stack_is_empty(error_stack)) {
    return 0;
  }
  builder_read_header(&builder, data_paths, error_stack);
  int num_racks = 0;
  if (error_stack_is_empty(error_stack)) {
    num_racks = builder_read_racks(&builder, error_stack);
  }
  if (error_stack_is_empty(error_stack) &&
      (uint32_t)num_racks != builder.info.num_present) {
    char *message =
        get_formatted_string("the job has %u racks, but the file has %d",
                             builder.info.num_present, num_racks);
    builder_push_error(error_stack, &builder, 0, message);
    free(message);
  }
  fclose_or_die(builder.stream);
  if (error_stack_is_empty(error_stack)) {
    builder.info.source_hash = builder.source_hash;
    opening_book_write(book_filename, &builder.info, builder.settings,
                       builder.records, error_stack);
  }
  free(builder.records);
  free(builder.settings);
  free(builder.line);
  opening_game_destroy(builder.opening_game);
  return error_stack_is_empty(error_stack) ? num_racks : 0;
}
