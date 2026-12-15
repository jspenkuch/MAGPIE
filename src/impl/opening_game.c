#include "opening_game.h"

#include "../compat/cpthread.h"
#include "../compat/cpthread_defs.h"
#include "../def/board_defs.h"
#include "../def/game_defs.h"
#include "../def/letter_distribution_defs.h"
#include "../def/players_data_defs.h"
#include "../def/rack_defs.h"
#include "../ent/board.h"
#include "../ent/board_layout.h"
#include "../ent/bonus_square.h"
#include "../ent/equity.h"
#include "../ent/game.h"
#include "../ent/kwg.h"
#include "../ent/letter_distribution.h"
#include "../ent/opening_move.h"
#include "../ent/player.h"
#include "../ent/players_data.h"
#include "../ent/rack.h"
#include "../ent/validated_move.h"
#include "../util/io_util.h"
#include "../util/string_util.h"
#include "gameplay.h"
#include "rack_draw.h"
#include <ctype.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define OPENING_EXCHANGE_PREFIX "(exch "

enum {
  // Longer than any play of RACK_SIZE tiles in either notation.
  OPENING_MAX_PLAY_BYTES = 64,
};

typedef enum {
  OPENING_ENCODE_OK = 0,
  OPENING_ENCODE_INVALID = 1,
  OPENING_ENCODE_FALLBACK = 2,
} opening_encode_status_t;

struct OpeningGame {
  PlayersData *players_data;
  LetterDistribution *ld;
  BoardLayout *layout;
  Game *game;
  FastStringConverter fast_converter;
  cpthread_mutex_t *fallback_mutex;
};

void opening_game_destroy(OpeningGame *opening_game) {
  if (opening_game == NULL) {
    return;
  }
  game_destroy(opening_game->game);
  board_layout_destroy(opening_game->layout);
  ld_destroy(opening_game->ld);
  players_data_destroy(opening_game->players_data);
  free(opening_game->fallback_mutex);
  free(opening_game);
}

OpeningGame *opening_game_create(const char *data_paths, const char *lexicon,
                                 const char *ld_name, const char *layout_name,
                                 const char *variant_name, int bingo_bonus,
                                 ErrorStack *error_stack) {
  const game_variant_t variant = get_game_variant_type_from_name(variant_name);
  if (variant == GAME_VARIANT_UNKNOWN) {
    error_stack_push(
        error_stack, ERROR_STATUS_CONVERT_MALFORMED_OPENINGS,
        get_formatted_string("unknown game variant '%s'", variant_name));
    return NULL;
  }
  OpeningGame *opening_game =
      (OpeningGame *)calloc_or_die(1, sizeof(OpeningGame));
  opening_game->players_data = players_data_create(false);
  players_data_set(opening_game->players_data, PLAYERS_DATA_TYPE_KWG,
                   data_paths, lexicon, lexicon, false, error_stack);
  if (error_stack_is_empty(error_stack)) {
    opening_game->ld = ld_create(data_paths, ld_name, error_stack);
  }
  if (error_stack_is_empty(error_stack)) {
    opening_game->layout = board_layout_create();
    board_layout_load(opening_game->layout, data_paths, layout_name,
                      error_stack);
  }
  if (!error_stack_is_empty(error_stack)) {
    opening_game_destroy(opening_game);
    return NULL;
  }
  const GameArgs game_args = {.players_data = opening_game->players_data,
                              .board_layout = opening_game->layout,
                              .ld = opening_game->ld,
                              .game_variant = variant,
                              .bingo_bonus = bingo_bonus,
                              .seed = 0};
  opening_game->game = game_create(&game_args);
  fast_converter_init(&opening_game->fast_converter, opening_game->ld);
  opening_game->fallback_mutex =
      (cpthread_mutex_t *)malloc_or_die(sizeof(cpthread_mutex_t));
  cpthread_mutex_init(opening_game->fallback_mutex);
  return opening_game;
}

const Game *opening_game_get_game(const OpeningGame *opening_game) {
  return opening_game->game;
}

bool opening_game_set_rack(const OpeningGame *opening_game,
                           const char *rack_string) {
  const Game *game = opening_game->game;
  return_rack_to_bag(game, 0);
  return draw_rack_string_from_bag(game, 0, rack_string) == RACK_SIZE;
}

bool opening_game_parse_rack(const OpeningGame *opening_game,
                             const char *rack_string, Rack *rack) {
  const LetterDistribution *ld = opening_game->ld;
  const int dist_size = ld_get_size(ld);
  rack_set_dist_size_and_reset(rack, dist_size);

  bool use_fallback = false;
  for (const char *cursor = rack_string; *cursor != '\0'; cursor++) {
    unsigned char ch = (unsigned char)*cursor;
    if (ch >= 128 || ch == MULTICHAR_START_DELIMITER ||
        ch == MULTICHAR_END_DELIMITER) {
      use_fallback = true;
      break;
    }
    if (ch == '.') {
      ch = (unsigned char)ASCII_BLANK;
    }
    const MachineLetter ml = opening_game->fast_converter.ascii_to_ml[ch];
    if (ml == INVALID_LETTER || ml >= dist_size) {
      return false;
    }
    if (rack_get_total_letters(rack) >= RACK_SIZE) {
      return false;
    }
    rack_add_letter(rack, ml);
    if (rack_get_letter(rack, ml) > ld_get_dist(ld, ml)) {
      return false;
    }
  }
  if (!use_fallback) {
    return rack_get_total_letters(rack) == RACK_SIZE;
  }

  const int num_mls = rack_set_to_string(ld, rack, rack_string);
  if (num_mls != RACK_SIZE) {
    return false;
  }
  for (int ml_idx = 0; ml_idx < dist_size; ml_idx++) {
    if (rack_get_letter(rack, (MachineLetter)ml_idx) >
        ld_get_dist(ld, (MachineLetter)ml_idx)) {
      return false;
    }
  }
  return true;
}

// Writes `play` in the notation move validation reads into `out`: an
// exchange "(exch TILES)" becomes "ex TILES", and anything else is unchanged.
static bool opening_play_to_move_string(const char *play, char *out,
                                        size_t out_bytes) {
  const size_t length = strlen(play);
  const size_t prefix_length = strlen(OPENING_EXCHANGE_PREFIX);
  if (length >= out_bytes) {
    return false;
  }
  if (strncmp(play, OPENING_EXCHANGE_PREFIX, prefix_length) != 0) {
    memcpy(out, play, length + 1);
    return true;
  }
  if (length <= prefix_length + 1 || play[length - 1] != ')') {
    return false;
  }
  const int tiles_length = (int)(length - prefix_length - 1);
  (void)snprintf(out, out_bytes, "ex %.*s", tiles_length, play + prefix_length);
  return true;
}

// Verifies that every tile in `mls[0..num_mls-1]` (mapping blanked tiles to
// BLANK_MACHINE_LETTER when `is_placement` is true) is present on `rack`.
static bool opening_tiles_in_rack(const Rack *rack, const MachineLetter *mls,
                                  int num_mls, bool is_placement) {
  for (int tile_idx = 0; tile_idx < num_mls; tile_idx++) {
    const MachineLetter ml = mls[tile_idx];
    const MachineLetter rack_ml =
        (is_placement && get_is_blanked(ml)) ? BLANK_MACHINE_LETTER : ml;
    int needed = 1;
    for (int prev_idx = 0; prev_idx < tile_idx; prev_idx++) {
      const MachineLetter prev_raw = mls[prev_idx];
      const MachineLetter prev_ml =
          (is_placement && get_is_blanked(prev_raw)) ? BLANK_MACHINE_LETTER
                                                     : prev_raw;
      if (prev_ml == rack_ml) {
        needed++;
      }
    }
    if (needed > rack_get_letter(rack, rack_ml)) {
      return false;
    }
  }
  return true;
}

static bool opening_is_ascii_alpha(unsigned char ch) {
  return (ch >= 'A' && ch <= 'Z') || (ch >= 'a' && ch <= 'z');
}

static bool opening_is_ascii_digit(unsigned char ch) {
  return ch >= '0' && ch <= '9';
}

static int opening_alpha_to_col(unsigned char ch) {
  if (ch >= 'A' && ch <= 'Z') {
    return (int)(ch - 'A');
  }
  return (int)(ch - 'a');
}

static opening_encode_status_t
opening_encode_exchange_fast(const OpeningGame *opening_game, const Rack *rack,
                             const char *tiles_start, size_t tiles_len,
                             OpeningMove *opening) {
  const LetterDistribution *ld = opening_game->ld;
  if (ld_get_total_tiles(ld) < RACK_SIZE * 3) {
    return OPENING_ENCODE_INVALID;
  }
  if (tiles_len == 0) {
    return OPENING_ENCODE_INVALID;
  }
  bool all_digits = true;
  for (size_t idx = 0; idx < tiles_len; idx++) {
    const unsigned char ch = (unsigned char)tiles_start[idx];
    if (ch >= 128 || ch == MULTICHAR_START_DELIMITER ||
        ch == MULTICHAR_END_DELIMITER || ch == ',' || isspace(ch)) {
      return OPENING_ENCODE_FALLBACK;
    }
    if (!opening_is_ascii_digit(ch)) {
      all_digits = false;
    }
  }
  if (all_digits || tiles_len > RACK_SIZE) {
    return OPENING_ENCODE_INVALID;
  }
  MachineLetter mls[RACK_SIZE];
  const int num_mls = (int)tiles_len;
  for (int tile_idx = 0; tile_idx < num_mls; tile_idx++) {
    const unsigned char ch = (unsigned char)tiles_start[tile_idx];
    MachineLetter ml = opening_game->fast_converter.ascii_to_ml[ch];
    if (ml == INVALID_LETTER) {
      return OPENING_ENCODE_INVALID;
    }
    if (get_is_blanked(ml)) {
      ml = get_unblanked_machine_letter(ml);
    }
    mls[tile_idx] = ml;
  }
  if (!opening_tiles_in_rack(rack, mls, num_mls, false)) {
    return OPENING_ENCODE_INVALID;
  }
  memset(opening, 0, sizeof(*opening));
  opening->kind = (uint8_t)OPENING_MOVE_KIND_EXCHANGE;
  opening->num_tiles = (uint8_t)num_mls;
  for (int tile_idx = 0; tile_idx < num_mls; tile_idx++) {
    opening->tiles[tile_idx] = mls[tile_idx];
  }
  return OPENING_ENCODE_OK;
}

static opening_encode_status_t
opening_encode_placement_fast(const OpeningGame *opening_game, const Rack *rack,
                              const char *play, size_t play_len,
                              OpeningMove *opening) {
  size_t space_idx = 0;
  while (space_idx < play_len && play[space_idx] != ' ') {
    if (play[space_idx] == ',' || isspace((unsigned char)play[space_idx])) {
      return OPENING_ENCODE_FALLBACK;
    }
    space_idx++;
  }
  if (space_idx < 2 || space_idx + 1 >= play_len) {
    return OPENING_ENCODE_FALLBACK;
  }

  // Parse coordinates: <digits><letter> (horizontal) or <letter><digits>
  // (vertical).
  int dir = 0;
  int row_one_based = 0;
  int col = -1;
  const unsigned char first_char = (unsigned char)play[0];
  if (opening_is_ascii_digit(first_char)) {
    dir = BOARD_HORIZONTAL_DIRECTION;
    size_t idx = 0;
    while (idx < space_idx &&
           opening_is_ascii_digit((unsigned char)play[idx])) {
      row_one_based = row_one_based * 10 + (play[idx] - '0');
      if (row_one_based > BOARD_DIM) {
        return OPENING_ENCODE_INVALID;
      }
      idx++;
    }
    if (idx + 1 != space_idx ||
        !opening_is_ascii_alpha((unsigned char)play[idx])) {
      return OPENING_ENCODE_FALLBACK;
    }
    col = opening_alpha_to_col((unsigned char)play[idx]);
  } else if (opening_is_ascii_alpha(first_char)) {
    dir = BOARD_VERTICAL_DIRECTION;
    col = opening_alpha_to_col(first_char);
    size_t idx = 1;
    while (idx < space_idx &&
           opening_is_ascii_digit((unsigned char)play[idx])) {
      row_one_based = row_one_based * 10 + (play[idx] - '0');
      if (row_one_based > BOARD_DIM) {
        return OPENING_ENCODE_INVALID;
      }
      idx++;
    }
    if (idx != space_idx) {
      return OPENING_ENCODE_FALLBACK;
    }
  } else {
    return OPENING_ENCODE_FALLBACK;
  }

  const int row = row_one_based - 1;
  if (row < 0 || row >= BOARD_DIM || col < 0 || col >= BOARD_DIM) {
    return OPENING_ENCODE_INVALID;
  }

  const char *word_start = play + space_idx + 1;
  const size_t word_len = play_len - space_idx - 1;
  for (size_t idx = 0; idx < word_len; idx++) {
    const unsigned char ch = (unsigned char)word_start[idx];
    if (ch >= 128 || ch == MULTICHAR_START_DELIMITER ||
        ch == MULTICHAR_END_DELIMITER || ch == ',' || isspace(ch)) {
      return OPENING_ENCODE_FALLBACK;
    }
  }
  if (word_len < 2 || word_len > RACK_SIZE) {
    return OPENING_ENCODE_INVALID;
  }

  const int num_mls = (int)word_len;
  MachineLetter mls[RACK_SIZE];
  for (int tile_idx = 0; tile_idx < num_mls; tile_idx++) {
    const unsigned char ch = (unsigned char)word_start[tile_idx];
    const MachineLetter ml = opening_game->fast_converter.ascii_to_ml[ch];
    if (ml == INVALID_LETTER || ml == BLANK_MACHINE_LETTER) {
      return OPENING_ENCODE_INVALID;
    }
    mls[tile_idx] = ml;
  }

  const int d_row = dir == BOARD_VERTICAL_DIRECTION ? 1 : 0;
  const int d_col = 1 - d_row;
  if (row + (num_mls - 1) * d_row >= BOARD_DIM ||
      col + (num_mls - 1) * d_col >= BOARD_DIM) {
    return OPENING_ENCODE_INVALID;
  }

  if (!opening_tiles_in_rack(rack, mls, num_mls, true)) {
    return OPENING_ENCODE_INVALID;
  }

  const Game *game = opening_game->game;
  const Board *board = game_get_board(game);
  const LetterDistribution *ld = opening_game->ld;
  const int start_row = board_get_start_coord(board, 0);
  const int start_col = board_get_start_coord(board, 1);

  bool covers_start = false;
  Equity main_word_score = 0;
  int word_multiplier = 1;
  for (int tile_idx = 0; tile_idx < num_mls; tile_idx++) {
    const int cur_row = row + tile_idx * d_row;
    const int cur_col = col + tile_idx * d_col;
    const BonusSquare bonus_square =
        board_get_bonus_square(board, cur_row, cur_col);
    if (bonus_square_is_brick(bonus_square)) {
      return OPENING_ENCODE_INVALID;
    }
    if (cur_row == start_row && cur_col == start_col) {
      covers_start = true;
    }
    word_multiplier *= bonus_square_get_word_multiplier(bonus_square);
    const int letter_multiplier =
        bonus_square_get_letter_multiplier(bonus_square);
    const MachineLetter ml = mls[tile_idx];
    const Equity letter_score = get_is_blanked(ml)
                                    ? ld_get_score(ld, BLANK_MACHINE_LETTER)
                                    : ld_get_score(ld, ml);
    main_word_score += letter_score * letter_multiplier;
  }
  if (!covers_start) {
    return OPENING_ENCODE_INVALID;
  }

  const KWG *kwg = player_get_kwg(game_get_player(game, 0));
  uint32_t node_idx = kwg_get_dawg_root_node_index(kwg);
  if (node_idx == 0) {
    return OPENING_ENCODE_INVALID;
  }
  for (int tile_idx = 0; tile_idx < num_mls - 1; tile_idx++) {
    node_idx = kwg_get_next_node_index(
        kwg, node_idx, get_unblanked_machine_letter(mls[tile_idx]));
    if (node_idx == 0) {
      return OPENING_ENCODE_INVALID;
    }
  }
  if (!kwg_in_letter_set(kwg, mls[num_mls - 1], node_idx)) {
    return OPENING_ENCODE_INVALID;
  }

  Equity total_score = main_word_score * word_multiplier;
  if (num_mls == RACK_SIZE) {
    total_score += game_get_bingo_bonus(game);
  }
  const int score_int = equity_to_int(total_score);
  if (score_int < 0 || score_int > OPENING_MOVE_MAX_SCORE) {
    return OPENING_ENCODE_INVALID;
  }

  memset(opening, 0, sizeof(*opening));
  opening->kind = (uint8_t)OPENING_MOVE_KIND_PLACEMENT;
  opening->row = (uint8_t)row;
  opening->col = (uint8_t)col;
  opening->dir = (uint8_t)dir;
  opening->num_tiles = (uint8_t)num_mls;
  for (int tile_idx = 0; tile_idx < num_mls; tile_idx++) {
    opening->tiles[tile_idx] = mls[tile_idx];
  }
  opening->score_bytes[0] = (uint8_t)(score_int & 0xFF);
  opening->score_bytes[1] = (uint8_t)((score_int >> 8) & 0xFF);
  return OPENING_ENCODE_OK;
}

static opening_encode_status_t
opening_encode_play_fast(const OpeningGame *opening_game, const Rack *rack,
                         const char *play, size_t play_len,
                         OpeningMove *opening) {
  if (game_get_variant(opening_game->game) != GAME_VARIANT_CLASSIC) {
    return OPENING_ENCODE_FALLBACK;
  }
  if (play_len == 4 && (play[0] == 'p' || play[0] == 'P') &&
      (play[1] == 'a' || play[1] == 'A') &&
      (play[2] == 's' || play[2] == 'S') &&
      (play[3] == 's' || play[3] == 'S')) {
    memset(opening, 0, sizeof(*opening));
    opening->kind = (uint8_t)OPENING_MOVE_KIND_PASS;
    return OPENING_ENCODE_OK;
  }
  const size_t prefix_len = strlen(OPENING_EXCHANGE_PREFIX);
  if (play_len >= prefix_len &&
      strncmp(play, OPENING_EXCHANGE_PREFIX, prefix_len) == 0) {
    if (play_len <= prefix_len + 1 || play[play_len - 1] != ')') {
      return OPENING_ENCODE_INVALID;
    }
    return opening_encode_exchange_fast(opening_game, rack, play + prefix_len,
                                        play_len - prefix_len - 1, opening);
  }
  return opening_encode_placement_fast(opening_game, rack, play, play_len,
                                       opening);
}

bool opening_game_encode_play_for_rack(const OpeningGame *opening_game,
                                       const Rack *rack, const char *play,
                                       OpeningMove *opening,
                                       ErrorStack *error_stack) {
  const size_t play_len = strlen(play);
  if (play_len == 0 || play_len >= OPENING_MAX_PLAY_BYTES) {
    memset(opening, 0, sizeof(*opening));
    return false;
  }
  const opening_encode_status_t status =
      opening_encode_play_fast(opening_game, rack, play, play_len, opening);
  if (status == OPENING_ENCODE_OK) {
    return true;
  }
  if (status == OPENING_ENCODE_INVALID) {
    memset(opening, 0, sizeof(*opening));
    return false;
  }

  // Fallback path: serialize access to opening_game->game and delegate to
  // validated_moves_create so non-classic variants and unusual syntax match
  // original behavior identically.
  char move_string[OPENING_MAX_PLAY_BYTES];
  if (!opening_play_to_move_string(play, move_string, sizeof(move_string))) {
    memset(opening, 0, sizeof(*opening));
    return false;
  }
  Rack rack_copy_local;
  rack_copy(&rack_copy_local, rack);
  cpthread_mutex_lock(opening_game->fallback_mutex);
  return_rack_to_bag(opening_game->game, 0);
  const bool drawn = draw_rack_from_bag(opening_game->game, 0, &rack_copy_local);
  bool encoded = false;
  if (drawn) {
    ValidatedMoves *validated_moves = validated_moves_create(
        opening_game->game, 0, move_string, false, false, error_stack);
    encoded = error_stack_is_empty(error_stack) &&
              validated_moves_get_number_of_moves(validated_moves) == 1 &&
              opening_move_encode(validated_moves_get_move(validated_moves, 0),
                                  opening);
    validated_moves_destroy(validated_moves);
  } else {
    memset(opening, 0, sizeof(*opening));
  }
  cpthread_mutex_unlock(opening_game->fallback_mutex);
  return encoded;
}

bool opening_game_encode_play(const OpeningGame *opening_game, const char *play,
                              OpeningMove *opening, ErrorStack *error_stack) {
  const Rack *rack =
      player_get_rack(game_get_player(opening_game->game, 0));
  return opening_game_encode_play_for_rack(opening_game, rack, play, opening,
                                           error_stack);
}
