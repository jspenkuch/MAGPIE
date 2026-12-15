#include "xs_rank.h"

#include "../def/board_defs.h"
#include "../def/equity_defs.h"
#include "../def/game_defs.h"
#include "../def/game_history_defs.h"
#include "../def/klv_defs.h"
#include "../def/letter_distribution_defs.h"
#include "../def/move_defs.h"
#include "../def/players_data_defs.h"
#include "../def/rack_defs.h"
#include "../ent/bag.h"
#include "../ent/board.h"
#include "../ent/board_layout.h"
#include "../ent/cross_set_cache.h"
#include "../ent/equity.h"
#include "../ent/game.h"
#include "../ent/klv.h"
#include "../ent/kwg.h"
#include "../ent/leave_map.h"
#include "../ent/letter_distribution.h"
#include "../ent/move.h"
#include "../ent/player.h"
#include "../ent/players_data.h"
#include "../ent/rack.h"
#include "../util/hash.h"
#include "../util/io_util.h"
#include "../util/string_util.h"
#include "../util/xs_bits.h"
#include "move_gen.h"
#include "xs_position.h"
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum {
  XS_RANK_CAPACITY = 100000,
  XS_RANK_LIMIT = 1024,
  XS_RANK_BOARD_DIM = 15,
  XS_RANK_RACK_SIZE = 7,
  XS_RANK_ALPHABET_SIZE = 27,
  XS_RANK_TOTAL_TILES = 100,
  XS_RANK_CROSS_SET_CACHE_BITS = 11,
};

// Profile 1/2 freezes the standard English rules, not the user's settings.
static const char xs_layout[] =
    "7, 7\n=  '   =   '  =\n -   \"   \"   - \n  -   ' '   -  \n'  -   '   -  "
    "'\n    -     -    \n \"   \"   \"   \" \n  '   ' '   '  \n=  '   -   '  "
    "=\n  '   ' '   '  \n \"   \"   \"   \" \n    -     -    \n'  -   '   -  "
    "'\n  -   ' '   -  \n -   \"   \"   - \n=  '   =   '  =";
static const char xs_distribution[] =
    "?,?,2,0,0\nA,a,9,1,1\nB,b,2,3,0\nC,c,2,3,0\nD,d,4,2,0\nE,e,12,1,1\nF,f,2,"
    "4,0\nG,g,3,2,0\nH,h,2,4,0\nI,i,9,1,1\nJ,j,1,8,0\nK,k,1,5,0\nL,l,4,1,0\nM,"
    "m,2,3,0\nN,n,6,1,0\nO,o,8,1,1\nP,p,2,3,0\nQ,q,1,10,0\nR,r,6,1,0\nS,s,4,1,"
    "0\nT,t,6,1,0\nU,u,4,1,1\nV,v,2,4,0\nW,w,2,4,0\nX,x,1,8,0\nY,y,2,4,0\nZ,z,"
    "1,10,0\n";
static const unsigned xs_available_tiles[XS_RANK_ALPHABET_SIZE] = {
    2, 9, 2, 2, 4, 12, 2, 3, 2, 9, 1, 1, 4, 2,
    6, 8, 2, 1, 6, 4,  6, 4, 2, 2, 1, 2, 1};

void xs_ranker_destroy(XSRanker *ranker) {
  if (!ranker) {
    return;
  }
  if (ranker->moves) {
    move_list_destroy(ranker->moves);
  }
  if (ranker->game) {
    game_destroy(ranker->game);
  }
  if (ranker->cross_set_cache) {
    cross_set_cache_destroy(ranker->cross_set_cache);
  }
  if (ranker->players) {
    players_data_destroy(ranker->players);
  }
  if (ranker->layout) {
    board_layout_destroy(ranker->layout);
  }
  ld_destroy(ranker->distribution);
  free(ranker);
}

XSRanker *xs_ranker_create(const char *paths, unsigned profile,
                           ErrorStack *errors) {
  static const char *const names[2][2] = {{"CSW24.kwg", "CSW24.klv2"},
                                          {"NWL23.kwg", "NWL23.klv2"}};
  static const char *const hashes[2][2] = {
      {"62ca7a84f07429a9976f77a4f74b94911aca5d49cce050dce72dd0e032c0566f",
       "b0ef5f6637cca0cd8e0962d6fb7d35b2d22f9bf648015f48fa8f80e24a60610b"},
      {"3e74af981fdd974e107283f686da0fe4b7ec84ad0d825d444330c338c33b91ba",
       "37dea945c29c3773eb4cd5a4117f3d3256c8b548cd3bf3b5ce8a219cb5e0a3fa"}};
  // These constants differ in super-board builds.
  // NOLINTNEXTLINE(misc-redundant-expression)
  if (BOARD_DIM != 15 || RACK_SIZE != 7 || profile < 1 || profile > 2) {
    xs_error(errors, "rank profile requires a 15-square board, seven-tile "
                     "racks, and profile 1 or 2");
    return NULL;
  }
  // Resolve each asset once; load from the same root that was verified.
  char *roots[2] = {NULL, NULL};
  for (int index = 0; index < 2 && error_stack_is_empty(errors); index++) {
    char *path = xs_asset_path(paths, names[profile - 1][index], errors);
    if (path) {
      char *hash = sha256_hash_file(path, errors);
      if (!hash || strcmp(hash, hashes[profile - 1][index]) != 0) {
        xs_error(errors, "rank profile asset checksum mismatch");
      }
      free(hash);
      char *suffix = strstr(path, "/xs/english-v1/");
      if (!suffix) {
        xs_error(errors, "invalid rank asset path");
      } else {
        *suffix = '\0';
        roots[index] = string_duplicate(path);
      }
      free(path);
    }
  }
  XSRanker *ranker = calloc_or_die(1, sizeof(*ranker));
  if (error_stack_is_empty(errors)) {
    ranker->players = players_data_create(false);
    const char *name =
        profile == 1 ? "../xs/english-v1/CSW24" : "../xs/english-v1/NWL23";
    players_data_set(ranker->players, PLAYERS_DATA_TYPE_KWG, roots[0], name,
                     name, false, errors);
    if (error_stack_is_empty(errors)) {
      players_data_set(ranker->players, PLAYERS_DATA_TYPE_KLV, roots[1], name,
                       name, false, errors);
    }
    ranker->distribution = calloc_or_die(1, sizeof(*ranker->distribution));
    StringSplitter *lines = split_string_by_newline(xs_distribution, true);
    ld_create_internal("english", lines, ranker->distribution, errors);
    string_splitter_destroy(lines);
    ranker->layout = board_layout_create();
    lines = split_string_by_newline(xs_layout, false);
    board_layout_parse_split_file(ranker->layout, "xs-standard15-v1", lines,
                                  errors);
    string_splitter_destroy(lines);
    if (error_stack_is_empty(errors)) {
      GameArgs args = {.players_data = ranker->players,
                       .board_layout = ranker->layout,
                       .ld = ranker->distribution,
                       .game_variant = GAME_VARIANT_CLASSIC,
                       .bingo_bonus = 50,
                       .seed = 0};
      ranker->game = game_create(&args);
      ranker->moves = move_list_create(XS_RANK_CAPACITY);
      ranker->cross_set_cache =
          cross_set_cache_create(XS_RANK_CROSS_SET_CACHE_BITS);
      game_set_cross_set_cache(ranker->game, ranker->cross_set_cache);
    }
  }
  free(roots[0]);
  free(roots[1]);
  if (!error_stack_is_empty(errors)) {
    xs_ranker_destroy(ranker);
    return NULL;
  }
  return ranker;
}

static int xs_move_order(const void *left, const void *right) {
  const XSMove *first = left;
  const XSMove *second = right;
  if (first->equity != second->equity) {
    return first->equity > second->equity ? -1 : 1;
  }
  if (first->start != second->start) {
    return first->start < second->start ? -1 : 1;
  }
  if (first->down != second->down) {
    return first->down < second->down ? -1 : 1;
  }
  return strcmp(first->word, second->word);
}

// Populates `leave_values[mask]` for every submultiset of the rack in a single
// incremental KLV DAWG traversal, matching `klv_get_leave_value(klv, &leave)`
// for every subset (including empty leave -> 0).
static void xs_fill_leave_map(const KLV *klv, const int *distinct_mls,
                              const int *distinct_counts,
                              const int *distinct_bases, int num_distinct,
                              int pos, uint32_t node_index, uint32_t word_index,
                              uint32_t last_word_index, bool has_tile,
                              unsigned int mask, Equity *leave_values) {
  if (pos == num_distinct) {
    leave_values[mask] =
        has_tile ? klv_get_indexed_leave_value(klv, last_word_index) : 0;
    return;
  }
  xs_fill_leave_map(klv, distinct_mls, distinct_counts, distinct_bases,
                    num_distinct, pos + 1, node_index, word_index,
                    last_word_index, has_tile, mask, leave_values);
  const MachineLetter ml = (MachineLetter)distinct_mls[pos];
  const int letter_count = distinct_counts[pos];
  const int base = distinct_bases[pos];
  uint32_t cur_node = node_index;
  uint32_t cur_word = word_index;
  for (int keep = 1; keep <= letter_count; keep++) {
    uint32_t matched_word = KLV_UNFOUND_INDEX;
    if (cur_node != 0) {
      cur_node =
          increment_node_to_ml(klv, cur_node, cur_word, &matched_word, ml);
    }
    const unsigned int next_mask = mask | (((1U << keep) - 1U) << base);
    uint32_t child_word = KLV_UNFOUND_INDEX;
    const uint32_t child_node =
        cur_node != 0 ? follow_arc(klv, cur_node, matched_word, &child_word)
                      : 0;
    xs_fill_leave_map(klv, distinct_mls, distinct_counts, distinct_bases,
                      num_distinct, pos + 1, child_node, child_word,
                      matched_word, true, next_mask, leave_values);
    cur_node = child_node;
    cur_word = child_word;
  }
}

static void xs_populate_leave_map(const KLV *klv, const Rack *rack,
                                  LeaveMap *leave_map) {
  leave_map_init(rack, leave_map);
  const int total_letters = rack_get_total_letters(rack);
  const unsigned int num_subsets = 1U << total_letters;
  if (klv == NULL) {
    memset(leave_map->leave_values, 0, num_subsets * sizeof(Equity));
    return;
  }
  int distinct_mls[XS_RANK_RACK_SIZE];
  int distinct_counts[XS_RANK_RACK_SIZE];
  int distinct_bases[XS_RANK_RACK_SIZE];
  int num_distinct = 0;
  for (int ml = 0; ml < XS_RANK_ALPHABET_SIZE; ml++) {
    const int letter_count = rack_get_letter(rack, (MachineLetter)ml);
    if (letter_count > 0) {
      distinct_mls[num_distinct] = ml;
      distinct_counts[num_distinct] = letter_count;
      distinct_bases[num_distinct] = leave_map->letter_base_index_map[ml];
      num_distinct++;
    }
  }
  const uint32_t root_node = kwg_get_dawg_root_node_index(klv_get_kwg(klv));
  xs_fill_leave_map(klv, distinct_mls, distinct_counts, distinct_bases,
                    num_distinct, 0, root_node, 0, KLV_UNFOUND_INDEX, false, 0,
                    leave_map->leave_values);
}

XSMove *xs_rank_moves(XSRanker *ranker, const char board[225], const char *rack,
                      int *count, ErrorStack *errors) {
  (void)errors;
  *count = 0;
  if (!*rack) {
    return NULL;
  }
  unsigned total_counts[XS_RANK_ALPHABET_SIZE] = {0};
  uint8_t rack_counts[XS_RANK_ALPHABET_SIZE] = {0};
  int rack_len = 0;
  for (const char *letter = rack; *letter; letter++) {
    if (rack_len >= XS_RANK_RACK_SIZE) {
      return NULL;
    }
    if (*letter != '?' && (*letter < 'A' || *letter > 'Z')) {
      return NULL;
    }
    const int ml = *letter == '?' ? 0 : (*letter - 'A' + 1);
    rack_counts[ml]++;
    total_counts[ml]++;
    rack_len++;
  }
  for (int square = 0; square < 225; square++) {
    const char tile = board[square];
    if (tile != 0) {
      if (!xs_letter(tile)) {
        return NULL;
      }
      const int ml = (tile >= 'a' && tile <= 'z') ? 0 : (tile - 'A' + 1);
      total_counts[ml]++;
    }
  }
  for (int ml = 0; ml < XS_RANK_ALPHABET_SIZE; ml++) {
    if (total_counts[ml] > xs_available_tiles[ml]) {
      return NULL;
    }
  }

  if (ranker->moves == NULL) {
    ranker->moves = move_list_create(XS_RANK_CAPACITY);
  }
  if (ranker->cross_set_cache == NULL) {
    ranker->cross_set_cache =
        cross_set_cache_create(XS_RANK_CROSS_SET_CACHE_BITS);
    game_set_cross_set_cache(ranker->game, ranker->cross_set_cache);
  }

  Rack p0_rack;
  rack_set_dist_size_and_reset(&p0_rack, XS_RANK_ALPHABET_SIZE);
  for (int ml = 0; ml < XS_RANK_ALPHABET_SIZE; ml++) {
    if (rack_counts[ml] > 0) {
      rack_add_letters(&p0_rack, (MachineLetter)ml, rack_counts[ml]);
    }
  }

  const bool board_unchanged =
      ranker->has_prev_board && memcmp(ranker->prev_board, board, 225) == 0;
  if (!board_unchanged) {
    game_reset(ranker->game);
    Board *game_board = game_get_board(ranker->game);
    int tiles_on_board = 0;
    for (int row = 0; row < XS_RANK_BOARD_DIM; row++) {
      for (int col = 0; col < XS_RANK_BOARD_DIM; col++) {
        const char tile = board[(row * XS_RANK_BOARD_DIM) + col];
        if (tile != 0) {
          const MachineLetter ml =
              (tile >= 'a' && tile <= 'z')
                  ? get_blanked_machine_letter((MachineLetter)(tile - 'a' + 1))
                  : (MachineLetter)(tile - 'A' + 1);
          board_set_letter(game_board, row, col, ml);
          tiles_on_board++;
        }
      }
    }
    board_increment_tiles_played(game_board, tiles_on_board);
    game_set_starting_player_index(ranker->game, 0);
    game_gen_all_cross_sets(ranker->game);
    board_update_all_anchors(game_board);
    memcpy(ranker->prev_board, board, 225);
    ranker->has_prev_board = true;
  }

  MachineLetter bag_tiles[XS_RANK_TOTAL_TILES];
  int bag_len = 0;
  for (int ml = 0; ml < XS_RANK_ALPHABET_SIZE; ml++) {
    const unsigned remaining = xs_available_tiles[ml] - total_counts[ml];
    for (unsigned copy_idx = 0; copy_idx < remaining; copy_idx++) {
      bag_tiles[bag_len++] = (MachineLetter)ml;
    }
  }
  bag_set_to_tiles(game_get_bag(ranker->game), bag_tiles, bag_len);
  rack_copy(player_get_rack(game_get_player(ranker->game, 0)), &p0_rack);

  MoveList *moves = ranker->moves;
  move_list_reset(moves);
  MoveGenArgs args = {.game = ranker->game,
                      .move_record_type = MOVE_RECORD_ALL,
                      .move_sort_type = MOVE_SORT_SCORE,
                      .target_equity = EQUITY_MAX_VALUE,
                      .move_list = moves,
                      .disable_pat = true};
  generate_moves(&args);
  int generated = move_list_get_count(moves);
  if (generated == XS_RANK_CAPACITY) {
    // An incomplete score-sorted candidate set cannot define equity ranks.
    // Encoder falls back to an explicit move; decoder rejects any rank.
    return NULL;
  }

  LeaveMap leave_map;
  const KLV *klv = players_data_get_klv(ranker->players, 0);
  xs_populate_leave_map(klv, &p0_rack, &leave_map);
  const unsigned int full_mask = (1U << rack_len) - 1U;

  XSMove *result = calloc_or_die((size_t)generated + 1, sizeof(*result));
  for (int index = 0; index < generated; index++) {
    const Move *move = move_list_get_move(moves, index);
    if (move->move_type != GAME_EVENT_TILE_PLACEMENT_MOVE) {
      continue;
    }
    XSMove candidate = {.start = (move->row_start * 15U) + move->col_start,
                        .down = move->dir};
    uint8_t rem[XS_RANK_ALPHABET_SIZE];
    memcpy(rem, rack_counts, sizeof(rem));
    unsigned int leave_mask = full_mask;
    for (int tile = 0; tile < move->tiles_length; tile++) {
      const MachineLetter ml = move->tiles[tile];
      candidate.word[tile] =
          (char)(!ml ? '.'
                     : (ml & BLANK_MASK ? 'a' : 'A') + (ml & UNBLANK_MASK) - 1);
      if (ml != 0) {
        const MachineLetter rack_ml = (ml & BLANK_MASK) ? 0 : ml;
        rem[rack_ml]--;
        leave_mask &=
            ~(1U << (leave_map.letter_base_index_map[rack_ml] + rem[rack_ml]));
      }
    }
    candidate.equity =
        (int64_t)move->score + leave_map.leave_values[leave_mask];
    result[(*count)++] = candidate;
  }
  qsort(result, (size_t)*count, sizeof(*result), xs_move_order);
  int unique = 0;
  for (int index = 0; index < *count && unique < XS_RANK_LIMIT; index++) {
    if (!unique || xs_move_order(&result[index], &result[unique - 1]) != 0) {
      result[unique++] = result[index];
    }
  }
  *count = unique;
  return result;
}
