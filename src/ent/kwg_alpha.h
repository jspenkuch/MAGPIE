#ifndef KWG_ALPHA_H
#define KWG_ALPHA_H

#include "../def/letter_distribution_defs.h"
#include "kwg.h"
#include "rack.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

// These kwg alpha functions were originally
// developed in wolges. For more details see
// https://github.com/andy-k/wolges/blob/main/details.txt

static inline int kwg_alpha_lowest_set_bit_64(uint64_t bitset) {
#if defined(__has_builtin) && __has_builtin(__builtin_ctzll)
  return __builtin_ctzll(bitset);
#else
  int bit_idx = 0;
  while ((bitset & 1ULL) == 0) {
    bitset >>= 1;
    bit_idx++;
  }
  return bit_idx;
#endif
}

static inline uint32_t kwg_seek(const KWG *kwg, uint32_t node_index,
                                MachineLetter tile) {
  node_index = kwg_node_arc_index(kwg_node(kwg, node_index));
  if (node_index > 0) {
    if (kwg->sibling_tiles != NULL && tile < 64) {
      const uint64_t list_tiles = kwg->sibling_tiles[node_index];
      const uint64_t tile_bit = (uint64_t)1 << tile;
      if ((list_tiles & tile_bit) == 0) {
        return 0;
      }
      return node_index +
             (uint32_t)kwg_bit_count_64(list_tiles & (tile_bit - 1));
    }
    for (;;) {
      const uint32_t node = kwg_node(kwg, node_index);
      if (kwg_node_tile(node) == tile) {
        return node_index;
      }
      if (kwg_node_is_end(node)) {
        return 0;
      }
      node_index++;
    }
  }
  return 0;
}

static inline bool
kwg_completes_alpha_cross_set(const KWG *kwg, uint32_t node_index,
                              const Rack *rack,
                              const MachineLetter next_letter) {
  const uint16_t dist_size = rack_get_dist_size(rack);
  for (uint16_t letter = next_letter; letter < dist_size; letter++) {
    const uint16_t num_letter = rack_get_letter(rack, (MachineLetter)letter);
    for (uint16_t copy_idx = 0; copy_idx < num_letter; copy_idx++) {
      node_index = kwg_seek(kwg, node_index, (MachineLetter)letter);
      if (node_index == 0) {
        return false;
      }
    }
  }
  return kwg_node_accepts(kwg_node(kwg, node_index));
}

static inline bool kwg_accepts_alpha(const KWG *kwg, const Rack *rack) {
  return kwg_completes_alpha_cross_set(kwg, 0, rack, 1);
}

static inline uint16_t kwg_alpha_next_natural_letter(const Rack *rack,
                                                     uint16_t start_letter,
                                                     uint16_t dist_size) {
  for (uint16_t letter = start_letter; letter < dist_size; letter++) {
    if (rack_get_letter(rack, (MachineLetter)letter) > 0) {
      return letter;
    }
  }
  return dist_size;
}

// Sorted-order incremental DAWG search for kwg_accepts_alpha_with_blanks.
// Consumes all natural copies of each natural letter in ascending order and
// designates blanks in non-decreasing order (no duplicate blank permutations).
static inline bool kwg_accepts_alpha_with_blanks_recursive(
    const KWG *kwg, uint32_t node_index, const Rack *rack, uint16_t min_letter,
    uint16_t next_natural_letter, int blanks_left, uint16_t dist_size) {
  if (blanks_left == 0) {
    return kwg_completes_alpha_cross_set(kwg, node_index, rack,
                                         (MachineLetter)next_natural_letter);
  }
  uint32_t child_index = kwg_node_arc_index(kwg_node(kwg, node_index));
  if (child_index == 0 || min_letter >= dist_size) {
    return false;
  }
  if (blanks_left == 1 && next_natural_letter == dist_size &&
      kwg->accepting_tiles != NULL && dist_size <= 64) {
    const uint64_t upper_mask =
        dist_size == 64 ? UINT64_MAX : (((uint64_t)1 << dist_size) - 1);
    const uint64_t valid_mask = upper_mask & ~(((uint64_t)1 << min_letter) - 1);
    return (kwg->accepting_tiles[child_index] & valid_mask) != 0;
  }
  const uint16_t upper_letter = next_natural_letter < dist_size
                                    ? next_natural_letter
                                    : (uint16_t)(dist_size - 1);
  if (min_letter > upper_letter) {
    return false;
  }
  if (kwg->sibling_tiles != NULL && dist_size <= 64) {
    const uint64_t list_tiles = kwg->sibling_tiles[child_index];
    const uint64_t up_mask = upper_letter >= 63
                                 ? UINT64_MAX
                                 : (((uint64_t)1 << (upper_letter + 1)) - 1);
    const uint64_t lo_mask = ~(((uint64_t)1 << min_letter) - 1);
    uint64_t active = list_tiles & up_mask & lo_mask;
    for (; active != 0; active &= active - 1) {
      const uint16_t tile = (uint16_t)kwg_alpha_lowest_set_bit_64(active);
      const uint64_t tile_bit = (uint64_t)1 << tile;
      const uint32_t target_node_index =
          child_index + (uint32_t)kwg_bit_count_64(list_tiles & (tile_bit - 1));
      if (tile == next_natural_letter) {
        uint32_t cur_node = target_node_index;
        const uint16_t num_natural = rack_get_letter(rack, (MachineLetter)tile);
        for (uint16_t copy_idx = 1; copy_idx < num_natural; copy_idx++) {
          cur_node = kwg_seek(kwg, cur_node, (MachineLetter)tile);
          if (cur_node == 0) {
            return false;
          }
        }
        const uint16_t following_natural_letter = kwg_alpha_next_natural_letter(
            rack, (uint16_t)(tile + 1), dist_size);
        return kwg_accepts_alpha_with_blanks_recursive(
            kwg, cur_node, rack, tile, following_natural_letter, blanks_left,
            dist_size);
      }
      if (kwg_accepts_alpha_with_blanks_recursive(kwg, target_node_index, rack,
                                                  tile, next_natural_letter,
                                                  blanks_left - 1, dist_size)) {
        return true;
      }
    }
    return false;
  }
  for (;;) {
    const uint32_t node = kwg_node(kwg, child_index);
    const uint32_t tile_u32 = kwg_node_tile(node);
    if (tile_u32 >= dist_size || tile_u32 > upper_letter) {
      return false;
    }
    if (tile_u32 >= min_letter) {
      const uint16_t tile = (uint16_t)tile_u32;
      if (tile == next_natural_letter) {
        uint32_t cur_node = child_index;
        const uint16_t num_natural = rack_get_letter(rack, (MachineLetter)tile);
        for (uint16_t copy_idx = 1; copy_idx < num_natural; copy_idx++) {
          cur_node = kwg_seek(kwg, cur_node, (MachineLetter)tile);
          if (cur_node == 0) {
            return false;
          }
        }
        const uint16_t following_natural_letter = kwg_alpha_next_natural_letter(
            rack, (uint16_t)(tile + 1), dist_size);
        return kwg_accepts_alpha_with_blanks_recursive(
            kwg, cur_node, rack, tile, following_natural_letter, blanks_left,
            dist_size);
      }
      if (blanks_left == 1 && next_natural_letter == dist_size) {
        if (kwg_node_accepts(node)) {
          return true;
        }
      } else if (kwg_accepts_alpha_with_blanks_recursive(
                     kwg, child_index, rack, tile, next_natural_letter,
                     blanks_left - 1, dist_size)) {
        return true;
      }
    }
    if (kwg_node_is_end(node)) {
      return false;
    }
    child_index++;
  }
}

static inline bool kwg_accepts_alpha_with_blanks(const KWG *kwg,
                                                 const Rack *rack) {
  const int blanks_left = rack_get_letter(rack, 0);
  if (blanks_left == 0) {
    return kwg_accepts_alpha(kwg, rack);
  }
  const uint16_t dist_size = rack_get_dist_size(rack);
  const uint16_t first_natural_letter =
      kwg_alpha_next_natural_letter(rack, 1, dist_size);
  return kwg_accepts_alpha_with_blanks_recursive(
      kwg, 0, rack, 1, first_natural_letter, blanks_left, dist_size);
}

static inline uint64_t kwg_compute_alpha_cross_set(const KWG *kwg,
                                                   const Rack *rack) {
  uint64_t cross_set = 0;
  uint32_t node_index = kwg_get_dawg_root_node_index(kwg);
  if (node_index == 0) {
    return cross_set;
  }
  const uint16_t dist_size = rack_get_dist_size(rack);
  // Use 1 to skip the blank
  for (uint16_t letter = 1; letter < dist_size; letter++) {
    const uint16_t num_letter = rack_get_letter(rack, (MachineLetter)letter);
    for (uint16_t copy_idx = 0; copy_idx < num_letter; copy_idx++) {
      for (;;) {
        const uint32_t node = kwg_node(kwg, node_index);
        const MachineLetter tile = kwg_node_tile(node);
        if (tile > letter) {
          return cross_set;
        }
        if (tile < letter) {
          if (kwg_completes_alpha_cross_set(kwg, node_index, rack,
                                            (MachineLetter)letter)) {
            cross_set |= (uint64_t)1 << tile;
          }
          if (kwg_node_is_end(node)) {
            return cross_set;
          }
          node_index++;
        } else {
          const uint32_t next_node_index = kwg_node_arc_index(node);
          if (next_node_index == 0) {
            return cross_set;
          }
          node_index = next_node_index;
          break;
        }
      }
    }
  }
  for (;;) {
    const uint32_t node = kwg_node(kwg, node_index);
    if (kwg_completes_alpha_cross_set(kwg, node_index, rack,
                                      (MachineLetter)dist_size)) {
      cross_set |= (uint64_t)1 << kwg_node_tile(node);
    }
    if (kwg_node_is_end(node)) {
      break;
    }
    node_index++;
  }
  return cross_set;
}

#endif