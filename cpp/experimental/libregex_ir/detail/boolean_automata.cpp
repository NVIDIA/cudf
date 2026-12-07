/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <libregex_ir/detail/execution_plan.hpp>
#include <libregex_ir/detail/syntax_tree.hpp>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace regex_ir::detail {
namespace {

enum class derivative_kind : std::uint8_t {
  ZERO        = 0,
  EPSILON     = 1,
  CHARACTER   = 2,
  ALTERNATE   = 3,
  CONCATENATE = 4,
  STAR        = 5,
  ASSERTION   = 6,
};

struct expression {
  derivative_kind op;
  std::vector<std::int32_t> terms;
  bool nullable;
  std::uint64_t fingerprint;
};

struct arena {
  bool has_assertions            = false;
  bool allow_lookaround_contexts = false;
  std::map<node const*, std::int32_t> lookaround_contexts;
  std::uint64_t expression_words                      = 22;
  static constexpr std::uint64_t max_expression_words = 16U * 1024U * 1024U;
  static constexpr std::uint64_t max_cache_entries    = 1U << 20U;
  std::vector<expression> nodes{{derivative_kind::ZERO, {}, false, 1},
                                {derivative_kind::EPSILON, {}, true, 2}};
  std::map<std::vector<std::int32_t>, std::int32_t> ids{
    {{static_cast<std::int32_t>(derivative_kind::ZERO)}, 0},
    {{static_cast<std::int32_t>(derivative_kind::EPSILON)}, 1}};
  std::vector<character_predicate> predicates;
  std::map<std::string, std::int32_t> predicate_ids;
  std::map<std::tuple<std::int32_t, std::int32_t, std::int32_t>, std::int32_t> derivatives;
  std::map<std::pair<std::int32_t, std::int32_t>, bool> nullable_cache;
  std::map<std::pair<std::int32_t, std::int32_t>, std::vector<std::int32_t>> partials;
  std::vector<std::uint32_t> representatives;

  [[nodiscard]] std::uint64_t fingerprint(derivative_kind op,
                                          std::vector<std::int32_t> const& terms) const
  {
    std::uint64_t hash = 14695981039346656037ULL;
    auto mix           = [&](std::uint64_t value) { hash = (hash ^ value) * 1099511628211ULL; };

    mix(static_cast<std::uint32_t>(op));
    if (op == derivative_kind::CHARACTER) {
      auto const& predicate = predicates[terms.front()];
      mix(static_cast<std::uint32_t>(predicate.recognized));
      mix(predicate.negated);
      mix(predicate.matches_newline);
      mix(predicate.extended_newline);
      for (auto const& range : predicate.ranges) {
        mix(range.first);
        mix(range.last);
      }
    } else {
      for (auto term : terms) {
        mix(op == derivative_kind::ASSERTION ? std::uint64_t(term) : nodes[term].fingerprint);
      }
    }

    return hash;
  }

  std::int32_t intern(derivative_kind op, std::vector<std::int32_t> terms)
  {
    std::vector<std::int32_t> key{static_cast<std::int32_t>(op)};
    key.insert(key.end(), terms.begin(), terms.end());
    if (auto it = ids.find(key); it != ids.end()) { return it->second; }
    std::uint64_t words = 2 * static_cast<std::uint64_t>(terms.size()) + 11;
    if (nodes.size() >= 100000 || words > max_expression_words - expression_words) {
      throw std::runtime_error("derivative expression budget");
    }
    expression_words += words;
    bool nullable =
      op == derivative_kind::STAR ||
      (op == derivative_kind::ALTERNATE
         ? std::ranges::any_of(terms, [&](std::int32_t n) { return nodes[n].nullable; })
         : op == derivative_kind::CONCATENATE &&
             std::ranges::all_of(terms, [&](std::int32_t n) { return nodes[n].nullable; }));
    auto id = static_cast<std::int32_t>(nodes.size());
    ids.emplace(std::move(key), id);
    auto structural_fingerprint = fingerprint(op, terms);
    nodes.push_back({op, std::move(terms), nullable, structural_fingerprint});
    return id;
  }

  std::int32_t alt(std::vector<std::int32_t> terms)
  {
    std::vector<std::int32_t> flat;
    for (std::int32_t n : terms) {
      if (n == 0) { continue; }
      if (nodes[n].op == derivative_kind::ALTERNATE) {
        flat.insert(flat.end(), nodes[n].terms.begin(), nodes[n].terms.end());
      } else {
        flat.push_back(n);
      }
    }

    // Stable structural ordering avoids tying residual traversal to the order
    // in which expression nodes happened to be allocated. Full keys still
    // determine equality; a fingerprint collision cannot merge expressions.
    std::ranges::sort(flat, [&](std::int32_t left, std::int32_t right) {
      return std::pair{nodes[left].fingerprint, left} < std::pair{nodes[right].fingerprint, right};
    });

    flat.erase(std::ranges::unique(flat).begin(), flat.end());
    return flat.empty()       ? 0
           : flat.size() == 1 ? flat.front()
                              : intern(derivative_kind::ALTERNATE, std::move(flat));
  }

  std::int32_t cat(std::vector<std::int32_t> terms)
  {
    std::vector<std::int32_t> flat;
    for (std::int32_t n : terms) {
      if (n == 0) { return 0; }
      if (n == 1) { continue; }
      if (nodes[n].op == derivative_kind::CONCATENATE) {
        flat.insert(flat.end(), nodes[n].terms.begin(), nodes[n].terms.end());
      } else {
        flat.push_back(n);
      }
    }

    return flat.empty()       ? 1
           : flat.size() == 1 ? flat.front()
                              : intern(derivative_kind::CONCATENATE, std::move(flat));
  }

  std::int32_t repeat(std::int32_t n)
  {
    return n < 2                                  ? 1
           : nodes[n].op == derivative_kind::STAR ? n
                                                  : intern(derivative_kind::STAR, {n});
  }

  std::int32_t convert(node const& value)
  {
    switch (value.kind) {
      case node_kind::EMPTY: return 1;
      case node_kind::GROUP: return convert(*value.children.front());
      case node_kind::PREDICATE: {
        std::string signature =
          std::to_string(static_cast<std::int32_t>(value.predicate.recognized)) + ":" +
          std::to_string(value.predicate.negated) + ":" +
          std::to_string(value.predicate.matches_newline) + ":" +
          std::to_string(value.predicate.extended_newline);
        for (auto r : value.predicate.ranges) {
          signature += ":" + std::to_string(r.first) + "-" + std::to_string(r.last);
        }
        auto [it, inserted] = predicate_ids.emplace(signature, predicates.size());
        if (inserted) { predicates.push_back(value.predicate); }
        return intern(derivative_kind::CHARACTER, {it->second});
      }

      case node_kind::CONCATENATE: {
        std::vector<std::int32_t> terms;
        for (std::uint64_t i = 0; i < value.children.size(); ++i) {
          auto const& child = *value.children[i];
          terms.push_back(convert(child));
        }

        return cat(std::move(terms));
      }

      case node_kind::ALTERNATE: {
        std::vector<std::int32_t> terms;
        for (auto const& child : value.children) {
          terms.push_back(convert(*child));
        }
        return alt(std::move(terms));
      }

      case node_kind::REPEAT: {
        auto child = convert(*value.children.front());
        if (value.minimum > 1000 || (value.maximum != unbounded_repeat && value.maximum > 1000)) {
          throw std::runtime_error("repeat bound budget");
        }
        std::vector<std::int32_t> terms(value.minimum, child);
        if (value.maximum == unbounded_repeat) {
          terms.push_back(repeat(child));
        } else {
          for (auto i = value.minimum; i < value.maximum; ++i) {
            terms.push_back(alt({1, child}));
          }
        }
        return cat(std::move(terms));
      }

      case node_kind::ASSERTION:
        if (allow_lookaround_contexts) {
          throw std::runtime_error("anchor uses the position-oracle fallback");
        }
        has_assertions = true;
        if (value.assertion > assertion_kind::END_LINE) {
          throw std::runtime_error("unsupported derivative assertion");
        }
        return intern(derivative_kind::ASSERTION, {static_cast<std::int32_t>(value.assertion)});
      case node_kind::LOOKAROUND: {
        if (!allow_lookaround_contexts) {
          throw std::runtime_error("lookaround not represented by language-only derivatives");
        }
        auto [context, added] = lookaround_contexts.emplace(&value, lookaround_contexts.size());
        if (lookaround_contexts.size() > 3) {
          throw std::runtime_error("derivative context budget");
        }
        has_assertions = true;
        return intern(derivative_kind::ASSERTION, {context->second, value.negative ? 1 : 0});
      }
    }

    throw std::runtime_error("unknown AST node");
  }

  bool nullable_at(std::int32_t id, std::int32_t context)
  {
    if (!has_assertions) { return nodes[id].nullable; }
    auto key = std::pair{id, context};
    if (auto it = nullable_cache.find(key); it != nullable_cache.end()) { return it->second; }
    auto const& n = nodes[id];
    bool result   = false;
    switch (n.op) {
      case derivative_kind::ZERO:
      case derivative_kind::CHARACTER: break;
      case derivative_kind::EPSILON:
      case derivative_kind::STAR: result = true; break;
      case derivative_kind::ASSERTION:
        result = (context & (1 << n.terms.front())) != 0;
        if (n.terms.size() > 1 && n.terms[1]) { result = !result; }
        break;
      case derivative_kind::ALTERNATE:
        result =
          std::ranges::any_of(n.terms, [&](std::int32_t v) { return nullable_at(v, context); });
        break;
      case derivative_kind::CONCATENATE:
        result =
          std::ranges::all_of(n.terms, [&](std::int32_t v) { return nullable_at(v, context); });
        break;
    }

    if (nullable_cache.size() + derivatives.size() + partials.size() >= max_cache_entries) {
      throw std::runtime_error("derivative cache budget");
    }
    nullable_cache[key] = result;
    return result;
  }

  std::int32_t derive(std::int32_t id, std::int32_t cls, std::int32_t context)
  {
    auto key = std::tuple{id, cls, context};
    if (auto it = derivatives.find(key); it != derivatives.end()) { return it->second; }
    auto n              = nodes[id];
    std::int32_t result = 0;
    switch (n.op) {
      case derivative_kind::ZERO:
      case derivative_kind::EPSILON:
      case derivative_kind::ASSERTION: break;
      case derivative_kind::CHARACTER:
        result = predicates[n.terms.front()].matches(representatives[cls]) ? 1 : 0;
        break;
      case derivative_kind::ALTERNATE: {
        std::vector<std::int32_t> values;
        for (std::int32_t v : n.terms) {
          values.push_back(derive(v, cls, context));
        }
        result = alt(std::move(values));
        break;
      }

      case derivative_kind::CONCATENATE: {
        std::vector<std::int32_t> values;
        for (std::uint64_t i = 0; i < n.terms.size(); ++i) {
          std::vector<std::int32_t> tail{derive(n.terms[i], cls, context)};
          tail.insert(tail.end(), n.terms.begin() + i + 1, n.terms.end());
          values.push_back(cat(std::move(tail)));
          if (!nullable_at(n.terms[i], context)) { break; }
        }

        result = alt(std::move(values));
        break;
      }

      case derivative_kind::STAR: result = cat({derive(n.terms.front(), cls, context), id}); break;
    }

    if (nullable_cache.size() + derivatives.size() + partials.size() >= max_cache_entries) {
      throw std::runtime_error("derivative cache budget");
    }
    derivatives[key] = result;
    return result;
  }

  std::vector<std::int32_t> partial(std::int32_t id, std::int32_t cls)
  {
    auto key = std::pair{id, cls};
    if (auto it = partials.find(key); it != partials.end()) { return it->second; }
    auto n = nodes[id];
    std::vector<std::int32_t> result;
    switch (n.op) {
      case derivative_kind::ZERO:
      case derivative_kind::EPSILON:
      case derivative_kind::ASSERTION: break;
      case derivative_kind::CHARACTER:
        if (predicates[n.terms.front()].matches(representatives[cls])) { result.push_back(1); }
        break;
      case derivative_kind::ALTERNATE:
        for (std::int32_t v : n.terms) {
          auto r = partial(v, cls);
          result.insert(result.end(), r.begin(), r.end());
        }

        break;
      case derivative_kind::CONCATENATE:
        for (std::uint64_t i = 0; i < n.terms.size(); ++i) {
          for (std::int32_t v : partial(n.terms[i], cls)) {
            std::vector<std::int32_t> tail{v};
            tail.insert(tail.end(), n.terms.begin() + i + 1, n.terms.end());
            result.push_back(cat(std::move(tail)));
          }

          if (!nullable_at(n.terms[i], 0)) { break; }
        }

        break;
      case derivative_kind::STAR:
        for (std::int32_t v : partial(n.terms.front(), cls)) {
          result.push_back(cat({v, id}));
        }
        break;
    }

    std::ranges::sort(result);
    result.erase(std::ranges::unique(result).begin(), result.end());
    if (nullable_cache.size() + derivatives.size() + partials.size() >= max_cache_entries) {
      throw std::runtime_error("derivative cache budget");
    }
    partials[key] = result;
    return result;
  }
};

struct position_sets {
  struct fragment {
    std::uint64_t first = 0;
    std::uint64_t last  = 0;
    bool nullable       = false;
  };

  arena const& expressions;
  std::vector<std::int32_t> predicates;
  std::vector<std::uint64_t> follow;

  fragment build(std::int32_t id)
  {
    auto const& expression = expressions.nodes[id];
    switch (expression.op) {
      case derivative_kind::ZERO: return {};
      case derivative_kind::EPSILON: return {0, 0, true};
      case derivative_kind::ASSERTION: throw std::runtime_error("Boolean NFA assertion");
      case derivative_kind::CHARACTER: {
        if (predicates.size() >= 63) { throw std::runtime_error("Boolean position budget"); }
        auto bit = std::uint64_t{1} << predicates.size();
        predicates.push_back(expression.terms.front());
        follow.push_back(0);
        return {bit, bit, false};
      }

      case derivative_kind::ALTERNATE: {
        fragment result;
        for (auto child : expression.terms) {
          auto next = build(child);
          result.first |= next.first;
          result.last |= next.last;
          result.nullable |= next.nullable;
        }

        return result;
      }

      case derivative_kind::CONCATENATE: {
        fragment result{0, 0, true};
        for (auto child : expression.terms) {
          auto next = build(child);
          for (auto bits = result.last; bits; bits &= bits - 1) {
            follow[std::countr_zero(bits)] |= next.first;
          }
          result.first |= result.nullable ? next.first : 0;
          result.last = next.last | (next.nullable ? result.last : 0);
          result.nullable &= next.nullable;
        }

        return result;
      }

      case derivative_kind::STAR: {
        auto result = build(expression.terms.front());
        for (auto bits = result.last; bits; bits &= bits - 1) {
          follow[std::countr_zero(bits)] |= result.first;
        }
        result.nullable = true;
        return result;
      }
    }

    throw std::runtime_error("Boolean position node");
  }
};

boolean_nfa_machine construct_follow(position_sets const& positions,
                                     position_sets::fragment root,
                                     deterministic_machine const& alphabet,
                                     bool factor)
{
  auto marker                          = std::uint64_t{1} << positions.predicates.size();
  std::vector<std::uint64_t> remaining = positions.follow;
  for (auto bits = root.last; bits; bits &= bits - 1) {
    remaining[std::countr_zero(bits)] |= marker;
  }
  std::vector<std::uint64_t> family;
  std::map<std::uint64_t, std::uint32_t> ids;
  auto intern = [&](std::uint64_t value) {
    auto [found, inserted] = ids.emplace(value, family.size());
    if (inserted) {
      if (family.size() >= 64) { throw std::runtime_error("Boolean NFA state budget"); }
      family.push_back(value);
    }

    return found->second;
  };

  intern(root.first | (root.nullable ? marker : 0));
  std::vector<std::uint64_t> decompositions(remaining.size());
  if (!factor) {
    for (std::uint64_t position = 0; position < remaining.size(); ++position) {
      decompositions[position] = std::uint64_t{1} << intern(remaining[position]);
    }
  } else {
    auto partition = [&](auto&& self, std::uint64_t begin, std::uint64_t end) -> void {
      if (begin == end) { return; }
      auto common = remaining[begin];
      for (auto index = begin + 1; index < end; ++index) {
        common &= remaining[index];
      }
      if (common) {
        auto bit = std::uint64_t{1} << intern(common);
        for (auto index = begin; index < end; ++index) {
          decompositions[index] |= bit;
          remaining[index] &= ~common;
        }
      }

      if (end - begin > 1) {
        auto middle = begin + (end - begin) / 2;
        self(self, begin, middle);
        self(self, middle, end);
      }
    };

    partition(partition, 0, remaining.size());
  }

  boolean_nfa_machine result;
  result.alphabet         = alphabet;
  result.states           = family.size();
  auto const& expressions = positions.expressions;
  for (std::uint64_t state = 0; state < family.size(); ++state) {
    if (family[state] & marker) { result.accept_mask |= std::uint64_t{1} << state; }
    for (auto representative : expressions.representatives) {
      std::uint64_t targets = 0;
      for (auto bits = family[state] & ~marker; bits; bits &= bits - 1) {
        auto position = static_cast<std::int32_t>(std::countr_zero(bits));
        if (expressions.predicates[positions.predicates[position]].matches(representative)) {
          targets |= decompositions[position];
        }
      }

      result.transitions.push_back(targets);
    }
  }

  return result;
}

struct pointed_circuit {
  struct tree_node {
    derivative_kind kind;
    std::uint32_t left      = 0;
    std::uint32_t right     = 0;
    std::uint32_t bit       = 0;
    std::uint32_t predicate = 0;
    bool nullable           = false;
  };

  arena const& expressions;
  std::vector<tree_node> tree;
  pointed_machine result;
  std::map<std::tuple<pointed_gate_kind, std::uint32_t, std::uint32_t>, std::uint32_t> ids;
  std::uint32_t leaves = 0;

  std::uint32_t gate(pointed_gate_kind kind, std::uint32_t left = 0, std::uint32_t right = 0)
  {
    auto [found, added] = ids.emplace(std::tuple{kind, left, right}, result.gates.size());
    if (added) {
      if (result.gates.size() >= 192) { throw std::runtime_error("pointed circuit budget"); }
      result.gates.push_back(
        {kind, static_cast<std::uint16_t>(left), static_cast<std::uint16_t>(right)});
    }

    return found->second;
  }

  std::uint32_t combine(pointed_gate_kind kind, std::uint32_t left, std::uint32_t right)
  {
    if (kind == pointed_gate_kind::AND) {
      if (!left || !right) { return 0; }
      if (left == 1) { return right; }
      if (right == 1) { return left; }
    } else {
      if (left == 1 || right == 1) { return 1; }
      if (!left) { return right; }
      if (!right) { return left; }
    }

    if (left == right) { return left; }
    return gate(kind, std::ranges::min(left, right), std::ranges::max(left, right));
  }

  std::uint32_t append(tree_node value)
  {
    if (tree.size() >= 128) { throw std::runtime_error("pointed tree budget"); }
    tree.push_back(value);
    return static_cast<std::uint32_t>(tree.size() - 1);
  }

  std::uint32_t build(std::int32_t expression)
  {
    auto const& value = expressions.nodes[expression];
    if (value.op == derivative_kind::ASSERTION) { throw std::runtime_error("pointed assertion"); }
    if (value.op == derivative_kind::CHARACTER) {
      if (leaves >= 64) { throw std::runtime_error("pointed position budget"); }
      return append(
        {value.op, 0, 0, leaves++, static_cast<std::uint32_t>(value.terms.front()), false});
    }

    if (value.op == derivative_kind::ZERO || value.op == derivative_kind::EPSILON) {
      return append({value.op, 0, 0, 0, 0, value.nullable});
    }
    auto left = build(value.terms.front());
    if (value.op == derivative_kind::STAR) { return append({value.op, left, 0, 0, 0, true}); }
    for (std::uint64_t index = 1; index < value.terms.size(); ++index) {
      auto right    = build(value.terms[index]);
      bool nullable = value.op == derivative_kind::ALTERNATE
                        ? tree[left].nullable || tree[right].nullable
                        : tree[left].nullable && tree[right].nullable;
      left          = append({value.op, left, right, 0, 0, nullable});
    }

    return left;
  }

  std::vector<std::uint32_t> fold(std::vector<std::uint32_t> const& marks)
  {
    std::vector<std::uint32_t> finals(tree.size());
    for (std::uint64_t index = 0; index < tree.size(); ++index) {
      auto const& node = tree[index];
      if (node.kind == derivative_kind::CHARACTER) {
        finals[index] = marks[node.bit];
      } else if (node.kind == derivative_kind::ALTERNATE) {
        finals[index] = combine(pointed_gate_kind::OR, finals[node.left], finals[node.right]);
      } else if (node.kind == derivative_kind::CONCATENATE) {
        finals[index] = combine(pointed_gate_kind::OR,
                                finals[node.right],
                                tree[node.right].nullable ? finals[node.left] : 0);
      } else if (node.kind == derivative_kind::STAR) {
        finals[index] = finals[node.left];
      }
    }

    return finals;
  }

  pointed_machine construct(std::int32_t expression, deterministic_machine const& alphabet)
  {
    auto root = build(expression);
    gate(pointed_gate_kind::ZERO);
    gate(pointed_gate_kind::ONE);
    gate(pointed_gate_kind::SEED);
    std::vector<std::uint32_t> old(leaves);
    for (std::uint32_t bit = 0; bit < leaves; ++bit) {
      old[bit] = gate(pointed_gate_kind::OLD, bit);
    }
    auto finals = fold(old);
    std::vector<std::uint32_t> incoming(tree.size());
    incoming[root] = 2;
    for (std::uint64_t cursor = tree.size(); cursor; --cursor) {
      auto index       = cursor - 1;
      auto const& node = tree[index];
      if (node.kind == derivative_kind::ALTERNATE) {
        incoming[node.left] = incoming[node.right] = incoming[index];
      } else if (node.kind == derivative_kind::CONCATENATE) {
        incoming[node.left]  = incoming[index];
        incoming[node.right] = combine(
          pointed_gate_kind::OR, finals[node.left], tree[node.left].nullable ? incoming[index] : 0);
      } else if (node.kind == derivative_kind::STAR) {
        incoming[node.left] = combine(pointed_gate_kind::OR, incoming[index], finals[node.left]);
      }
    }

    std::vector<std::uint32_t> updated(leaves);
    for (std::uint64_t index = 0; index < tree.size(); ++index) {
      auto const& node = tree[index];
      if (node.kind == derivative_kind::CHARACTER) {
        updated[node.bit] = combine(pointed_gate_kind::AND,
                                    incoming[index],
                                    gate(pointed_gate_kind::PREDICATE, node.predicate));
      }
    }

    result.accept = fold(updated)[root];
    for (auto update : updated) {
      result.updates.push_back(update);
    }
    std::vector<bool> needed(result.gates.size());
    auto mark = [&](auto&& self, std::uint32_t index) -> void {
      if (needed[index]) { return; }
      needed[index]     = true;
      auto const& value = result.gates[index];
      if (value.kind == pointed_gate_kind::AND || value.kind == pointed_gate_kind::OR) {
        self(self, value.left);
        self(self, value.right);
      }
    };

    mark(mark, result.accept);
    for (auto update : result.updates) {
      mark(mark, update);
    }
    std::vector<std::uint16_t> mapping(result.gates.size());
    std::vector<pointed_gate> compact;
    for (std::uint64_t index = 0; index < result.gates.size(); ++index) {
      if (!needed[index]) { continue; }
      mapping[index] = compact.size();
      auto value     = result.gates[index];
      if (value.kind == pointed_gate_kind::AND || value.kind == pointed_gate_kind::OR) {
        value.left  = mapping[value.left];
        value.right = mapping[value.right];
      }

      compact.push_back(value);
    }

    result.accept = mapping[result.accept];
    for (auto& update : result.updates) {
      update = mapping[update];
    }
    result.gates    = std::move(compact);
    result.nullable = tree[root].nullable;
    result.alphabet = alphabet;
    for (auto representative : expressions.representatives) {
      std::uint64_t mask = 0;
      for (std::uint64_t predicate = 0; predicate < expressions.predicates.size(); ++predicate) {
        if (expressions.predicates[predicate].matches(representative)) {
          mask |= std::uint64_t{1} << predicate;
        }
      }
      result.predicate_masks.push_back(mask);
    }

    return std::move(result);
  }
};

}  // namespace

std::optional<pointed_machine> make_pointed_machine(
  instruction_ir const& ir,
  std::vector<std::uint32_t> const& representatives,
  deterministic_machine const& alphabet)
{
  try {
    auto ast = parse_syntax_tree(ir.pattern_text(), ir.options);
    arena expressions;
    expressions.representatives = representatives;
    auto root                   = expressions.convert(*ast);
    if (expressions.has_assertions || expressions.predicates.size() > 64) { return std::nullopt; }
    pointed_circuit circuit{expressions, {}, {}, {}, 0};
    return circuit.construct(root, alphabet);
  } catch (std::exception const&) {
    return std::nullopt;
  }
}

std::vector<boolean_nfa_machine> make_boolean_nfa_candidates(
  instruction_ir const& ir,
  std::vector<std::uint32_t> const& representatives,
  deterministic_machine const& alphabet)
{
  std::vector<boolean_nfa_machine> result;
  if (representatives.size() * 64 > ir.options.limits.max_transitions) { return result; }
  try {
    auto ast = parse_syntax_tree(ir.pattern_text(), ir.options);
    arena expressions;
    expressions.representatives = representatives;
    auto root                   = expressions.convert(*ast);
    if (expressions.has_assertions || representatives.size() > 128) { return result; }
    try {
      boolean_nfa_machine partial;
      partial.alphabet = alphabet;
      std::vector<std::int32_t> states{root};
      std::map<std::int32_t, std::uint32_t> ids{{root, 0}};
      for (std::uint64_t state = 0; state < states.size(); ++state) {
        if (expressions.nullable_at(states[state], 0)) {
          partial.accept_mask |= std::uint64_t{1} << state;
        }
        for (std::uint64_t cls = 0; cls < representatives.size(); ++cls) {
          std::uint64_t targets = 0;
          for (auto residual : expressions.partial(states[state], cls)) {
            auto [found, inserted] = ids.emplace(residual, states.size());
            if (inserted) {
              if (states.size() >= 64) { throw std::runtime_error("Boolean residual budget"); }
              states.push_back(residual);
            }

            targets |= std::uint64_t{1} << found->second;
          }

          partial.transitions.push_back(targets);
        }
      }

      partial.states = states.size();
      result.push_back(std::move(partial));
    } catch (std::runtime_error const&) {
      // Independent construction budgets do not suppress other candidates.
    }

    position_sets positions{expressions, {}, {}};
    auto first = positions.build(root);
    for (bool factor : {false, true}) {
      try {
        result.push_back(construct_follow(positions, first, alphabet, factor));
      } catch (std::runtime_error const&) {
      }
    }
  } catch (std::exception const&) {
  }

  return result;
}

std::optional<context_derivative_machine> make_context_derivative_machine(
  instruction_ir const& ir,
  std::vector<std::uint32_t> const& representatives,
  deterministic_machine const& alphabet)
{
  if (ir.lookarounds.empty() || ir.lookarounds.size() > 3 || representatives.size() > 128) {
    return std::nullopt;
  }
  try {
    auto ast = parse_syntax_tree(ir.pattern_text(), ir.options);
    arena expressions;
    expressions.allow_lookaround_contexts = true;
    expressions.representatives           = representatives;
    auto root                             = expressions.convert(*ast);
    if (expressions.lookaround_contexts.size() != ir.lookarounds.size()) { return std::nullopt; }
    if (ir.control.scan_input) {
      character_predicate any;
      any.ranges.push_back({0, 0x10ffff});
      auto id = static_cast<std::int32_t>(expressions.predicates.size());
      expressions.predicates.push_back(std::move(any));
      root = expressions.cat({expressions.repeat(expressions.intern(
                                derivative_kind::CHARACTER, {static_cast<std::int32_t>(id)})),
                              root});
    }

    context_derivative_machine result;
    result.alphabet            = alphabet;
    result.alphabet.dead_state = 65535;
    result.contexts            = std::uint16_t{1} << ir.lookarounds.size();
    std::vector<std::int32_t> states{root};
    std::map<std::int32_t, std::uint16_t> ids{{root, 0}};
    for (std::uint64_t state = 0; state < states.size(); ++state) {
      if (states.size() * result.contexts * representatives.size() >
          std::ranges::min(std::uint64_t{65536},
                           static_cast<std::uint64_t>(ir.options.limits.max_transitions))) {
        return std::nullopt;
      }
      for (std::int32_t context = 0; context < result.contexts; ++context) {
        result.accepts.push_back(expressions.nullable_at(states[state], context));
        for (std::uint64_t cls = 0; cls < representatives.size(); ++cls) {
          auto residual       = expressions.derive(states[state], cls, context);
          auto [found, added] = ids.emplace(residual, states.size());
          if (added) {
            if (states.size() >=
                std::ranges::min(std::uint64_t{128},
                                 static_cast<std::uint64_t>(ir.options.limits.max_states))) {
              return std::nullopt;
            }
            states.push_back(residual);
          }

          if (residual == 0) { result.alphabet.dead_state = found->second; }
          result.transitions.push_back(found->second);
        }
      }
    }

    result.alphabet.state_count = states.size();
    return result;
  } catch (std::exception const&) {
    return std::nullopt;
  }
}

std::optional<deterministic_machine> make_boolean_derivative_machine(
  instruction_ir const& ir, std::vector<std::uint32_t> const& reps, deterministic_machine machine)
{
  try {
    auto ast = parse_syntax_tree(ir.pattern_text(), ir.options);
    arena a;
    a.representatives = reps;
    std::int32_t root = a.convert(*ast);
    for (auto const& n : a.nodes) {
      if (n.op == derivative_kind::ASSERTION) {
        machine.assertion_mask |= static_cast<std::uint8_t>(1U << n.terms.front());
      }
    }
    if (ir.control.scan_input) {
      character_predicate any;
      any.ranges.push_back({0, 0x10ffff});
      auto id = static_cast<std::int32_t>(a.predicates.size());
      a.predicates.push_back(any);
      root = a.cat({a.repeat(a.intern(derivative_kind::CHARACTER, {id})), root});
    }

    std::vector<std::uint8_t> contexts;
    for (std::int32_t mask = 0; mask < 64; ++mask) {
      auto relevant = static_cast<std::uint8_t>(mask & machine.assertion_mask);
      if (std::ranges::find(contexts, relevant) == contexts.end()) { contexts.push_back(relevant); }
    }

    machine.assertion_aware      = true;
    machine.state_mask           = 32767;
    machine.scan_input           = ir.control.scan_input;
    machine.boundary_class_count = contexts.size();
    machine.dead_state           = 65535;
    std::vector<std::int32_t> states{root};
    std::map<std::int32_t, std::uint16_t> ids{{root, 0}};
    for (std::uint64_t state = 0; state < states.size(); ++state) {
      if (states.size() * contexts.size() * reps.size() >
          std::ranges::min(std::uint64_t{262144},
                           static_cast<std::uint64_t>(ir.options.limits.max_transitions))) {
        return std::nullopt;
      }
      for (auto context : contexts) {
        bool accepts = a.nullable_at(states[state], context);
        machine.boundary_accepts.push_back(accepts);
        for (std::uint64_t cls = 0; cls < reps.size(); ++cls) {
          std::int32_t residual = a.derive(states[state], cls, context);
          auto [it, added]      = ids.emplace(residual, states.size());
          if (added) {
            if (states.size() >=
                std::ranges::min(std::uint64_t{4096},
                                 static_cast<std::uint64_t>(ir.options.limits.max_states))) {
              return std::nullopt;
            }
            states.push_back(residual);
          }

          if (residual == 0) { machine.dead_state = it->second; }
          machine.transitions.push_back(it->second | (accepts ? 0x8000U : 0U));
        }
      }
    }

    machine.initial_state = 0;
    machine.state_count   = states.size();
    if (machine.transitions.size() * 2 > 32768) { machine.transition_address_space = 1; }
    return machine;
  } catch (std::exception const&) {
    return std::nullopt;
  }
}

std::optional<glushkov_machine> make_partial_derivative_machine(
  instruction_ir const& ir, std::vector<std::uint32_t> const& reps, deterministic_machine alphabet)
{
  try {
    auto ast = parse_syntax_tree(ir.pattern_text(), ir.options);
    arena a;
    a.representatives = reps;
    std::int32_t root = a.convert(*ast);
    if (std::ranges::any_of(a.nodes,
                            [](auto const& n) { return n.op == derivative_kind::ASSERTION; }) ||
        a.nullable_at(root, 0)) {
      return std::nullopt;
    }
    if (reps.size() * 64 > ir.options.limits.max_transitions) { return std::nullopt; }
    std::vector<std::int32_t> states{root};
    std::map<std::int32_t, std::int32_t> ids{{root, 0}};
    std::vector<std::vector<std::uint64_t>> edges;
    glushkov_machine machine;
    machine.alphabet      = std::move(alphabet);
    machine.scan_input    = ir.control.scan_input;
    machine.accept_at_end = ir.control.require_end;
    for (std::uint64_t state = 0; state < states.size(); ++state) {
      if (a.nullable_at(states[state], 0)) { machine.accept_mask |= std::uint64_t{1} << state; }
      std::vector<std::uint64_t> row;
      for (std::uint64_t cls = 0; cls < reps.size(); ++cls) {
        std::uint64_t targets = 0;
        for (std::int32_t residual : a.partial(states[state], cls)) {
          auto [it, added] = ids.emplace(residual, states.size());
          if (added) {
            if (states.size() >= 64) { return std::nullopt; }
            states.push_back(residual);
          }

          targets |= std::uint64_t{1} << it->second;
        }

        row.push_back(targets);
      }

      edges.push_back(std::move(row));
    }

    machine.position_count = states.size();
    machine.reach_masks.resize(reps.size());
    std::vector<std::uint64_t> follow(states.size());
    for (std::uint64_t state = 0; state < states.size(); ++state) {
      for (std::uint64_t cls = 0; cls < reps.size(); ++cls) {
        follow[state] |= edges[state][cls];
        machine.reach_masks[cls] |= edges[state][cls];
      }
    }

    // A sufficient exact factorization: every symbol-dependent edge relation is
    // the shared follow relation intersected with the destination reach mask.
    for (std::uint64_t state = 0; state < states.size(); ++state) {
      for (std::uint64_t cls = 0; cls < reps.size(); ++cls) {
        if (edges[state][cls] != (follow[state] & machine.reach_masks[cls])) {
          return std::nullopt;
        }
      }
    }
    machine.first_set = follow[0];
    if (!machine.first_set || !machine.accept_mask) { return std::nullopt; }
    std::map<std::int32_t, std::uint64_t> spans;
    for (std::uint64_t state = 0; state < states.size(); ++state) {
      auto targets = follow[state];
      while (targets) {
        auto next = static_cast<std::int32_t>(std::countr_zero(targets));
        targets &= targets - 1;
        std::int32_t delta = next - static_cast<std::int32_t>(state);
        if (delta > 0) {
          spans[delta] |= std::uint64_t{1} << state;
        } else {
          machine.exception_mask |= std::uint64_t{1} << state;
          machine.exception_successors[state] |= std::uint64_t{1} << next;
        }
      }
    }

    std::vector<std::pair<std::int32_t, std::uint64_t>> ordered(spans.begin(), spans.end());
    std::ranges::stable_sort(ordered, [](auto const& a, auto const& b) {
      return std::popcount(a.second) > std::popcount(b.second);
    });

    for (std::uint64_t i = 0; i < ordered.size(); ++i) {
      auto [shift, mask] = ordered[i];
      if (i < 8) {
        machine.shifts.push_back({mask, static_cast<std::uint8_t>(shift)});
      } else {
        while (mask) {
          auto state = static_cast<std::int32_t>(std::countr_zero(mask));
          mask &= mask - 1;
          machine.exception_mask |= std::uint64_t{1} << state;
          machine.exception_successors[state] |= std::uint64_t{1} << (state + shift);
        }
      }
    }

    return machine;
  } catch (std::exception const&) {
    return std::nullopt;
  }
}

}  // namespace regex_ir::detail
