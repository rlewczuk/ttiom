// SPDX-License-Identifier: Apache-2.0

#include "host_emu.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

namespace ttiom::placement::sweep {

namespace {

std::string ref_text(std::uint16_t layer, Expert e) {
    return "layer " + std::to_string(layer) + " expert " + std::to_string(e);
}

}  // namespace

HostEmu::HostEmu(const HostBudget& budget, std::uint16_t layers, std::uint16_t experts, std::span<const float> heat) :
    layers_(layers), experts_(experts), cls_of_(budget.record_class) {
    const std::size_t n_experts = std::size_t{layers} * experts;
    if (budget.classes.empty() || cls_of_.size() != n_experts || heat.size() != n_experts) {
        throw std::invalid_argument("host_emu: the budget's classes, record classes or heat do not fit the model");
    }
    for (const HostClass& hc : budget.classes) {
        const auto first = static_cast<std::uint32_t>(class_of_slot_.size());
        classes_.push_back(Class{
            .slot_bytes = hc.slot_bytes,
            .slots = hc.slots,
            .floor = hc.reserve_floor,
            .first = first,
            .free = hc.slots});
        class_of_slot_.insert(class_of_slot_.end(), hc.slots, static_cast<std::uint8_t>(classes_.size() - 1));
    }
    const std::size_t n = class_of_slot_.size();
    state_.assign(n, SlotState::free);
    expert_of_.assign(n, -1);
    slot_of_.assign(n_experts, -1);
    tail_.assign(n_experts, 0);
    computed_.assign(n, 0);
    needs_read_.assign(n, 0);
    landed_.assign(n, 0);
    done_outcome_.assign(n, 1);
    noread_.assign(n, 0);
    cancelled_.assign(n, 0);
    prev_.assign(n, -1);
    next_.assign(n, -1);
    in_list_.assign(n, none);
    transient_at_.assign(n, -1);
    load_of_slot_.assign(n, -1);
    waste_.assign(n, 0);
    heat_.assign(heat.begin(), heat.end());
}

std::size_t HostEmu::index(std::uint16_t layer, Expert e) const {
    if (layer >= layers_ || e < 0 || e >= experts_) {
        throw std::invalid_argument("host_emu: " + ref_text(layer, e) + " out of range");
    }
    return std::size_t{layer} * experts_ + static_cast<std::size_t>(e);
}

std::int32_t HostEmu::find(std::uint16_t layer, Expert e) const { return slot_of_[index(layer, e)]; }

bool HostEmu::holds_bytes(std::uint16_t layer, Expert e) const {
    const std::int32_t s = find(layer, e);
    if (s < 0) {
        return false;
    }
    const auto u = static_cast<std::size_t>(s);
    return state_[u] == SlotState::resident || (state_[u] == SlotState::transient && landed_[u] != 0) ||
           lingering(static_cast<std::uint32_t>(s));
}

std::optional<std::uint32_t> HostEmu::loading_id(std::uint32_t s) const {
    const std::int32_t at = load_of_slot_[s];
    return at < 0 ? std::nullopt : std::optional<std::uint32_t>(loads_[static_cast<std::size_t>(at)].id);
}

std::uint32_t HostEmu::free_slots(std::size_t c) const {
    const Class& k = classes_.at(c);
    std::uint32_t n = 0;
    for (std::uint32_t s = k.first; s < k.first + k.slots; ++s) {
        n += state_[s] == SlotState::free && expert_of_[s] < 0 ? 1 : 0;
    }
    return n;
}

std::uint32_t HostEmu::lingering_slots(std::size_t c) const {
    const Class& k = classes_.at(c);
    std::uint32_t n = 0;
    for (std::uint32_t s = k.first; s < k.first + k.slots; ++s) {
        n += lingering(s) ? 1 : 0;
    }
    return n;
}

void HostEmu::set_state(std::uint32_t s, SlotState to) {
    Class& k = classes_[class_of_slot_[s]];
    k.free += (to == SlotState::free ? 1 : 0);
    k.free -= (state_[s] == SlotState::free ? 1 : 0);
    state_[s] = to;
}

void HostEmu::map(std::uint32_t s, std::uint32_t ei) {
    expert_of_[s] = static_cast<std::int32_t>(ei);
    slot_of_[ei] = static_cast<std::int32_t>(s);
}

void HostEmu::unmap(std::uint32_t s) {
    if (expert_of_[s] >= 0) {
        slot_of_[static_cast<std::size_t>(expert_of_[s])] = -1;
        expert_of_[s] = -1;
    }
}

void HostEmu::clear_bits(std::uint32_t s) { computed_[s] = needs_read_[s] = noread_[s] = cancelled_[s] = 0; }

void HostEmu::push(std::uint32_t s, List l) {
    Class& k = classes_[class_of_slot_[s]];
    std::int32_t& head = l == freed ? k.freed_head : k.ling_head;
    std::int32_t& tail = l == freed ? k.freed_tail : k.ling_tail;
    prev_[s] = tail;
    next_[s] = -1;
    if (tail >= 0) {
        next_[static_cast<std::size_t>(tail)] = static_cast<std::int32_t>(s);
    } else {
        head = static_cast<std::int32_t>(s);
    }
    tail = static_cast<std::int32_t>(s);
    in_list_[s] = l;
}

void HostEmu::erase(std::uint32_t s) {
    if (in_list_[s] == none) {
        throw std::logic_error("host_emu: slot " + std::to_string(s) + " is in no FIFO");
    }
    Class& k = classes_[class_of_slot_[s]];
    std::int32_t& head = in_list_[s] == freed ? k.freed_head : k.ling_head;
    std::int32_t& tail = in_list_[s] == freed ? k.freed_tail : k.ling_tail;
    (prev_[s] >= 0 ? next_[static_cast<std::size_t>(prev_[s])] : head) = next_[s];
    (next_[s] >= 0 ? prev_[static_cast<std::size_t>(next_[s])] : tail) = prev_[s];
    prev_[s] = next_[s] = -1;
    in_list_[s] = none;
}

void HostEmu::add_transient(std::uint32_t s) {
    if (transient_at_[s] < 0) {
        transient_at_[s] = static_cast<std::int32_t>(transients_.size());
        transients_.push_back(s);
    }
}

void HostEmu::drop_transient(std::uint32_t s) {
    const std::int32_t at = transient_at_[s];
    if (at < 0) {
        return;
    }
    const std::uint32_t last = transients_.back();
    transients_[static_cast<std::size_t>(at)] = last;
    transient_at_[last] = at;
    transients_.pop_back();
    transient_at_[s] = -1;
}

bool HostEmu::colder(std::uint32_t a, std::uint32_t b) const {
    const auto ea = static_cast<std::size_t>(expert_of_[a]), eb = static_cast<std::size_t>(expert_of_[b]);
    return std::tie(heat_[ea], ea) < std::tie(heat_[eb], eb);
}

// Out of its tier-1 or tier-2 list, a lingering map entry dropped.
void HostEmu::take_free(std::uint32_t s) {
    Class& k = classes_[class_of_slot_[s]];
    if (s - k.first == k.never_used) {
        ++k.never_used;
        if (k.never_used == k.fill_lo) {
            k.never_used = k.fill_hi;
        }
    } else if (lingering(s)) {
        erase(s);
        unmap(s);
    } else {
        erase(s);
    }
}

void HostEmu::free_to_freed(std::uint32_t s) {
    waste_[s] = 0;
    if (state_[s] == SlotState::transient) {
        drop_transient(s);
    } else if (lingering(s)) {
        erase(s);
    }
    unmap(s);
    if (state_[s] != SlotState::free) {
        set_state(s, SlotState::free);
    }
    clear_bits(s);
    push(s, freed);
}

// Tiers 1 and 2: never used in index order, the freed FIFO, the lingering FIFO.
std::int32_t HostEmu::reuse_free(std::size_t c) const {
    const Class& k = classes_[c];
    if (k.never_used < k.slots) {
        return static_cast<std::int32_t>(k.first + k.never_used);
    }
    return k.freed_head >= 0 ? k.freed_head : k.ling_head;
}

// Tiers 1-3, out of its list and unmapped, in state transient; tier 3: the step's computed transients, coldest first.
std::int32_t HostEmu::take_reusable(std::size_t c) {
    leased_any_ = true;
    if (const std::int32_t s = reuse_free(c); s >= 0) {
        const auto u = static_cast<std::uint32_t>(s);
        take_free(u);
        set_state(u, SlotState::transient);
        return s;
    }
    std::int32_t best = -1;
    for (const std::uint32_t t : transients_) {
        if (class_of_slot_[t] == c && computed_[t] != 0 && (best < 0 || colder(t, static_cast<std::uint32_t>(best)))) {
            best = static_cast<std::int32_t>(t);
        }
    }
    if (best >= 0) {
        drop_transient(static_cast<std::uint32_t>(best));
        unmap(static_cast<std::uint32_t>(best));
    }
    return best;
}

void HostEmu::touch(std::uint32_t s) {
    if (!lingering(s)) {
        throw std::logic_error("host_emu: touch of a slot that is not a lingering transient");
    }
    erase(s);
    set_state(s, SlotState::transient);
    clear_bits(s);
    add_transient(s);
}

std::int32_t HostEmu::lease(std::uint16_t layer, Expert e) {
    const std::size_t ei = index(layer, e);
    if (slot_of_[ei] >= 0) {
        throw std::logic_error("host_emu: lease of " + ref_text(layer, e) + ", which has a slot");
    }
    const std::int32_t s = take_reusable(cls_of_[ei]);
    if (s < 0) {
        return s;
    }
    const auto u = static_cast<std::uint32_t>(s);
    map(u, static_cast<std::uint32_t>(ei));
    clear_bits(u);
    needs_read_[u] = 1;
    landed_[u] = 0;
    add_transient(u);
    return s;
}

std::int32_t HostEmu::stream_slot(std::size_t c) {
    if (c >= classes_.size()) {
        throw std::invalid_argument("host_emu: stream_slot of no class");
    }
    const std::int32_t s = take_reusable(c);
    if (s >= 0) {
        clear_bits(static_cast<std::uint32_t>(s));
        landed_[static_cast<std::size_t>(s)] = 0;
    }
    return s;
}

void HostEmu::stream_head(std::uint32_t s) {
    if (state_[s] != SlotState::transient || expert_of_[s] < 0 || computed_[s] != 0 || needs_read_[s] != 0 ||
        transient_at_[s] < 0) {
        throw std::logic_error("host_emu: stream_head of a slot that is not a touched transient");
    }
    drop_transient(s);
    unmap(s);
}

void HostEmu::end_stream(std::span<const std::uint32_t> slots) {
    for (std::size_t i = 0; i < slots.size(); ++i) {
        const std::uint32_t s = slots[i];
        if (state_[s] != SlotState::transient || expert_of_[s] >= 0 || transient_at_[s] >= 0 ||
            std::find(slots.begin(), slots.begin() + static_cast<std::ptrdiff_t>(i), s) !=
                slots.begin() + static_cast<std::ptrdiff_t>(i)) {
            throw std::logic_error("host_emu: end_stream of a slot that is not a stream slot, or twice");
        }
    }
    for (const std::uint32_t s : slots) {
        set_state(s, SlotState::free);
        clear_bits(s);
        push(s, freed);
    }
}

void HostEmu::demand(std::uint32_t s) {
    if (state_[s] == SlotState::transient && needs_read_[s] != 0) {
        needs_read_[s] = 0;
        landed_[s] = 1;
        done_outcome_[s] = 1;
    } else if (state_[s] == SlotState::loading && expert_of_[s] >= 0) {
        if (load_of_slot_[s] >= 0) {
            loads_[static_cast<std::size_t>(load_of_slot_[s])].joined = true;
        }
    } else {
        throw std::logic_error("host_emu: demand of a slot that is neither leased nor loading");
    }
}

void HostEmu::wave_read(std::uint32_t s, std::uint16_t layer, Expert e) const {
    if (cls_of_[index(layer, e)] != class_of_slot_[s]) {
        throw std::logic_error("host_emu: a wave read of " + ref_text(layer, e) + " into a slot of another class");
    }
}

void HostEmu::end_waves(std::span<const std::pair<std::uint32_t, ExpertRef>> last) {
    for (std::size_t i = 0; i < last.size(); ++i) {
        const auto [s, r] = last[i];
        const std::size_t ei = index(r.layer, r.expert);
        if (cls_of_[ei] != class_of_slot_[s] || state_[s] != SlotState::transient) {
            throw std::logic_error("host_emu: end_waves of a slot that is not transient, or of another class");
        }
        for (std::size_t j = 0; j < i; ++j) {
            if (last[j].first == s || last[j].second == r) {
                throw std::logic_error("host_emu: end_waves names a slot or an expert twice");
            }
        }
        const std::int32_t t = slot_of_[ei];
        if (t >= 0 && static_cast<std::uint32_t>(t) != s && std::none_of(last.begin(), last.end(), [&](const auto& x) {
                return x.first == static_cast<std::uint32_t>(t);
            })) {
            throw std::logic_error(
                "host_emu: end_waves maps " + ref_text(r.layer, r.expert) + ", which has another slot");
        }
    }
    for (const auto& [s, r] : last) {
        unmap(s);
    }
    for (const auto& [s, r] : last) {
        map(s, static_cast<std::uint32_t>(index(r.layer, r.expert)));
    }
    for (const std::uint32_t s : transients_) {
        computed_[s] = 1;
    }
}

std::vector<ExpertRef> HostEmu::transients() const {
    std::vector<std::uint32_t> order = transients_;
    std::sort(order.begin(), order.end(), [&](std::uint32_t a, std::uint32_t b) { return colder(a, b); });
    std::vector<ExpertRef> out;
    out.reserve(order.size());
    for (const std::uint32_t s : order) {
        const auto ei = static_cast<std::size_t>(expert_of_[s]);
        out.push_back({static_cast<std::uint16_t>(ei / experts_), static_cast<Expert>(ei % experts_)});
    }
    return out;
}

void HostEmu::set_heat(std::span<const float> heat) {
    if (heat.empty()) {
        return;
    }
    if (heat.size() != heat_.size()) {
        throw std::invalid_argument("host_emu: set_heat needs layers x experts entries");
    }
    heat_.assign(heat.begin(), heat.end());
}

void HostEmu::check(const Decisions& d) const {
    std::unordered_set<std::size_t> named;
    const auto transient_named = [&](const ExpertRef& r) {
        const std::size_t ei = index(r.layer, r.expert);
        const std::int32_t s = slot_of_[ei];
        if (s < 0 || state_[static_cast<std::size_t>(s)] != SlotState::transient) {
            throw std::invalid_argument(
                "Decisions: admit or release of " + ref_text(r.layer, r.expert) + ", not transient");
        }
        if (!named.insert(ei).second) {
            throw std::invalid_argument(
                "Decisions: " + ref_text(r.layer, r.expert) + " named twice in admit and release");
        }
    };
    std::for_each(d.admit.begin(), d.admit.end(), transient_named);
    std::for_each(d.release.begin(), d.release.end(), transient_named);
    for (const std::uint32_t s : transients_) {
        if (!named.contains(static_cast<std::size_t>(expert_of_[s]))) {
            throw std::invalid_argument("Decisions: a transient is neither admitted nor released");
        }
    }
    // The tail set after tail_set and tail_clear, which are disjoint.
    std::unordered_set<std::size_t> set, cleared;
    for (const ExpertRef& r : d.tail_set) {
        set.insert(index(r.layer, r.expert));
    }
    for (const ExpertRef& r : d.tail_clear) {
        const std::size_t ei = index(r.layer, r.expert);
        if (set.contains(ei)) {
            throw std::invalid_argument(
                "Decisions: " + ref_text(r.layer, r.expert) + " in both tail_set and tail_clear");
        }
        cleared.insert(ei);
    }
    std::unordered_set<std::size_t> evicted;
    for (const ExpertRef& r : d.host_evict) {
        const std::size_t ei = index(r.layer, r.expert);
        const std::int32_t s = slot_of_[ei];
        if (s < 0 || state_[static_cast<std::size_t>(s)] != SlotState::resident ||
            !evicted.insert(static_cast<std::size_t>(s)).second) {
            throw std::invalid_argument("Decisions: host_evict of " + ref_text(r.layer, r.expert) + ", not resident");
        }
        if (set.contains(ei) || (tail_[ei] != 0 && !cleared.contains(ei))) {
            throw std::invalid_argument("Decisions: host_evict of the tail duplicate " + ref_text(r.layer, r.expert));
        }
    }
    std::unordered_set<std::uint32_t> ids;
    for (const Prefetch& p : d.prefetch) {
        if (!ids.insert(p.id).second || load_at_.contains(p.id)) {
            throw std::invalid_argument("Decisions: a Prefetch id repeats or is a pending load's");
        }
    }
}

void HostEmu::apply(const Decisions& d) {
    check(d);
    for (const ExpertRef& r : d.tail_set) {
        tail_[index(r.layer, r.expert)] = 1;
    }
    for (const ExpertRef& r : d.tail_clear) {
        tail_[index(r.layer, r.expert)] = 0;
    }
    for (const ExpertRef& r : d.admit) {
        const auto s = static_cast<std::uint32_t>(slot_of_[index(r.layer, r.expert)]);
        drop_transient(s);
        set_state(s, SlotState::resident);
    }
    for (const ExpertRef& r : d.host_evict) {
        const auto s = static_cast<std::uint32_t>(slot_of_[index(r.layer, r.expert)]);
        wasted_ += waste_[s] != 0 ? classes_[class_of_slot_[s]].slot_bytes : 0;
        free_to_freed(s);
    }
    for (const ExpertRef& r : d.release) {
        const auto s = static_cast<std::uint32_t>(slot_of_[index(r.layer, r.expert)]);
        if (needs_read_[s] != 0 && landed_[s] == 0) {
            free_to_freed(s);  // leased, never read: no bytes to linger with
            continue;
        }
        drop_transient(s);
        set_state(s, SlotState::free);
        push(s, lingering_list);
    }
    for (const Prefetch& p : d.prefetch) {
        prefetch(p);
    }
    for (const std::uint32_t id : d.cancel) {
        cancel(id);
    }
}

void HostEmu::start_load(std::uint32_t s, std::uint32_t id, bool reads) {
    load_of_slot_[s] = static_cast<std::int32_t>(loads_.size());
    load_at_[id] = loads_.size();
    loads_.push_back({id, s});
    if (reads) {
        const auto ei = static_cast<std::size_t>(expert_of_[s]);
        started_.push_back(
            {id,
             {static_cast<std::uint16_t>(ei / experts_), static_cast<Expert>(ei % experts_)},
             classes_[class_of_slot_[s]].slot_bytes});
    }
}

std::vector<HostEmu::Started> HostEmu::take_started() { return std::exchange(started_, {}); }

void HostEmu::land(std::uint32_t id, Result::Status status, std::uint64_t read_bytes, float queue_ms, float read_ms) {
    const auto it = load_at_.find(id);
    if (it == load_at_.end()) {
        throw std::logic_error("host_emu: land of no pending load " + std::to_string(id));
    }
    Load& l = loads_[it->second];
    l.landed = true;
    l.status = status;
    l.read_bytes = read_bytes;
    l.queue_ms = queue_ms;
    l.read_ms = read_ms;
}

void HostEmu::land_all() {
    for (Load& l : loads_) {
        if (l.live && noread_[l.slot] == 0 && !l.landed) {
            l.landed = true;
            l.status = Result::Status::done;
            l.read_bytes = classes_[class_of_slot_[l.slot]].slot_bytes;
        }
    }
}

void HostEmu::prefetch(const Prefetch& p) {
    const std::size_t ei = index(p.layer, p.expert);
    const std::size_t c = cls_of_[ei];
    const Class& k = classes_[c];
    const std::int32_t at = slot_of_[ei];
    const bool room = k.free >= k.floor + 1;
    const auto reject = [&] {
        rejected_.push_back(rejected_result(p.id));
        rejected_ids_.insert(p.id);
    };
    if (at >= 0) {
        const auto s = static_cast<std::uint32_t>(at);
        if (!lingering(s) || done_outcome_[s] == 0 || !room) {
            reject();
            return;
        }
        erase(s);  // a lingering expert takes its own slot back: no read
        set_state(s, SlotState::loading);
        clear_bits(s);
        noread_[s] = 1;
        start_load(s, p.id, false);
        return;
    }
    const std::int32_t free = room ? reuse_free(c) : -1;
    if (free < 0) {
        reject();
        return;
    }
    const auto s = static_cast<std::uint32_t>(free);
    take_free(s);
    map(s, static_cast<std::uint32_t>(ei));
    set_state(s, SlotState::loading);
    clear_bits(s);
    landed_[s] = 0;
    waste_[s] = 1;
    start_load(s, p.id, true);
}

void HostEmu::cancel(std::uint32_t id) {
    const auto it = load_at_.find(id);
    if (it == load_at_.end()) {
        return;
    }
    const std::uint32_t s = loads_[it->second].slot;
    if (cancelled_[s] == 0) {
        unmap(s);
        cancelled_[s] = 1;
    }
}

void HostEmu::start_fill(std::span<const Prefetch> loads) {
    if (fill_started_ || leased_any_) {
        throw std::logic_error("host_emu: start_fill twice or after a lease");
    }
    fill_started_ = true;
    std::vector<std::uint32_t> next;
    for (Class& k : classes_) {
        next.push_back(std::max(k.floor, k.never_used));
        k.fill_lo = next.back();
    }
    for (const Prefetch& p : loads) {
        const std::size_t ei = index(p.layer, p.expert);
        const std::size_t c = cls_of_[ei];
        Class& k = classes_[c];
        if (slot_of_[ei] >= 0 || next[c] >= k.slots) {
            rejected_.push_back(rejected_result(p.id));
            rejected_ids_.insert(p.id);
            continue;
        }
        const std::uint32_t s = k.first + next[c]++;
        map(s, static_cast<std::uint32_t>(ei));
        set_state(s, SlotState::loading);
        clear_bits(s);
        landed_[s] = 0;
        start_load(s, p.id, true);
    }
    for (std::size_t c = 0; c < classes_.size(); ++c) {
        Class& k = classes_[c];
        k.fill_hi = next[c];
        if (k.never_used == k.fill_lo) {
            k.never_used = k.fill_hi;
        }
    }
}

void HostEmu::finish(Load& l, Result::Status status, std::uint64_t bytes, std::vector<Result>* out) {
    const std::uint32_t s = l.slot;
    l.live = false;
    ++dead_loads_;
    load_at_.erase(l.id);
    load_of_slot_[s] = -1;
    if (out != nullptr) {
        out->push_back({l.id, status, bytes, l.queue_ms, l.read_ms, 0.0f});
    }
    if (status != Result::Status::done && waste_[s] != 0) {
        wasted_ += l.read_bytes;  // a cancelled prefetch: the parts it read
    }
    if (status == Result::Status::done) {
        set_state(s, SlotState::resident);
        clear_bits(s);
        landed_[s] = 1;
        done_outcome_[s] = 1;
    } else {
        done_outcome_[s] = 0;
        free_to_freed(s);
    }
}

void HostEmu::compact() {
    if (dead_loads_ * 2 < loads_.size() + 1) {
        return;
    }
    std::erase_if(loads_, [](const Load& l) { return !l.live; });
    dead_loads_ = 0;
    for (std::size_t i = 0; i < loads_.size(); ++i) {
        load_at_[loads_[i].id] = i;
        load_of_slot_[loads_[i].slot] = static_cast<std::int32_t>(i);
    }
}

std::vector<Result> HostEmu::commit() {
    std::vector<Result> out;
    for (Load& l : loads_) {
        if (l.live && noread_[l.slot] == 0 && l.landed) {
            const bool cancelled = cancelled_[l.slot] != 0 || l.status != Result::Status::done;
            finish(
                l,
                cancelled ? Result::Status::cancelled : Result::Status::done,
                cancelled ? 0 : classes_[class_of_slot_[l.slot]].slot_bytes,
                &out);
        }
    }
    for (auto it = loads_.rbegin(); it != loads_.rend(); ++it) {
        if (it->live && noread_[it->slot] != 0) {  // the take-backs; a cancelled one ends cancelled, its slot freed
            finish(*it, cancelled_[it->slot] != 0 ? Result::Status::cancelled : Result::Status::done, 0, &out);
        }
    }
    out.insert(out.end(), rejected_.begin(), rejected_.end());
    rejected_.clear();
    rejected_ids_.clear();
    compact();
    return out;
}

bool HostEmu::commit_recorded(const Result& r) {
    if (const auto it = load_at_.find(r.id); it != load_at_.end()) {
        Load& l = loads_[it->second];
        // A cancelled load ends cancelled whatever its Result says; a take-back is done.
        const Result::Status status = cancelled_[l.slot] != 0 ? Result::Status::cancelled : r.status;
        finish(l, status, r.bytes, nullptr);
        compact();
        return true;
    }
    if (rejected_ids_.erase(r.id) > 0) {
        std::erase_if(rejected_, [&](const Result& x) { return x.id == r.id; });
        return true;
    }
    return false;
}

// --- MOE's route

MoeRoute::MoeRoute(HostEmu& emu, std::uint32_t stream_slots, std::uint16_t experts, std::uint32_t decode_rows) :
    emu_(emu),
    stream_n_(stream_slots),
    decode_rows_(decode_rows),
    experts_(experts),
    split_(experts),
    seen_(experts, 0) {}

void MoeRoute::layer(
    std::uint16_t layer,
    std::span<const Expert> picks,
    std::span<const std::uint8_t> skip,
    std::span<const std::uint8_t> device,
    std::uint32_t rows,
    std::vector<Tier>& tiers) {
    ++stamp_;
    distinct_.clear();
    reads_.clear();
    joins_ = host_picks_ = 0;
    tiers.assign(picks.size(), Tier::skipped);
    for (std::size_t i = 0; i < picks.size(); ++i) {  // split_layer
        const Expert e = picks[i];
        if (e < 0 || (!skip.empty() && skip[i] != 0)) {
            continue;
        }
        const auto u = static_cast<std::size_t>(e);
        if (seen_[u] != stamp_) {
            seen_[u] = stamp_;
            Split& x = split_[u] = Split{};
            distinct_.push_back(e);
            if (device[u] != 0) {
                x.tier = Tier::device;
            } else if (const std::int32_t s = emu_.find(layer, e); s >= 0) {
                const auto slot = static_cast<std::uint32_t>(s);
                x.tier = Tier::host;
                x.slot = s;
                x.join = emu_.state(slot) == SlotState::loading;
                joins_ += x.join ? 1 : 0;
                emu_.picked(slot);
                if (emu_.state(slot) == SlotState::free) {
                    emu_.touch(slot);  // lingering: a transient of this step again
                    x.touched = true;
                }
            }
        }
        tiers[i] = split_[u].tier;
        host_picks_ += tiers[i] == Tier::host && !split_[u].join ? 1 : 0;
    }
    std::sort(distinct_.begin(), distinct_.end());
    offline_distinct_ = static_cast<std::uint32_t>(std::count_if(distinct_.begin(), distinct_.end(), [&](Expert e) {
        return split_[static_cast<std::size_t>(e)].tier == Tier::offline;
    }));
    lease_and_read(layer, rows > decode_rows_);
}

bool MoeRoute::is_head(const Split& x, std::size_t c) const {
    return x.touched && emu_.class_of_slot(static_cast<std::uint32_t>(x.slot)) == c;
}

bool MoeRoute::has_head(std::size_t c) const {
    return std::any_of(
        distinct_.begin(), distinct_.end(), [&](Expert e) { return is_head(split_[static_cast<std::size_t>(e)], c); });
}

void MoeRoute::lease_and_read(std::uint16_t layer, bool chunk) {
    std::vector<Holder> leased;
    std::vector<Expert> rest;
    std::vector<std::uint8_t> out(emu_.classes(), 0);
    std::vector<std::uint32_t> n_leased(emu_.classes(), 0);
    for (const Expert e : distinct_) {  // ascending id
        Split& x = split_[static_cast<std::size_t>(e)];
        if (x.tier != Tier::offline) {
            continue;
        }
        const std::size_t c = emu_.class_of(layer, e);
        if (chunk || out[c] != 0) {
            out[c] = 1;
            rest.push_back(e);
            continue;
        }
        const std::int32_t s = emu_.lease(layer, e);
        if (s < 0) {
            if (n_leased[c] == 0 && !has_head(c)) {
                throw std::runtime_error(
                    "host_emu: layer " + std::to_string(layer) + " expert " + std::to_string(e) +
                    ": no reserve slot in its class to lease");
            }
            out[c] = 1;
            rest.push_back(e);
            continue;
        }
        x.slot = s;
        ++n_leased[c];
        leased.emplace_back(static_cast<std::uint32_t>(s), e);
        read(layer, e);
    }
    std::vector<std::uint32_t> stream;
    std::vector<std::pair<std::uint32_t, ExpertRef>> wave_last;
    const std::span<const float> layer_heat = emu_.heat().subspan(std::size_t{layer} * experts_, experts_);
    const auto heat_of = [&](Expert e) { return chunk ? 0.0f : layer_heat[static_cast<std::size_t>(e)]; };
    for (std::size_t c = 0; c < out.size(); ++c) {  // plan_layer_waves, classes ascending
        if (out[c] == 0) {
            continue;
        }
        std::vector<Holder> first;
        for (const Holder& h : leased) {
            if (emu_.class_of_slot(h.first) == c) {
                first.push_back(h);
            }
        }
        std::vector<Expert> crest;
        for (const Expert e : rest) {
            if (emu_.class_of(layer, e) == c) {
                crest.push_back(e);
            }
        }
        if (chunk) {  // take_stream
            std::size_t k = 0;
            while (k < std::min<std::size_t>(crest.size(), stream_n_)) {
                const std::int32_t s = emu_.stream_slot(c);
                if (s < 0) {
                    break;
                }
                const auto u = static_cast<std::uint32_t>(s);
                first.emplace_back(u, crest[k]);
                emu_.wave_read(u, layer, crest[k]);
                read(layer, crest[k]);
                stream.push_back(u);
                ++k;
            }
            crest.erase(crest.begin(), crest.begin() + static_cast<std::ptrdiff_t>(k));
        }
        if (first.empty()) {
            if (chunk && !has_head(c)) {
                throw std::runtime_error(
                    "host_emu: layer " + std::to_string(layer) + " expert " + std::to_string(crest[0]) +
                    ": no reserve slot in its class to stream into");
            }
            head_chains(layer, c, first, crest, stream, chunk);
        }
        // plan_waves: wave k + 1's j-th expert takes the j-th slot of wave k ordered coldest first by the heat of the
        // expert it holds, ties to the lower id.
        for (std::size_t at = 0; at < crest.size(); at += first.size()) {
            std::sort(first.begin(), first.end(), [&](const Holder& a, const Holder& b) {
                return heat_of(a.second) < heat_of(b.second) ||
                       (heat_of(a.second) == heat_of(b.second) && a.second < b.second);
            });
            for (std::size_t j = 0; j < first.size() && at + j < crest.size(); ++j) {
                const Expert e = crest[at + j];
                emu_.wave_read(first[j].first, layer, e);
                read(layer, e);
                first[j].second = e;
                if (std::find(stream.begin(), stream.end(), first[j].first) != stream.end()) {
                    continue;
                }
                const ExpertRef r{layer, e};
                const auto it = std::find_if(
                    wave_last.begin(), wave_last.end(), [&](const auto& w) { return w.first == first[j].first; });
                if (it == wave_last.end()) {
                    wave_last.emplace_back(first[j].first, r);
                } else {
                    it->second = r;
                }
            }
        }
    }
    for (const Holder& h : leased) {
        emu_.demand(h.first);
    }
    for (const Expert e : distinct_) {
        const Split& x = split_[static_cast<std::size_t>(e)];
        if (x.join) {
            const auto slot = static_cast<std::uint32_t>(x.slot);
            reads_.push_back({layer, e, emu_.slot_bytes(layer, e), emu_.loading_id(slot)});
            emu_.demand(slot);
        }
    }
    emu_.end_stream(stream);  // after the layer's wait; then the step's transients become computed
    emu_.end_waves(wave_last);
}

// LINGERING-HITS-RESERVE (moe_step.cpp head_chains). A: the touched heads below crest's first, each its own first
// wave. B: the lowest head h reads crest's first early and h follows in the chain. A chunk step's heads become stream
// slots, at most stream_slots of them.
void MoeRoute::head_chains(
    std::uint16_t layer,
    std::size_t c,
    std::vector<Holder>& first,
    std::vector<Expert>& crest,
    std::vector<std::uint32_t>& stream,
    bool chunk) {
    const Expert e0 = crest[0];
    const std::size_t most = chunk ? std::min<std::size_t>(crest.size(), stream_n_) : experts_;
    Expert h = -1;
    for (const Expert e : distinct_) {
        const Split& x = split_[static_cast<std::size_t>(e)];
        if (!is_head(x, c)) {
            continue;
        }
        h = h < 0 ? e : h;
        if (e < e0 && first.size() < most) {
            first.emplace_back(static_cast<std::uint32_t>(x.slot), e);
        }
    }
    const auto head_slot = static_cast<std::uint32_t>(split_[static_cast<std::size_t>(h)].slot);
    if (chunk) {
        std::vector<std::uint32_t> heads;
        if (first.empty()) {
            heads.push_back(head_slot);
        } else {
            for (const Holder& f : first) {
                heads.push_back(f.first);
            }
        }
        for (const std::uint32_t s : heads) {
            emu_.stream_head(s);
            stream.push_back(s);
        }
    }
    if (!first.empty()) {
        return;
    }
    emu_.wave_read(head_slot, layer, e0);
    read(layer, e0);
    first.emplace_back(head_slot, e0);
    crest.erase(crest.begin());
    crest.insert(std::upper_bound(crest.begin(), crest.end(), h), h);
}

void MoeRoute::read(std::uint16_t layer, Expert e) { reads_.push_back({layer, e, emu_.slot_bytes(layer, e), {}}); }

std::vector<Prefetch> fill_order(std::span<const Prefetch> host_loads, std::uint16_t experts) {
    constexpr std::size_t kBand = 256;
    std::vector<Prefetch> fill(host_loads.begin(), host_loads.end());
    const auto at = [&](const Prefetch& p) {
        return std::size_t{p.layer} * experts + static_cast<std::size_t>(p.expert);
    };
    for (std::size_t b = 0; b < fill.size(); b += kBand) {
        std::stable_sort(
            fill.begin() + static_cast<std::ptrdiff_t>(b),
            fill.begin() + static_cast<std::ptrdiff_t>(std::min(b + kBand, fill.size())),
            [&](const Prefetch& x, const Prefetch& y) { return at(x) < at(y); });
    }
    return fill;
}

}  // namespace ttiom::placement::sweep
