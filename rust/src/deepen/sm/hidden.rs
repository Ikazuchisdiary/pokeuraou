//! Information sets: each completion's hidden Pokemon and set fields (`Hidden`), the marks of
//! what a path has shown, and the public state's audit.

use super::*;
use crate::position::set_fields_differ;

/// Information sets: the other side (the completions' side) and each completion's hidden
/// Pokemon, by base species, in the party order of the indices where the completions differ.
pub(super) struct Hidden {
    pub(super) opp: usize,
    pub(super) species: Vec<Vec<crate::id::Id>>,
    /// Phase C-1, CTS public states (None: off, the read before it to the bit): the set fields
    /// the completions do not agree on, by base species (`position::HIDE_*` bits). A field is
    /// one mark bit of every type, after its hidden Pokemon's (`fields_at`).
    pub(super) fields: Option<Vec<(crate::id::Id, u8)>>,
}

/// The `HIDE_*` bits, one at a time.
const HIDE_BITS: [u8; 5] = [
    crate::position::HIDE_ITEM,
    crate::position::HIDE_ABILITY,
    crate::position::HIDE_NATURE,
    crate::position::HIDE_SP,
    crate::position::HIDE_MOVES,
];

impl Hidden {
    /// The completions' hidden Pokemon (None where there is one completion).
    pub(super) fn of(comps: &[Position], side: usize) -> Option<Hidden> {
        if comps.len() < 2 {
            return None;
        }
        let opp = 1 - side;
        let first = &comps[0].sides[opp].pokemon;
        let at: Vec<usize> = (0..first.len())
            .filter(|&i| comps.iter().any(|c| c.sides[opp].pokemon.get(i).is_none_or(|m| **m != *first[i])))
            .take(64)
            .collect();
        let species = comps
            .iter()
            .map(|c| at.iter().filter_map(|&i| c.sides[opp].pokemon.get(i).map(|m| m.base_species)).collect())
            .collect();
        Some(Hidden { opp, species, fields: None })
    }

    /// Phase C-1, CTS worlds (completions that differ in a Pokemon's set: item, ability, nature,
    /// SP, moves): a Pokemon is hidden whole only where the completions put another species at
    /// its party index; where they hold one species with other sets, only the set fields they do
    /// not agree on are masked, each until the path shows it (`reveal`). None: one completion.
    pub(super) fn of_cts(comps: &[Position], side: usize) -> Option<Hidden> {
        if comps.len() < 2 {
            return None;
        }
        let opp = 1 - side;
        let first = &comps[0].sides[opp].pokemon;
        let at: Vec<usize> = (0..first.len())
            .filter(|&i| comps.iter().any(|c| c.sides[opp].pokemon.get(i).is_none_or(|m| m.base_species != first[i].base_species)))
            .take(32)
            .collect();
        let species: Vec<Vec<crate::id::Id>> = comps
            .iter()
            .map(|c| at.iter().filter_map(|&i| c.sides[opp].pokemon.get(i).map(|m| m.base_species)).collect())
            .collect();
        // Each species' fields the completions do not agree on (over every pair that holds it).
        let mut fields: Vec<(crate::id::Id, u8)> = Vec::new();
        let mut seen: Vec<(crate::id::Id, &crate::position::Pokemon)> = Vec::new();
        for c in comps {
            for m in c.sides[opp].pokemon.iter() {
                match seen.iter().find(|(sp, _)| *sp == m.base_species) {
                    None => seen.push((m.base_species, m)),
                    Some((_, base)) => {
                        let d = set_fields_differ(base, m);
                        if d == 0 {
                            continue;
                        }
                        match fields.iter_mut().find(|(sp, _)| *sp == m.base_species) {
                            Some(f) => f.1 |= d,
                            None => fields.push((m.base_species, d)),
                        }
                    }
                }
            }
        }
        // The mark holds at most 64 bits: species first, then one a field.
        let mut room = 64usize.saturating_sub(species.iter().map(Vec::len).max().unwrap_or(0));
        let mut kept = Vec::new();
        for (sp, f) in fields {
            let bits = f.count_ones() as usize;
            if bits > room {
                break;
            }
            room -= bits;
            kept.push((sp, f));
        }
        Some(Hidden { opp, species, fields: Some(kept) })
    }

    /// The field bits after the hidden Pokemon's of completion k: (bit, species, `HIDE_*` bit).
    fn fields_at(&self, k: usize) -> Vec<(usize, crate::id::Id, u8)> {
        let mut out = Vec::new();
        let mut bit = self.species[k].len();
        for (sp, f) in self.fields.iter().flatten() {
            for h in HIDE_BITS {
                if f & h != 0 {
                    out.push((bit, *sp, h));
                    bit += 1;
                }
            }
        }
        out
    }

    /// The marks' bits completion k has (one per hidden Pokemon, then one per CTS field).
    pub(super) fn full(&self, k: usize) -> u64 {
        let n = self.species[k].len() + self.fields.iter().flatten().map(|(_, f)| f.count_ones() as usize).sum::<usize>();
        if n >= 64 {
            !0
        } else {
            (1u64 << n) - 1
        }
    }

    /// Phase C-1: each party index's set fields still masked under `mark` (`HIDE_*` bits; all 0
    /// without CTS fields). Used moves always show (`Pokemon::public_view`).
    pub(super) fn hide(&self, k: usize, mark: u64, s: &Position) -> Vec<u8> {
        let mons = &s.sides[self.opp].pokemon;
        let mut out = vec![0u8; mons.len()];
        if self.fields.is_none() {
            return out;
        }
        for (bit, sp, h) in self.fields_at(k) {
            if bit < 64 && mark & (1u64 << bit) != 0 {
                for (i, m) in mons.iter().enumerate() {
                    if m.base_species == sp {
                        out[i] |= h;
                    }
                }
            }
        }
        out
    }

    /// The sets' audit (the snapshot's `is*` beside `smnode::IsStats`): the sets one of whose
    /// members has seen a hidden Pokemon on its path and their members, the others' members,
    /// the sets of depth 1 and their members, and the sets whose members do not all show the
    /// other side's same Pokemon (by party index and species, `shows_itself`), which a public
    /// state never allows: a hidden Pokemon on the field kept masked would.
    pub(super) fn audit(&self, tree: &Tree<Position, Menu>) -> Audit {
        // The shown Pokemon by field position (the bench's `usize::MAX`) and species, sorted: no
        // party index (a switch moves one to another index in one completion than another).
        let shown = |s: &Position| -> Vec<(usize, crate::id::Id)> {
            let side = &s.sides[self.opp];
            let mut out: Vec<(usize, crate::id::Id)> = side
                .pokemon
                .iter()
                .enumerate()
                .filter(|(_, m)| crate::hiddenbench::shows_itself(m))
                .map(|(i, m)| (side.active.iter().position(|a| *a == Some(i)).unwrap_or(usize::MAX), m.base_species))
                .collect();
            out.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.as_str().cmp(b.1.as_str())));
            out
        };
        let mut out = Audit::default();
        for set in &tree.sets {
            let nodes: Vec<&smnode::Node<Position, Menu>> = set.members.iter().map(|m| &tree.nodes[*m as usize]).collect();
            let n = nodes.len() as u64;
            if nodes.iter().any(|n| n.mark & self.full(n.ty as usize) != self.full(n.ty as usize)) {
                out.revealed_sets += 1;
                out.revealed_members += n;
            } else {
                out.hidden_sets += 1;
                out.hidden_members += n;
            }
            if nodes[0].depth == 1 {
                out.depth1_sets += 1;
                out.depth1_members += n;
            }
            let first = shown(&nodes[0].state);
            if nodes.iter().skip(1).any(|n| shown(&n.state) != first) {
                out.false_merges += 1;
            }
        }
        // The root's cells (i, j) two types or more resolved, and those where two of them share
        // a child's set (an action that reveals nothing reaches one public state).
        let root = tree.root();
        let (m, n, kn) = (root.width[0], root.width[1], root.w.len());
        for i in 0..m {
            for j in 0..n {
                let sets: Vec<Vec<u32>> = (0..kn)
                    .filter_map(|k| {
                        let c = root.cell(k, i, j);
                        (c.chance > 0 && c.chance != u32::MAX).then(|| {
                            tree.chances[(c.chance - 1) as usize]
                                .kids
                                .iter()
                                .filter_map(|(_, kid, _)| match kid {
                                    smnode::Kid::Node(id) => Some(tree.nodes[*id as usize].set),
                                    smnode::Kid::Done(_) => None,
                                })
                                .collect()
                        })
                    })
                    .collect();
                if sets.len() >= 2 {
                    out.root_pairs += 1;
                    let shared = sets.iter().enumerate().any(|(a, sa)| sets[a + 1..].iter().any(|sb| sa.iter().any(|x| sb.contains(x))));
                    out.root_pairs_shared += u64::from(shared);
                }
            }
        }
        out
    }

    /// The mark of a position `s` of completion k reached under `parent`: each of its hidden
    /// Pokemon (by species, wherever its party index) still unseen unless `s` shows it.
    pub(super) fn reveal(&self, k: usize, parent: u64, s: &Position) -> u64 {
        let mut mark = parent & self.full(k);
        for (i, sp) in self.species[k].iter().enumerate() {
            if mark & (1u64 << i) == 0 {
                continue;
            }
            if s.sides[self.opp].pokemon.iter().any(|m| m.base_species == *sp && crate::hiddenbench::shows_itself(m)) {
                mark &= !(1u64 << i);
            }
        }
        if self.fields.is_some() {
            // Phase C-1: an item is seen once it is used up, lost or changed (from a known base
            // item), or Mega Evolves; an ability once it Mega Evolves. Nature and SP stay masked
            // (the HP shows as a percentage), as do the moves not used (the used ones show).
            use crate::position::{HIDE_ABILITY, HIDE_ITEM};
            for (bit, sp, h) in self.fields_at(k) {
                if bit >= 64 || mark & (1u64 << bit) == 0 {
                    continue;
                }
                let shown = s.sides[self.opp].pokemon.iter().any(|m| {
                    m.base_species == sp
                        && match h {
                            HIDE_ITEM => (m.base_item.is_some() && m.item != m.base_item) || m.is_mega,
                            HIDE_ABILITY => m.is_mega,
                            _ => false,
                        }
                });
                if shown {
                    mark &= !(1u64 << bit);
                }
            }
        }
        mark
    }

    /// Party index i's Pokemon is completion k's hidden one still unseen under `mark`.
    pub(super) fn masked(&self, k: usize, mark: u64, s: &Position) -> Vec<bool> {
        let list = &self.species[k];
        s.sides[self.opp]
            .pokemon
            .iter()
            .map(|m| list.iter().enumerate().any(|(i, sp)| mark & (1u64 << i) != 0 && m.base_species == *sp))
            .collect()
    }
}

/// `Hidden::audit`'s counts.
#[derive(Default)]
pub(super) struct Audit {
    pub(super) revealed_sets: u64,
    pub(super) revealed_members: u64,
    pub(super) hidden_sets: u64,
    pub(super) hidden_members: u64,
    pub(super) depth1_sets: u64,
    pub(super) depth1_members: u64,
    pub(super) false_merges: u64,
    pub(super) root_pairs: u64,
    pub(super) root_pairs_shared: u64,
}
