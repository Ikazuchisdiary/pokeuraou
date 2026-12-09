//! Position -> numbers, transcribed from `src/pokeuraou/encode.py`.
//!
//! This is the load-bearing half of the value function, so it is the half a port has to be
//! most careful with: the arrays produced here are the network's input, and a feature
//! written one slot along, or rounded differently, is a plausible-looking win probability
//! that means nothing.
//!
//! Two things are copied rather than re-derived:
//!
//! - **the layout**, offset by offset, in the order `_encode_mon`, `_encode_side` and
//!   `_encode_field` write it;
//! - **the arithmetic**, including where Python computes in float64 and lands in a float32
//!   array (most features) and where it divides in float32 throughout (the SP block). The
//!   two round differently and the differential compares the arrays bit for bit.
//!
//! The vocabulary is an offset into the regulation's committed id order (`configs/vocab/`,
//! read by `Reg::load`), with 0 reserved for "absent or unknown", exactly as
//! `build_vocabulary` does.

use crate::id::{Id, ID_CAPACITY};
use crate::position::{Pokemon, Position, Side, BOOST_IDS};
use crate::reg::Reg;
use std::collections::HashMap;

pub const VOLATILES: [&str; 28] = [
    "stall",
    "partiallytrapped",
    "choicelock",
    "mustrecharge",
    "twoturnmove",
    "roost",
    "encore",
    "yawn",
    "perishsong",
    "imprison",
    "leechseed",
    "curse",
    "substitute",
    "stockpile",
    "taunt",
    "endure",
    "healblock",
    "disable",
    "confusion",
    "flashfire",
    "helpinghand",
    "followme",
    "protect",
    "pendingselfswitch",
    "pendingforceswitch",
    "unburden",
    "lockedmove",
    "throatchop",
];

pub const STATUSES: [&str; 6] = ["brn", "par", "slp", "frz", "psn", "tox"];

/// The columns of a Pokemon's row that `payoff.HP_SHARE` reads (IKA-460 step 4): the HP
/// fraction, the max HP over `HP_SCALE`, and the fainted flag (after the two, the stats, the
/// SP, the boosts, the status block and the three active flags, as `encode_mon` lays them).
pub const MON_HP_FRACTION: usize = 0;
pub const MON_MAXHP_SCALED: usize = 1;
pub const MON_FAINTED: usize = 2 + 6 + 6 + BOOST_IDS.len() + 1 + STATUSES.len() + 3;
/// `encode.py`'s `HP_SCALE`, which the max HP column is divided by.
pub const MON_HP_SCALE: f64 = HP_SCALE;

pub const WEATHERS: [&str; 8] = [
    "sunnyday",
    "raindance",
    "sandstorm",
    "snowscape",
    "hail",
    "desolateland",
    "primordialsea",
    "deltastream",
];
pub const TERRAINS: [&str; 4] =
    ["electricterrain", "grassyterrain", "mistyterrain", "psychicterrain"];
pub const PSEUDO_WEATHERS: [&str; 6] =
    ["trickroom", "gravity", "magicroom", "wonderroom", "mudsport", "watersport"];

pub const SIDE_CONDITIONS: [&str; 11] = [
    "tailwind",
    "reflect",
    "lightscreen",
    "auroraveil",
    "safeguard",
    "mist",
    "luckychant",
    "stealthrock",
    "spikes",
    "toxicspikes",
    "stickyweb",
];
pub const SLOT_CONDITIONS: [&str; 6] =
    ["wideguard", "quickguard", "craftyshield", "matblock", "healingwish", "lunardance"];

/// IKA-425's state columns, appended to each block (`encode.py`'s `STATE_MON_FEATURES`
/// and the lists after it): sleep turns, toxic stage, Perish Song, the locked move's id,
/// the last move's id per Pokemon; turns left of these per side; of these on the field.
pub const STATE_MON_FEATURES: usize = 5;
pub const STATE_SIDE_CONDITIONS: [&str; 4] = ["tailwind", "reflect", "lightscreen", "auroraveil"];
pub const STATE_PSEUDO_WEATHERS: [&str; 1] = ["trickroom"];
/// `encode.LOCK_VOLATILES`: where the locked move is read, first found wins.
pub const LOCK_VOLATILES: [&str; 4] = ["twoturnmove", "lockedmove", "choicelock", "encore"];
/// IKA-429's bind columns (`encode.py`'s `BIND_MON_FEATURES` and `BIND_SIDE_FEATURES`),
/// appended after the state columns: four per Pokemon, seven per side (`bind.rs`).
pub const BIND_MON_FEATURES: usize = crate::bind::BIND_FEATURES;
pub const BIND_SIDE_FEATURES: usize = crate::bind::BIND_SIDE_FEATURES;

/// IKA-472: `$body`, clocked into `encstats::NS[$k]` in a build with `encode-count`.
macro_rules! timed {
    ($k:expr, $body:expr) => {{
        #[cfg(feature = "encode-count")]
        let clock_started = std::time::Instant::now();
        let value = $body;
        #[cfg(feature = "encode-count")]
        crate::encstats::add($k, clock_started.elapsed().as_nanos() as u64);
        value
    }};
}

const STAT_SCALE: f64 = 200.0;
const HP_SCALE: f64 = 250.0;
const TURN_CLIP: f64 = 40.0;

pub struct Vocabulary {
    pub moves: HashMap<String, i32>,
    pub types: Vec<String>,
    type_index: IdMap<usize>,
    volatile_index: IdMap<usize>,
    /// IKA-472: the species, ability, item and move numbers under `Id` keys and a word hasher,
    /// for the encoder (`moves` keeps its `String` keys as well). A name longer than an `Id`
    /// holds is left out, since no `Id` can name it.
    species_by_id: IdMap<i32>,
    abilities_by_id: IdMap<i32>,
    items_by_id: IdMap<i32>,
    moves_by_id: IdMap<i32>,
    /// `Reg::holds_mega_stone`'s pairs (species, stone) under `IdKey`s.
    mega_holders: std::collections::HashSet<(IdKey, IdKey), crate::bind::WordBuild>,
}

/// An `Id` as a map key hashed as one word (IKA-472). `Id`'s own `Hash` goes through its
/// text, byte by byte with the hashers here; equality is still the whole `Id`.
#[derive(Clone, Copy, PartialEq, Eq)]
struct IdKey(Id);

impl std::hash::Hash for IdKey {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        let w = self.0.words();
        state.write_u64(w[0] ^ w[1].rotate_left(19) ^ w[2].rotate_left(38) ^ w[3].rotate_left(57));
    }
}

/// A map under `Id` keys (IKA-472), in place of SipHash over a `String` key.
type IdMap<V> = HashMap<IdKey, V, crate::bind::WordBuild>;

fn numbered(ids: &[String]) -> HashMap<String, i32> {
    ids.iter().enumerate().map(|(i, id)| (id.clone(), i as i32 + 1)).collect()
}

fn by_id<'s, V: Copy + 's>(entries: impl Iterator<Item = (&'s str, V)>) -> IdMap<V> {
    entries.filter(|(name, _)| name.len() <= ID_CAPACITY).map(|(name, v)| (IdKey(Id::new(name)), v)).collect()
}

impl Vocabulary {
    pub fn build(reg: &Reg) -> Vocabulary {
        let species = numbered(&reg.species_ids);
        let abilities = numbered(&reg.ability_ids);
        let items = numbered(&reg.item_ids);
        let moves = numbered(&reg.move_ids);
        Vocabulary {
            species_by_id: by_id(species.iter().map(|(k, v)| (k.as_str(), *v))),
            abilities_by_id: by_id(abilities.iter().map(|(k, v)| (k.as_str(), *v))),
            items_by_id: by_id(items.iter().map(|(k, v)| (k.as_str(), *v))),
            moves_by_id: by_id(moves.iter().map(|(k, v)| (k.as_str(), *v))),
            moves,
            types: reg.species_types.clone(),
            type_index: by_id(reg.species_types.iter().enumerate().map(|(i, t)| (t.as_str(), i))),
            volatile_index: by_id(VOLATILES.iter().enumerate().map(|(i, v)| (*v, i))),
            mega_holders: reg.mega_holders.iter().map(|(s, i)| (IdKey(*s), IdKey(*i))).collect(),
        }
    }

    #[inline]
    fn species_of(&self, id: Id) -> i32 {
        self.species_by_id.get(&IdKey(id)).copied().unwrap_or(0)
    }

    #[inline]
    fn ability_of(&self, id: Id) -> i32 {
        self.abilities_by_id.get(&IdKey(id)).copied().unwrap_or(0)
    }

    #[inline]
    fn item_of(&self, id: Option<Id>) -> i32 {
        id.and_then(|i| self.items_by_id.get(&IdKey(i)).copied()).unwrap_or(0)
    }

    #[inline]
    pub(crate) fn move_of(&self, id: Id) -> i32 {
        self.moves_by_id.get(&IdKey(id)).copied().unwrap_or(0)
    }

    /// `Reg::holds_mega_stone`, on this vocabulary's copy of its pairs.
    #[inline]
    fn holds_mega_stone(&self, species: Id, item: Option<Id>) -> bool {
        match item {
            None => false,
            Some(item) => self.mega_holders.contains(&(IdKey(species), IdKey(item))),
        }
    }
}

pub struct Widths {
    pub mon: usize,
    pub side: usize,
    pub field: usize,
    pub mons_per_side: usize,
}

/// One batch of positions as flat buffers, in the shapes `Encoded` declares.
#[derive(Default)]
pub struct Encoded {
    pub species: Vec<i32>,
    pub ability: Vec<i32>,
    pub item: Vec<i32>,
    pub moves: Vec<i32>,
    pub mon: Vec<f32>,
    pub mask: Vec<f32>,
    pub side: Vec<f32>,
    pub field: Vec<f32>,
    pub unknown_volatiles: HashMap<String, usize>,
}

/// An `Encoded`'s arrays (or a block of their rows) to write into (`Encoder::encode_into`).
pub struct EncodedMut<'a> {
    pub species: &'a mut [i32],
    pub ability: &'a mut [i32],
    pub item: &'a mut [i32],
    pub moves: &'a mut [i32],
    pub mon: &'a mut [f32],
    pub mask: &'a mut [f32],
    pub side: &'a mut [f32],
    pub field: &'a mut [f32],
}

impl Encoded {
    /// `n` positions' arrays, zeroed.
    pub fn zeroed(n: usize, widths: &Widths) -> Encoded {
        let m = widths.mons_per_side;
        Encoded {
            species: vec![0; n * 2 * m],
            ability: vec![0; n * 2 * m],
            item: vec![0; n * 2 * m],
            moves: vec![0; n * 2 * m * 4],
            mon: vec![0.0; n * 2 * m * widths.mon],
            mask: vec![0.0; n * 2 * m],
            side: vec![0.0; n * 2 * widths.side],
            field: vec![0.0; n * widths.field],
            unknown_volatiles: HashMap::new(),
        }
    }

    /// The whole arrays to write into.
    pub fn rows_mut(&mut self, widths: &Widths) -> EncodedMut<'_> {
        let n = self.field.len() / widths.field.max(1);
        self.blocks_mut(widths, &[n]).pop().expect("one block")
    }

    /// The arrays cut into consecutive blocks of `sizes[b]` positions each (their sum is the
    /// positions held).
    pub fn blocks_mut(&mut self, widths: &Widths, sizes: &[usize]) -> Vec<EncodedMut<'_>> {
        let m = widths.mons_per_side;
        fn cut<'a, T>(mut rest: &'a mut [T], sizes: &[usize], per: usize) -> Vec<&'a mut [T]> {
            let mut out = Vec::with_capacity(sizes.len());
            for &n in sizes {
                let (head, tail) = std::mem::take(&mut rest).split_at_mut(n * per);
                out.push(head);
                rest = tail;
            }
            out
        }
        let mut species = cut(&mut self.species, sizes, 2 * m).into_iter();
        let mut ability = cut(&mut self.ability, sizes, 2 * m).into_iter();
        let mut item = cut(&mut self.item, sizes, 2 * m).into_iter();
        let mut moves = cut(&mut self.moves, sizes, 2 * m * 4).into_iter();
        let mut mon = cut(&mut self.mon, sizes, 2 * m * widths.mon).into_iter();
        let mut mask = cut(&mut self.mask, sizes, 2 * m).into_iter();
        let mut side = cut(&mut self.side, sizes, 2 * widths.side).into_iter();
        let mut field = cut(&mut self.field, sizes, widths.field).into_iter();
        (0..sizes.len())
            .map(|_| EncodedMut {
                species: species.next().expect("a block"),
                ability: ability.next().expect("a block"),
                item: item.next().expect("a block"),
                moves: moves.next().expect("a block"),
                mon: mon.next().expect("a block"),
                mask: mask.next().expect("a block"),
                side: side.next().expect("a block"),
                field: field.next().expect("a block"),
            })
            .collect()
    }
}

/// Positions borrowed by a pool's items for one map (`encode_on`): each item reads its own
/// positions only to make a copy of them (`Position::detached`), never cloning or dropping a part
/// of the borrowed ones, and the asking thread does not touch them while the map runs (it is
/// inside it). So no reference count is touched by two threads (`par::Handoff`'s rule).
struct LentPositions<'p, 'q>(&'p [&'q Position]);

// SAFETY: see the type's documentation.
unsafe impl Sync for LentPositions<'_, '_> {}

impl<'p, 'q> LentPositions<'p, 'q> {
    fn get(&self) -> &'p [&'q Position] {
        self.0
    }
}

/// Positions per block of `encode_on` at least, and blocks per thread at most.
const ENCODE_BLOCK_MIN: usize = 16;
const ENCODE_BLOCKS_PER_THREAD: usize = 4;

/// `encoder.encode_positions_with(positions, rules)`, the positions cut into blocks encoded on
/// `pool`'s threads (each its own `ThreadEncoder`) straight into one set of arrays, when there is a
/// pool and `min` positions or more. The same bytes: a row depends on its position alone (the rows
/// one call shares are copies, IKA-472), and the unknown volatiles are counted per row.
pub fn encode_on(pool: Option<&crate::par::Pool>, encoder: &Encoder, positions: &[&Position], rules: EncodeRules, min: usize) -> Encoded {
    let n = positions.len();
    let Some(pool) = pool.filter(|p| p.threads() > 1 && n >= min.max(2)) else {
        return encoder.encode_positions_with(positions, rules);
    };
    let widths = &encoder.widths;
    let blocks = (pool.threads() * ENCODE_BLOCKS_PER_THREAD).min(n.div_ceil(ENCODE_BLOCK_MIN)).max(1);
    let size = n.div_ceil(blocks);
    let sizes: Vec<usize> = (0..n).step_by(size).map(|start| (start + size).min(n) - start).collect();
    let mut out = Encoded::zeroed(n, widths);
    let parts: Vec<std::sync::Mutex<Option<EncodedMut<'_>>>> =
        out.blocks_mut(widths, &sizes).into_iter().map(|b| std::sync::Mutex::new(Some(b))).collect();
    let starts: Vec<usize> = sizes.iter().scan(0, |at, s| { let start = *at; *at += s; Some(start) }).collect();
    let reg = encoder.reg;
    let lent = LentPositions(positions);
    let unknown: Vec<HashMap<String, usize>> = pool.map_with(
        sizes.len(),
        || ThreadEncoder::of(reg),
        |own, b| {
            let block = parts[b].lock().unwrap().take().expect("a block taken once");
            let copies: Vec<Position> = lent.get()[starts[b]..starts[b] + sizes[b]].iter().map(|p| p.detached()).collect();
            let refs: Vec<&Position> = copies.iter().collect();
            let mut unknown = HashMap::new();
            own.get().encode_into(&refs, rules, block, &mut unknown);
            unknown
        },
    );
    drop(parts);
    for counts in unknown {
        for (name, count) in counts {
            *out.unknown_volatiles.entry(name).or_insert(0) += count;
        }
    }
    out
}

thread_local! {
    /// A pool thread's encoder between maps (IKA-467), without its regulation, beside the
    /// regulation it was built for (its address and format): its vocabulary and its caches stay.
    static OWN_ENCODER: std::cell::RefCell<Option<((usize, String), EncoderParts)>> = const { std::cell::RefCell::new(None) };
}

/// A pool thread's encoder for one map: built on the parts the thread kept, if they are this
/// regulation's, and given back to the thread when the map lets it go.
pub struct ThreadEncoder<'a> {
    key: (usize, String),
    encoder: Option<Encoder<'a>>,
}

impl<'a> ThreadEncoder<'a> {
    pub fn of(reg: &'a Reg) -> ThreadEncoder<'a> {
        let key = (reg as *const Reg as usize, reg.format_id.clone());
        let kept = OWN_ENCODER.with(|own| own.borrow_mut().take()).filter(|(of, _)| *of == key);
        let encoder = match kept {
            Some((_, parts)) => Encoder::from_parts(reg, parts),
            None => Encoder::new(reg),
        };
        ThreadEncoder { key, encoder: Some(encoder) }
    }

    pub fn get(&self) -> &Encoder<'a> {
        self.encoder.as_ref().expect("an encoder until dropped")
    }
}

impl Drop for ThreadEncoder<'_> {
    fn drop(&mut self) {
        if let Some(encoder) = self.encoder.take() {
            let parts = encoder.into_parts();
            let key = std::mem::take(&mut self.key);
            OWN_ENCODER.with(|own| *own.borrow_mut() = Some((key, parts)));
        }
    }
}

/// `EncodingRules` in `encode.py`, the half of it the port applies: which `can_mega` rule.
///
/// Per request and not per process, because one worker plays both arms of a match through
/// one node process (IKA-141). `mega_from_slots` is revision 1 -- `mon.slot in
/// side.mega_capable_slots`, and "that list is non-empty" for `mega_available` -- kept only
/// to be played against the fix. The default is the current rule.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EncodeRules {
    pub mega_from_slots: bool,
}

/// `_StatCache`'s triple (species, nature, SP) under `Id`s and a word hasher (IKA-472: the
/// `String` key cost two allocations a Pokemon row).
type StatCache = HashMap<(IdKey, IdKey, [i64; 6]), [f64; 6], crate::bind::WordBuild>;

/// IKA-472: inside one call of `encode_positions_with`, a Pokemon row is written once and copied
/// to every later row of an equal Pokemon. A row (its ids and its numbers) reads only the
/// Pokemon, its side's `mega_used`, the encoder's vocabulary and regulation, and the rule;
/// revision 1 of the rule also reads the side's `mega_capable_slots`, so it never copies. Two
/// Pokemon are equal when they are one `Rc`, or by the derived `==`, which compares every field;
/// the hash below reads a few of the fields, and a collision costs a comparison that fails.
/// Nothing is kept from one call to the next.
///
/// Of a fill's Pokemon rows, about 92% were a Pokemon equal to another row of the same fill
/// (records/IKA-472.md).

/// The hash of those copies: a few words of what varies between the Pokemon of a game.
pub(crate) fn pokemon_hash(mon: &Pokemon, mega_used: bool) -> u64 {
    use std::hash::Hasher;
    let mut h = crate::bind::WordHasher::default();
    let first = |id: Id| id.words()[0] ^ id.words()[1].rotate_left(29);
    h.write_u64(first(mon.species));
    // The positive control (`same_pokemon`) hashes the species alone, so a Pokemon of the same
    // species meets the comparison it weakens.
    #[cfg(feature = "ika472-row-control")]
    return {
        let _ = mega_used;
        h.finish()
    };
    h.write_u64(mon.hp as u64);
    h.write_u64(mon.maxhp as u64);
    let mut boosts = 0u64;
    for (i, b) in mon.boosts.iter().enumerate() {
        boosts |= (*b as u8 as u64) << (8 * i);
    }
    h.write_u64(boosts);
    h.write_u64(mon.status.map(first).unwrap_or(0));
    h.write_u64(mon.item.map(first).unwrap_or(0));
    h.write_u64(first(mon.ability));
    h.write_u64(mon.last_move.map(first).unwrap_or(0));
    h.write_u64(mon.active_index.map(|i| i as u64 + 1).unwrap_or(0));
    h.write_u64(
        u64::from(mon.fainted)
            | u64::from(mon.is_mega) << 1
            | u64::from(mon.trapped) << 2
            | u64::from(mon.newly_switched) << 3
            | u64::from(mega_used) << 4,
    );
    h.write_u64(mon.status_counter.unwrap_or(-1) as u64);
    for slot in mon.moves.iter() {
        h.write_u64(slot.pp as u64 ^ (u64::from(slot.disabled) << 40));
    }
    h.write_u64(mon.volatiles.len() as u64 | (mon.unmodelled_volatiles.len() as u64) << 32);
    for effect in &mon.volatiles {
        h.write_u64(first(effect.id) ^ effect.duration.unwrap_or(-1) as u64);
    }
    h.finish()
}

/// Whether a row may be copied from `kept` to `mon`: equal by the derived `==`. Built with
/// `ika472-row-control`, only the species is compared, so a row is copied from a different
/// Pokemon (the positive control of `encode-bench --check`).
#[inline]
fn same_pokemon(kept: &Pokemon, mon: &Pokemon) -> bool {
    #[cfg(feature = "ika472-row-control")]
    return kept.species == mon.species;
    #[cfg(not(feature = "ika472-row-control"))]
    return kept == mon;
}

pub struct Encoder<'a> {
    reg: &'a Reg,
    pub vocab: Vocabulary,
    pub widths: Widths,
    /// `_StatCache`: live stats from SP, memoised. The key is the same triple.
    stats: std::cell::RefCell<StatCache>,
    /// IKA-429: the bind columns' pair rolls, under exact keys (`bind::BindCache`).
    pub bind_cache: std::cell::RefCell<crate::bind::BindCache>,
    /// IKA-472: rows copied from the same `Rc`, rows copied from an equal Pokemon, and rows
    /// written, since the encoder was made.
    row_counts: std::cell::Cell<[usize; 3]>,
    /// Microseconds spent on the bind columns since the last `take_bind_us`.
    bind_us: std::cell::Cell<f64>,
}

/// An `Encoder` without its regulation (`Encoder::into_parts`): the vocabulary, the widths and
/// the two caches.
pub struct EncoderParts {
    vocab: Vocabulary,
    widths: Widths,
    stats: StatCache,
    bind_cache: crate::bind::BindCache,
}

impl<'a> Encoder<'a> {
    pub fn new(reg: &'a Reg) -> Encoder<'a> {
        let vocab = Vocabulary::build(reg);
        let widths = Widths {
            mon: 2 + 6 + 6 + BOOST_IDS.len() + 1 + STATUSES.len() + 8 + vocab.types.len() + 8
                + VOLATILES.len()
                + 1
                + STATE_MON_FEATURES
                + BIND_MON_FEATURES,
            side: SIDE_CONDITIONS.len() + 4 + 2 * SLOT_CONDITIONS.len() + STATE_SIDE_CONDITIONS.len()
                + BIND_SIDE_FEATURES,
            field: 2 + WEATHERS.len() + 2 + TERRAINS.len() + PSEUDO_WEATHERS.len() + 2
                + STATE_PSEUDO_WEATHERS.len(),
            mons_per_side: reg.picked_team_size,
        };
        Encoder {
            reg,
            vocab,
            widths,
            stats: Default::default(),
            bind_cache: Default::default(),
            row_counts: Default::default(),
            bind_us: Default::default(),
        }
    }

    /// This encoder's own parts, the regulation let go (IKA-467): a cell thread keeps them from
    /// one step of a read to the next, its caches warm, and builds its encoder on them again.
    pub fn into_parts(self) -> EncoderParts {
        EncoderParts {
            vocab: self.vocab,
            widths: self.widths,
            stats: self.stats.into_inner(),
            bind_cache: self.bind_cache.into_inner(),
        }
    }

    /// An encoder of `reg` on parts an encoder of the same regulation gave up (`into_parts`).
    pub fn from_parts(reg: &'a Reg, parts: EncoderParts) -> Encoder<'a> {
        Encoder {
            reg,
            vocab: parts.vocab,
            widths: parts.widths,
            stats: std::cell::RefCell::new(parts.stats),
            bind_cache: std::cell::RefCell::new(parts.bind_cache),
            row_counts: Default::default(),
            bind_us: Default::default(),
        }
    }

    /// Rows copied from the same `Rc`, rows copied from an equal Pokemon, and rows written,
    /// so far (IKA-472).
    pub fn row_counts(&self) -> [usize; 3] {
        self.row_counts.get()
    }

    /// The bind columns' microseconds since the last call (IKA-429), for a fill's header.
    pub fn take_bind_us(&self) -> f64 {
        self.bind_us.replace(0.0)
    }

    /// IKA-429: `bind::bind` through this encoder's cache (and, built with `bind-verify`,
    /// afresh as well, stopping where the two differ).
    pub fn bind_of(&self, position: &Position) -> crate::bind::Bound {
        let m = self.widths.mons_per_side;
        let bound = crate::bind::bind(self.reg, position, m, Some(&mut self.bind_cache.borrow_mut()));
        #[cfg(feature = "bind-verify")]
        {
            let fresh = crate::bind::bind(self.reg, position, m, None);
            if fresh.rows != bound.rows || fresh.sides != bound.sides {
                panic!(
                    "bind-verify: the cached bind columns differ from the fresh ones at turn {}: \
                     cached {:?} {:?}, fresh {:?} {:?}",
                    position.turn, bound.rows, bound.sides, fresh.rows, fresh.sides
                );
            }
        }
        bound
    }

    fn stats_of(&self, mon: &Pokemon) -> [f64; 6] {
        let sp = mon.sp.unwrap_or([0; 6]);
        let nature = if mon.nature.is_empty() { Id::new("Serious") } else { mon.nature };
        let key = (IdKey(mon.species), IdKey(nature), sp);
        if let Some(found) = self.stats.borrow().get(&key) {
            return *found;
        }
        let computed = match self.reg.species.get(mon.species.as_str()) {
            None => [0.0; 6],
            Some(species) => match self.reg.stats_from_sp(species, nature.as_str(), &sp) {
                Err(_) => [0.0; 6],
                Ok(values) => {
                    let mut out = [0.0f64; 6];
                    for index in 0..6 {
                        out[index] = values[index] as f64;
                    }
                    out
                }
            },
        };
        self.stats.borrow_mut().insert(key, computed);
        computed
    }

    /// IKA-472 (`encode-bench --parts`): seconds of each part of the encoding over `positions`,
    /// each part run alone over all of them: the field, the sides, the ids, the rows, the bind
    /// columns.
    pub(crate) fn part_seconds(&self, positions: &[&Position], rules: EncodeRules) -> [f64; 5] {
        let m = self.widths.mons_per_side;
        let mut field = vec![0.0f32; self.widths.field];
        let mut side = vec![0.0f32; self.widths.side];
        let mut row = vec![0.0f32; self.widths.mon];
        let mut unknown = HashMap::new();
        let mut out = [0.0f64; 5];
        let started = std::time::Instant::now();
        for position in positions {
            self.encode_field(&mut field, position);
            std::hint::black_box(&field);
        }
        out[0] = started.elapsed().as_secs_f64();
        let started = std::time::Instant::now();
        for position in positions {
            for one_side in &position.sides {
                self.encode_side(&mut side, one_side, rules);
                std::hint::black_box(&side);
            }
        }
        out[1] = started.elapsed().as_secs_f64();
        let started = std::time::Instant::now();
        let mut ids = 0i32;
        for position in positions {
            for one_side in &position.sides {
                for one_mon in one_side.pokemon.iter().take(m) {
                    ids ^= self.vocab.species_of(one_mon.species);
                    ids ^= self.vocab.ability_of(one_mon.ability);
                    ids ^= self.vocab.item_of(one_mon.item);
                    for slot in one_mon.moves.iter().take(4) {
                        ids ^= self.vocab.move_of(slot.id);
                    }
                }
            }
        }
        std::hint::black_box(ids);
        out[2] = started.elapsed().as_secs_f64();
        let started = std::time::Instant::now();
        for position in positions {
            for one_side in &position.sides {
                for one_mon in one_side.pokemon.iter().take(m) {
                    row.iter_mut().for_each(|v| *v = 0.0);
                    self.encode_mon(&mut row, one_mon, one_side, rules, &mut unknown);
                    std::hint::black_box(&row);
                }
            }
        }
        out[3] = started.elapsed().as_secs_f64();
        let started = std::time::Instant::now();
        for position in positions {
            std::hint::black_box(self.bind_of(position));
        }
        out[4] = started.elapsed().as_secs_f64();
        out
    }

    pub fn encode_positions(&self, positions: &[&Position]) -> Encoded {
        self.encode_positions_with(positions, EncodeRules::default())
    }

    pub fn encode_positions_with(&self, positions: &[&Position], rules: EncodeRules) -> Encoded {
        let mut out = timed!(0, Encoded::zeroed(positions.len(), &self.widths));
        let mut unknown = HashMap::new();
        self.encode_into(positions, rules, out.rows_mut(&self.widths), &mut unknown);
        out.unknown_volatiles = unknown;
        out
    }

    /// `encode_positions_with` into `out`, zeroed rows of `positions.len()` positions (an
    /// `Encoded`'s whole arrays, or one block of them: `Encoded::blocks_mut`), counting unknown
    /// volatiles into `unknown`. A row depends on its position alone, so a block encoded apart
    /// holds the bytes the whole call writes there.
    pub fn encode_into(&self, positions: &[&Position], rules: EncodeRules, out: EncodedMut<'_>, unknown: &mut HashMap<String, usize>) {
        let m = self.widths.mons_per_side;
        #[cfg(feature = "encode-count")]
        crate::encstats::count_call(positions, m);

        // Rows written in this call (`pokemon_hash`), by flat row: under the Pokemon's address
        // and its side's `mega_used` (the positions are borrowed for the whole call, so an
        // address names one Pokemon here), and under the hash of the Pokemon. A row that
        // counted an unknown volatile is in neither, so it is written, and counted, again.
        let mut by_address: HashMap<(usize, bool), usize, crate::bind::WordBuild> = HashMap::default();
        let mut by_content: HashMap<u64, Vec<usize>, crate::bind::WordBuild> = HashMap::default();
        let mut counts = self.row_counts.get();
        let width = self.widths.mon;
        for (b, position) in positions.iter().enumerate() {
            let field_at = b * self.widths.field;
            timed!(1, self.encode_field(&mut out.field[field_at..field_at + self.widths.field], position));
            for (s, one_side) in position.sides.iter().enumerate() {
                let side_at = (b * 2 + s) * self.widths.side;
                timed!(1, self.encode_side(
                    &mut out.side[side_at..side_at + self.widths.side],
                    one_side,
                    rules,
                ));
                for (p, one_mon) in one_side.pokemon.iter().take(m).enumerate() {
                    let flat = (b * 2 + s) * m + p;
                    let key = (std::rc::Rc::as_ptr(one_mon) as usize, one_side.mega_used);
                    let mut hash = 0;
                    if !rules.mega_from_slots {
                        let mut from = by_address.get(&key).copied();
                        if from.is_some() {
                            counts[0] += 1;
                        } else {
                            hash = pokemon_hash(one_mon, one_side.mega_used);
                            from = by_content.get(&hash).and_then(|rows| {
                                rows.iter().copied().find(|row| {
                                    // The flat row names its position, side and Pokemon.
                                    let side = &positions[row / (2 * m)].sides[(row / m) % 2];
                                    side.mega_used == one_side.mega_used
                                        && same_pokemon(&side.pokemon[row % m], one_mon)
                                })
                            });
                            if from.is_some() {
                                counts[1] += 1;
                            }
                        }
                        if let Some(from) = from {
                            out.mask[flat] = 1.0;
                            out.species[flat] = out.species[from];
                            out.ability[flat] = out.ability[from];
                            out.item[flat] = out.item[from];
                            out.moves.copy_within(from * 4..from * 4 + 4, flat * 4);
                            out.mon.copy_within(from * width..(from + 1) * width, flat * width);
                            by_address.insert(key, from);
                            continue;
                        }
                    }
                    counts[2] += 1;
                    let mon_at = flat * width;
                    #[cfg(feature = "encode-count")]
                    let ids_started = std::time::Instant::now();
                    out.mask[flat] = 1.0;
                    out.species[flat] = self.vocab.species_of(one_mon.species);
                    out.ability[flat] = self.vocab.ability_of(one_mon.ability);
                    out.item[flat] = self.vocab.item_of(one_mon.item);
                    for (k, slot) in one_mon.moves.iter().take(4).enumerate() {
                        out.moves[flat * 4 + k] = self.vocab.move_of(slot.id);
                    }
                    #[cfg(feature = "encode-count")]
                    crate::encstats::add(2, ids_started.elapsed().as_nanos() as u64);
                    let counted = timed!(3, self.encode_mon(
                        &mut out.mon[mon_at..mon_at + width],
                        one_mon,
                        one_side,
                        rules,
                        unknown,
                    ));
                    if !counted && !rules.mega_from_slots {
                        by_address.insert(key, flat);
                        by_content.entry(hash).or_default().push(flat);
                    }
                }
            }
        }
        self.row_counts.set(counts);
        // IKA-429: the bind columns, last in each Pokemon's row and each side's; timed apart
        // (`bind_us`), so a fill's header can say what they cost.
        let bind_started = std::time::Instant::now();
        for (b, position) in positions.iter().enumerate() {
            let bound = self.bind_of(position);
            for s in 0..2 {
                let side_end = (b * 2 + s + 1) * self.widths.side;
                for (k, value) in bound.sides[s].iter().enumerate() {
                    #[cfg(feature = "ika429-control")]
                    let k = (k + 1) % BIND_SIDE_FEATURES;
                    out.side[side_end - BIND_SIDE_FEATURES + k] = *value;
                }
                for p in 0..m {
                    let mon_end = ((b * 2 + s) * m + p + 1) * self.widths.mon;
                    out.mon[mon_end - BIND_MON_FEATURES..mon_end].copy_from_slice(&bound.rows[s * m + p]);
                }
            }
        }
        self.bind_us.set(self.bind_us.get() + bind_started.elapsed().as_secs_f64() * 1e6);
        #[cfg(feature = "encode-count")]
        crate::encstats::add(4, bind_started.elapsed().as_nanos() as u64);
    }

    fn encode_field(&self, out: &mut [f32], position: &Position) {
        let mut base = 0;
        let weather = position.field.weather;
        out[base] = if weather.is_none() { 1.0 } else { 0.0 };
        for (i, name) in WEATHERS.iter().enumerate() {
            out[base + 1 + i] =
                if matches!(weather, Some(w) if w.as_str() == *name) { 1.0 } else { 0.0 };
        }
        out[base + 1 + WEATHERS.len()] =
            (position.field.weather_duration.unwrap_or(0) as f64 / 8.0) as f32;
        base += 2 + WEATHERS.len();

        let terrain = position.field.terrain;
        out[base] = if terrain.is_none() { 1.0 } else { 0.0 };
        for (i, name) in TERRAINS.iter().enumerate() {
            out[base + 1 + i] =
                if matches!(terrain, Some(t) if t.as_str() == *name) { 1.0 } else { 0.0 };
        }
        out[base + 1 + TERRAINS.len()] =
            (position.field.terrain_duration.unwrap_or(0) as f64 / 8.0) as f32;
        base += 2 + TERRAINS.len();

        for (i, name) in PSEUDO_WEATHERS.iter().enumerate() {
            out[base + i] = if position.field.has_pseudo_weather(name) { 1.0 } else { 0.0 };
        }
        base += PSEUDO_WEATHERS.len();

        let turn = position.turn as f64;
        out[base] = (turn.min(TURN_CLIP) / TURN_CLIP) as f32;
        out[base + 1] = if turn <= 1.0 { 1.0 } else { 0.0 };
        base += 2;

        // IKA-425: turns left, from the effect's `duration` (absent reads 0).
        for (i, name) in STATE_PSEUDO_WEATHERS.iter().enumerate() {
            let duration = position
                .field
                .pseudo_weather
                .iter()
                .find(|p| p.id.as_str() == *name)
                .and_then(|p| p.duration)
                .unwrap_or(0);
            out[base + i] = (duration as f64 / 8.0) as f32;
        }
    }

    fn encode_side(&self, out: &mut [f32], side: &Side, rules: EncodeRules) {
        let mut base = 0;
        for (i, name) in SIDE_CONDITIONS.iter().enumerate() {
            out[base + i] = if side.has_side_condition(name) { 1.0 } else { 0.0 };
        }
        base += SIDE_CONDITIONS.len();

        let mons = &side.pokemon;
        let alive = mons.iter().filter(|p| !p.fainted).count();
        out[base] = if side.mega_used { 1.0 } else { 0.0 };
        // Read off the Pokemon, as `can_mega` is, not off `mega_capable_slots` (IKA-121),
        // unless the request asked for revision 1 (IKA-141).
        let holder = if rules.mega_from_slots {
            !side.mega_capable_slots.is_empty()
        } else {
            mons.iter().any(|p| self.vocab.holds_mega_stone(p.species, p.item))
        };
        out[base + 1] = if !side.mega_used && holder { 1.0 } else { 0.0 };
        out[base + 2] = (alive as f64 / mons.len().max(1) as f64) as f32;
        let total: i64 = mons.iter().map(|p| p.maxhp).sum();
        let total = if total == 0 { 1 } else { total };
        let live: i64 = mons.iter().map(|p| p.hp).sum();
        out[base + 3] = (live as f64 / total as f64) as f32;
        base += 4;

        for slot in 0..2 {
            for (i, name) in SLOT_CONDITIONS.iter().enumerate() {
                let present = side
                    .slot_conditions
                    .get(slot)
                    .map(|group| group.iter().any(|c| c.id.as_str() == *name))
                    .unwrap_or(false);
                out[base + i] = if present { 1.0 } else { 0.0 };
            }
            base += SLOT_CONDITIONS.len();
        }

        // IKA-425: turns left, from the condition's `duration` (absent reads 0).
        for (i, name) in STATE_SIDE_CONDITIONS.iter().enumerate() {
            let duration = side.side_condition(name).and_then(|c| c.duration).unwrap_or(0);
            #[cfg(feature = "ika425-control")]
            let i = (i + 1) % STATE_SIDE_CONDITIONS.len();
            out[base + i] = (duration as f64 / 8.0) as f32;
        }
    }

    /// Writes `mon`'s row; true when it counted an unknown volatile in `unknown`.
    fn encode_mon(
        &self,
        out: &mut [f32],
        mon: &Pokemon,
        side: &Side,
        rules: EncodeRules,
        unknown: &mut HashMap<String, usize>,
    ) -> bool {
        let mut counted = false;
        let maxhp = if mon.maxhp == 0 { 1.0 } else { mon.maxhp as f64 };
        let mut base = 0;
        out[base] = (mon.hp as f64 / maxhp) as f32;
        out[base + 1] = (maxhp / HP_SCALE) as f32;
        base += 2;

        let sp = mon.sp.unwrap_or([0; 6]);
        let stats = self.stats_of(mon);
        for index in 0..6 {
            out[base + index] = (stats[index] / STAT_SCALE) as f32;
        }
        base += 6;
        // Python divides this block in float32, not float64: `np.array(sp, float32) / 32.0`.
        for index in 0..6 {
            out[base + index] = (sp[index] as f32) / 32.0f32;
        }
        base += 6;

        for (i, _name) in BOOST_IDS.iter().enumerate() {
            out[base + i] = (mon.boosts[i] as f64 / 6.0) as f32;
        }
        base += BOOST_IDS.len();

        let status = mon.status;
        out[base] = if status.is_none() { 1.0 } else { 0.0 };
        for (i, name) in STATUSES.iter().enumerate() {
            out[base + 1 + i] =
                if matches!(status, Some(s) if s.as_str() == *name) { 1.0 } else { 0.0 };
        }
        base += 1 + STATUSES.len();

        out[base] = if mon.active_index.is_some() { 1.0 } else { 0.0 };
        out[base + 1] = if mon.active_index == Some(0) { 1.0 } else { 0.0 };
        out[base + 2] = if mon.active_index == Some(1) { 1.0 } else { 0.0 };
        out[base + 3] = if mon.fainted { 1.0 } else { 0.0 };
        out[base + 4] = if mon.is_mega { 1.0 } else { 0.0 };
        // The Pokemon's own species and stone, as `_holds_mega_stone` asks. Its party slot
        // is not an identity: resolve renumbers it on every switch, and
        // `side.mega_capable_slots` keeps the numbers from the start of the game (IKA-121).
        let holds = if rules.mega_from_slots {
            side.mega_capable_slots.contains(&mon.slot) // revision 1 (IKA-141)
        } else {
            self.vocab.holds_mega_stone(mon.species, mon.item)
        };
        out[base + 5] = if holds
            && !side.mega_used
            && !mon.is_mega
        {
            1.0
        } else {
            0.0
        };
        out[base + 6] = if mon.trapped { 1.0 } else { 0.0 };
        out[base + 7] = if mon.newly_switched { 1.0 } else { 0.0 };
        base += 8;

        // The *live* types, as stored. A Pokemon whose position leaves them empty encodes
        // as no types at all, which is what Python does -- `_encode_mon` reads `mon.types`
        // and does not fall back to the species.
        for kind in mon.types.as_slice() {
            if let Some(index) = self.vocab.type_index.get(&IdKey(*kind)) {
                out[base + index] = 1.0;
            }
        }
        base += self.vocab.types.len();

        for (i, slot) in mon.moves.iter().take(4).enumerate() {
            out[base + i] = (slot.pp as f64 / (slot.maxpp as f64).max(1.0)) as f32;
            out[base + 4 + i] = if slot.disabled { 1.0 } else { 0.0 };
        }
        base += 8;

        for volatile in &mon.volatiles {
            match self.vocab.volatile_index.get(&IdKey(volatile.id)) {
                Some(index) => out[base + index] = 1.0,
                None => {
                    out[base + VOLATILES.len()] = 1.0;
                    *unknown.entry(volatile.id.as_str().to_string()).or_insert(0) += 1;
                    counted = true;
                }
            }
        }
        for vid in &mon.unmodelled_volatiles {
            out[base + VOLATILES.len()] = 1.0;
            *unknown.entry(vid.as_str().to_string()).or_insert(0) += 1;
            counted = true;
        }
        base += VOLATILES.len() + 1;

        // IKA-425's state columns, as `_encode_mon` writes them.
        let counter = mon.status_counter.unwrap_or(0) as f64;
        out[base] =
            if matches!(status, Some(s) if s.as_str() == "slp") { (counter / 3.0) as f32 } else { 0.0 };
        out[base + 1] =
            if matches!(status, Some(s) if s.as_str() == "tox") { (counter / 8.0) as f32 } else { 0.0 };
        out[base + 2] = match mon.volatile("perishsong") {
            Some(perish) => (perish.duration.unwrap_or(0) as f64 / 4.0) as f32,
            None => 0.0,
        };
        out[base + 3] = self.move_id_of(locked_move_of(mon));
        out[base + 4] = self.move_id_of(mon.last_move);
        counted
    }

    /// A move's vocabulary integer as a float32 column (0 for none or unknown).
    fn move_id_of(&self, id: Option<crate::id::Id>) -> f32 {
        match id {
            Some(id) if !id.as_str().is_empty() => {
                self.vocab.move_of(id) as f32
            }
            _ => 0.0,
        }
    }
}

/// `encode.locked_move_of`: the move the first of `LOCK_VOLATILES` present names.
pub fn locked_move_of(mon: &Pokemon) -> Option<crate::id::Id> {
    for vid in LOCK_VOLATILES {
        if let Some(effect) = mon.volatile(vid) {
            if let Some(m) = effect.move_id {
                if !m.as_str().is_empty() {
                    return Some(m);
                }
            }
        }
    }
    None
}

#[cfg(test)]
#[path = "encode_unit_tests.rs"]
mod unit_tests;
