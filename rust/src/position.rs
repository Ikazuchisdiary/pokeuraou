//! The canonical position, mirroring `src/pokeuraou/position.py` field for field.
//!
//! The JSON on the wire is the same document Python reads and writes, which is what makes
//! the differential harness possible: Python dumps a position, Rust reads it, resolves a
//! turn, writes the successors back out, and the two documents are compared key by key.
//!
//! The representation is chosen for the copy. A turn clones the position once per branch
//! and per action, and in Python that is 16% of a generation run. Here every id is inline
//! (`Id`), boosts are a fixed array, moves are a fixed four, and the two free-form JSON
//! blobs the resolver only ever reads (`abilityState`, an effect's `extra`) are behind an
//! `Rc` -- so a clone is a memcpy plus a refcount bump, with an allocation only for the
//! volatiles a Pokemon actually carries.

use crate::id::Id;
use serde_json::{json, Map, Value};
use std::rc::Rc;

pub const STAT_IDS: [&str; 6] = ["hp", "atk", "def", "spa", "spd", "spe"];
pub const BOOST_IDS: [&str; 7] = ["atk", "def", "spa", "spd", "spe", "accuracy", "evasion"];

pub fn boost_index(name: &str) -> Option<usize> {
    BOOST_IDS.iter().position(|b| *b == name)
}

pub fn stat_index(name: &str) -> Option<usize> {
    STAT_IDS.iter().position(|s| *s == name)
}

/// A JSON object the resolver only reads. Shared rather than copied, as Python shares it.
pub type Blob = Rc<Map<String, Value>>;

/// A list a position's clones share until one of them writes to it (IKA-471).
///
/// A turn clones the position once per branch and per action, and each `Vec` in it was an
/// allocation per clone, though most of them (the side conditions, the bench order, the
/// pseudo-weathers) are the same in every branch. Reading goes through `Deref`; anything that
/// takes it mutably copies it first if another clone still holds it (`Rc::make_mut`), so the
/// code that writes to it is unchanged. `Debug` and `==` are the inner value's.
#[derive(Default)]
pub struct Shared<T>(Rc<T>);

impl<T> Shared<T> {
    pub fn new(value: T) -> Shared<T> {
        Shared(Rc::new(value))
    }
}

impl<T> Clone for Shared<T> {
    #[inline]
    fn clone(&self) -> Shared<T> {
        Shared(Rc::clone(&self.0))
    }
}

impl<T> std::ops::Deref for Shared<T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &T {
        &self.0
    }
}

impl<T: Clone> std::ops::DerefMut for Shared<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut T {
        Rc::make_mut(&mut self.0)
    }
}

impl<T: PartialEq> PartialEq for Shared<T> {
    #[inline]
    fn eq(&self, other: &Shared<T>) -> bool {
        Rc::ptr_eq(&self.0, &other.0) || *self.0 == *other.0
    }
}

impl<T: std::fmt::Debug> std::fmt::Debug for Shared<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        (*self.0).fmt(f)
    }
}

impl<T> From<T> for Shared<T> {
    fn from(value: T) -> Shared<T> {
        Shared::new(value)
    }
}

impl<'a, T> IntoIterator for &'a Shared<Vec<T>> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;
    fn into_iter(self) -> std::slice::Iter<'a, T> {
        self.0.iter()
    }
}

/// The list itself, copied only if another clone still holds it.
impl<T: Clone> IntoIterator for Shared<Vec<T>> {
    type Item = T;
    type IntoIter = std::vec::IntoIter<T>;
    fn into_iter(self) -> std::vec::IntoIter<T> {
        Rc::try_unwrap(self.0).unwrap_or_else(|shared| (*shared).clone()).into_iter()
    }
}

impl<T: serde::Serialize> serde::Serialize for Shared<T> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        (*self.0).serialize(serializer)
    }
}

impl<T> FromIterator<T> for Shared<Vec<T>> {
    fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Shared<Vec<T>> {
        Shared::new(iter.into_iter().collect())
    }
}

fn empty_blob() -> Blob {
    thread_local! {
        static EMPTY: Blob = Rc::new(Map::new());
    }
    EMPTY.with(|e| e.clone())
}

fn blob_from(value: Option<&Value>) -> Blob {
    match value.and_then(|v| v.as_object()) {
        None => empty_blob(),
        Some(map) if map.is_empty() => empty_blob(),
        Some(map) => Rc::new(map.clone()),
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Effect {
    pub id: Id,
    pub duration: Option<i64>,
    pub layers: Option<i64>,
    pub counter: Option<i64>,
    pub source_slot: Option<Id>,
    pub move_id: Option<Id>,
    pub extra: Blob,
}

impl Effect {
    pub fn new(id: Id) -> Effect {
        Effect {
            id,
            duration: None,
            layers: None,
            counter: None,
            source_slot: None,
            move_id: None,
            extra: empty_blob(),
        }
    }

    pub fn from_json(value: &Value) -> Effect {
        Effect {
            id: Id::new(value["id"].as_str().unwrap_or_default()),
            duration: value.get("duration").and_then(Value::as_i64),
            layers: value.get("layers").and_then(Value::as_i64),
            counter: value.get("counter").and_then(Value::as_i64),
            source_slot: value.get("sourceSlot").and_then(Value::as_str).map(Id::new),
            move_id: value.get("move").and_then(Value::as_str).map(Id::new),
            extra: blob_from(value.get("extra")),
        }
    }

    pub fn to_json(&self) -> Value {
        let mut out = Map::new();
        out.insert("id".into(), json!(self.id.as_str()));
        if let Some(v) = self.duration {
            out.insert("duration".into(), json!(v));
        }
        if let Some(v) = self.layers {
            out.insert("layers".into(), json!(v));
        }
        if let Some(v) = self.counter {
            out.insert("counter".into(), json!(v));
        }
        if let Some(v) = self.source_slot {
            out.insert("sourceSlot".into(), json!(v.as_str()));
        }
        if let Some(v) = self.move_id {
            out.insert("move".into(), json!(v.as_str()));
        }
        if !self.extra.is_empty() {
            out.insert("extra".into(), Value::Object((*self.extra).clone()));
        }
        Value::Object(out)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MoveSlot {
    pub id: Id,
    pub pp: i64,
    pub maxpp: i64,
    pub disabled: bool,
    pub used: bool,
}

impl MoveSlot {
    pub fn from_json(value: &Value) -> MoveSlot {
        MoveSlot {
            id: Id::new(value["id"].as_str().unwrap_or_default()),
            pp: value["pp"].as_i64().unwrap_or(0),
            maxpp: value["maxpp"].as_i64().unwrap_or(0),
            disabled: value.get("disabled").and_then(Value::as_bool).unwrap_or(false),
            used: value.get("used").and_then(Value::as_bool).unwrap_or(false),
        }
    }

    pub fn to_json(&self) -> Value {
        json!({
            "id": self.id.as_str(),
            "pp": self.pp,
            "maxpp": self.maxpp,
            "disabled": self.disabled,
            "used": self.used,
        })
    }

    pub fn usable(&self) -> bool {
        self.pp > 0 && !self.disabled
    }
}

/// Up to four move slots, inline.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Moves {
    slots: [Option<MoveSlot>; 4],
}

impl Moves {
    pub fn len(&self) -> usize {
        self.slots.iter().filter(|s| s.is_some()).count()
    }
    pub fn iter(&self) -> impl Iterator<Item = &MoveSlot> {
        self.slots.iter().flatten()
    }
    pub fn iter_mut(&mut self) -> impl Iterator<Item = &mut MoveSlot> {
        self.slots.iter_mut().flatten()
    }
    pub fn get(&self, move_id: Id) -> Option<&MoveSlot> {
        self.iter().find(|m| m.id == move_id)
    }
    pub fn get_mut(&mut self, move_id: Id) -> Option<&mut MoveSlot> {
        self.iter_mut().find(|m| m.id == move_id)
    }
    pub fn push(&mut self, slot: MoveSlot) {
        for place in self.slots.iter_mut() {
            if place.is_none() {
                *place = Some(slot);
                return;
            }
        }
        panic!("a Pokemon with more than four moves");
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Pokemon {
    pub slot: usize,
    pub species: Id,
    pub base_species: Id,
    /// Empty means "use the species' types".
    pub types: Types,
    pub ability: Id,
    pub nature: Id,
    pub moves: Moves,
    pub hp: i64,
    pub maxhp: i64,
    pub level: i64,
    pub gender: Id,
    pub item: Option<Id>,
    pub base_item: Option<Id>,
    pub sp: Option<[i64; 6]>,
    pub fainted: bool,
    pub status: Option<Id>,
    pub status_duration: Option<i64>,
    pub status_counter: Option<i64>,
    pub boosts: [i8; 7],
    pub volatiles: Vec<Effect>,
    pub unmodelled_volatiles: Vec<Id>,
    pub is_mega: bool,
    pub active_index: Option<usize>,
    pub trapped: bool,
    pub newly_switched: bool,
    pub last_move: Option<Id>,
    pub locked_move: Option<Id>,
    pub move_last_turn_failed: bool,
    pub times_attacked: i64,
    pub active_move_actions: i64,
    pub ability_state: Blob,
    pub stats_override: Option<[i64; 6]>,
    pub transformed: bool,
    /// What a switch out or a faint gives back to a transformed Pokemon (IKA-219):
    /// Showdown's `baseAbility` and `baseMoveSlots`. Boxed, and only while `transformed`,
    /// so the Pokemon every branch copies grows by one pointer.
    pub transform_base: Option<Box<TransformBase>>,
    /// Battle Bond has fired (Showdown's `Pokemon.bondTriggered`): once per battle, so it
    /// outlives a switch out. `bondTriggered` on the wire, written only when true.
    pub bond_triggered: bool,
}

/// `clearVolatile`'s `ability = baseAbility` and `moveSlots = baseMoveSlots.slice()`.
#[derive(Clone, Debug, PartialEq)]
pub struct TransformBase {
    pub ability: Id,
    pub moves: Moves,
}

/// A Pokemon's live types: at most three, inline.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Types {
    len: u8,
    names: [Id; 3],
}

impl Types {
    pub fn from_slice(items: &[Id]) -> Types {
        assert!(items.len() <= 3, "a Pokemon with more than three types");
        let mut names = [Id::EMPTY; 3];
        names[..items.len()].copy_from_slice(items);
        Types { len: items.len() as u8, names }
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn as_slice(&self) -> &[Id] {
        &self.names[..self.len as usize]
    }
    pub fn contains(&self, name: &str) -> bool {
        self.as_slice().iter().any(|t| t.as_str() == name)
    }
}

impl Pokemon {
    pub fn from_json(value: &Value) -> Pokemon {
        let mut moves = Moves::default();
        if let Some(list) = value["moves"].as_array() {
            for entry in list {
                moves.push(MoveSlot::from_json(entry));
            }
        }
        let mut boosts = [0i8; 7];
        if let Some(map) = value.get("boosts").and_then(Value::as_object) {
            for (name, amount) in map {
                if let Some(index) = boost_index(name) {
                    boosts[index] = amount.as_i64().unwrap_or(0) as i8;
                }
            }
        }
        let types: Vec<Id> = value
            .get("types")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_str).map(Id::new).collect())
            .unwrap_or_default();
        let species = Id::new(value["species"].as_str().unwrap_or_default());
        Pokemon {
            slot: value["slot"].as_u64().unwrap_or(0) as usize,
            species,
            base_species: value
                .get("baseSpecies")
                .and_then(Value::as_str)
                .map(Id::new)
                .unwrap_or(species),
            types: Types::from_slice(&types),
            ability: Id::new(value["ability"].as_str().unwrap_or_default()),
            nature: value
                .get("nature")
                .and_then(Value::as_str)
                .map(Id::new)
                .unwrap_or_else(|| Id::new("Serious")),
            moves,
            hp: value["hp"].as_i64().unwrap_or(0),
            maxhp: value["maxhp"].as_i64().unwrap_or(0),
            level: value.get("level").and_then(Value::as_i64).unwrap_or(50),
            gender: value
                .get("gender")
                .and_then(Value::as_str)
                .map(Id::new)
                .unwrap_or_else(|| Id::new("N")),
            item: value.get("item").and_then(Value::as_str).map(Id::new),
            base_item: value.get("baseItem").and_then(Value::as_str).map(Id::new),
            sp: read_stats(value.get("sp")),
            fainted: value.get("fainted").and_then(Value::as_bool).unwrap_or(false),
            status: value.get("status").and_then(Value::as_str).map(Id::new),
            status_duration: value.get("statusDuration").and_then(Value::as_i64),
            status_counter: value.get("statusCounter").and_then(Value::as_i64),
            boosts,
            volatiles: value
                .get("volatiles")
                .and_then(Value::as_array)
                .map(|a| a.iter().map(Effect::from_json).collect())
                .unwrap_or_default(),
            unmodelled_volatiles: value
                .get("unmodelledVolatiles")
                .and_then(Value::as_array)
                .map(|a| a.iter().filter_map(Value::as_str).map(Id::new).collect())
                .unwrap_or_default(),
            is_mega: value.get("isMega").and_then(Value::as_bool).unwrap_or(false),
            active_index: value.get("activeIndex").and_then(Value::as_u64).map(|v| v as usize),
            trapped: value.get("trapped").and_then(Value::as_bool).unwrap_or(false),
            newly_switched: value.get("newlySwitched").and_then(Value::as_bool).unwrap_or(false),
            last_move: value.get("lastMove").and_then(Value::as_str).map(Id::new),
            locked_move: value.get("lockedMove").and_then(Value::as_str).map(Id::new),
            move_last_turn_failed: value
                .get("moveLastTurnFailed")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            times_attacked: value.get("timesAttacked").and_then(Value::as_i64).unwrap_or(0),
            active_move_actions: value
                .get("activeMoveActions")
                .and_then(Value::as_i64)
                .unwrap_or(0),
            ability_state: blob_from(value.get("abilityState")),
            stats_override: read_stats(value.get("statsOverride")),
            transformed: value.get("transformed").and_then(Value::as_bool).unwrap_or(false),
            transform_base: transform_base_from(value),
            bond_triggered: value.get("bondTriggered").and_then(Value::as_bool).unwrap_or(false),
        }
    }

    pub fn to_json(&self) -> Value {
        let mut boosts = Map::new();
        for (index, name) in BOOST_IDS.iter().enumerate() {
            if self.boosts[index] != 0 {
                boosts.insert((*name).into(), json!(self.boosts[index]));
            }
        }
        let mut out = Map::new();
        out.insert("slot".into(), json!(self.slot));
        out.insert("species".into(), json!(self.species.as_str()));
        out.insert("baseSpecies".into(), json!(self.base_species.as_str()));
        out.insert(
            "types".into(),
            Value::Array(self.types.as_slice().iter().map(|t| json!(t.as_str())).collect()),
        );
        out.insert("level".into(), json!(self.level));
        out.insert("gender".into(), json!(self.gender.as_str()));
        out.insert("ability".into(), json!(self.ability.as_str()));
        out.insert("item".into(), id_json(self.item));
        out.insert("baseItem".into(), id_json(self.base_item));
        out.insert("nature".into(), json!(self.nature.as_str()));
        out.insert("sp".into(), stats_json(self.sp, &STAT_IDS));
        out.insert(
            "moves".into(),
            Value::Array(self.moves.iter().map(MoveSlot::to_json).collect()),
        );
        out.insert("hp".into(), json!(self.hp));
        out.insert("maxhp".into(), json!(self.maxhp));
        out.insert("fainted".into(), json!(self.fainted));
        out.insert("status".into(), id_json(self.status));
        out.insert("boosts".into(), Value::Object(boosts));
        out.insert(
            "volatiles".into(),
            Value::Array(self.volatiles.iter().map(Effect::to_json).collect()),
        );
        out.insert(
            "unmodelledVolatiles".into(),
            Value::Array(self.unmodelled_volatiles.iter().map(|v| json!(v.as_str())).collect()),
        );
        out.insert("isMega".into(), json!(self.is_mega));
        out.insert("activeIndex".into(), match self.active_index {
            None => Value::Null,
            Some(v) => json!(v),
        });
        out.insert("trapped".into(), json!(self.trapped));
        out.insert("newlySwitched".into(), json!(self.newly_switched));
        out.insert("lastMove".into(), id_json(self.last_move));
        out.insert("lockedMove".into(), id_json(self.locked_move));
        out.insert("moveLastTurnFailed".into(), json!(self.move_last_turn_failed));
        out.insert("timesAttacked".into(), json!(self.times_attacked));
        out.insert("activeMoveActions".into(), json!(self.active_move_actions));
        out.insert("abilityState".into(), Value::Object((*self.ability_state).clone()));
        out.insert("transformed".into(), json!(self.transformed));
        if self.stats_override.is_some() {
            out.insert("statsOverride".into(), stats_json(self.stats_override, &STAT_IDS));
        }
        if let Some(base) = self.transform_base.as_deref() {
            out.insert("baseAbility".into(), json!(base.ability.as_str()));
            out.insert(
                "baseMoves".into(),
                Value::Array(base.moves.iter().map(MoveSlot::to_json).collect()),
            );
        }
        if let Some(v) = self.status_duration {
            out.insert("statusDuration".into(), json!(v));
        }
        if let Some(v) = self.status_counter {
            out.insert("statusCounter".into(), json!(v));
        }
        if self.bond_triggered {
            out.insert("bondTriggered".into(), json!(true));
        }
        Value::Object(out)
    }

    pub fn is_active(&self) -> bool {
        self.active_index.is_some()
    }

    pub fn volatile(&self, vid: &str) -> Option<&Effect> {
        self.volatiles.iter().find(|v| v.id.as_str() == vid)
    }

    pub fn volatile_mut(&mut self, vid: &str) -> Option<&mut Effect> {
        self.volatiles.iter_mut().find(|v| v.id.as_str() == vid)
    }

    pub fn has_volatile(&self, vid: &str) -> bool {
        self.volatile(vid).is_some()
    }
}

/// `baseAbility` and `baseMoves`, which the bridge writes only for a transformed Pokemon.
fn transform_base_from(value: &Value) -> Option<Box<TransformBase>> {
    let ability = value.get("baseAbility").and_then(Value::as_str)?;
    let mut moves = Moves::default();
    for entry in value.get("baseMoves").and_then(Value::as_array)? {
        moves.push(MoveSlot::from_json(entry));
    }
    Some(Box::new(TransformBase { ability: Id::new(ability), moves }))
}

fn id_json(value: Option<Id>) -> Value {
    match value {
        None => Value::Null,
        Some(v) => json!(v.as_str()),
    }
}

fn read_stats(value: Option<&Value>) -> Option<[i64; 6]> {
    let map = value?.as_object()?;
    let mut out = [0i64; 6];
    for (name, amount) in map {
        if let Some(index) = stat_index(name) {
            out[index] = amount.as_i64().unwrap_or(0);
        }
    }
    Some(out)
}

fn stats_json(values: Option<[i64; 6]>, names: &[&str; 6]) -> Value {
    match values {
        None => Value::Null,
        Some(values) => {
            let mut out = Map::new();
            for (index, name) in names.iter().enumerate() {
                out.insert((*name).into(), json!(values[index]));
            }
            Value::Object(out)
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Side {
    pub id: Rc<str>,
    pub name: Rc<str>,
    pub active: Shared<Vec<Option<usize>>>,
    /// Shared, not owned. A `Pokemon` is 928 bytes and a side holds six, so cloning a
    /// position used to copy eleven kilobytes -- and the resolver clones one 44 times a
    /// turn, which measured at 65% of its whole cost. A turn touches the two Pokemon that
    /// are out; the rest are on the bench and identical in every branch. `Rc::make_mut`
    /// copies one only when something writes to it while it is still shared.
    pub pokemon: Shared<Vec<Rc<Pokemon>>>,
    pub side_conditions: Shared<Vec<Effect>>,
    pub slot_conditions: Shared<Vec<Vec<Effect>>>,
    pub mega_used: bool,
    /// Party slots holding their own mega stone *as numbered when the side was built*.
    /// Resolve renumbers `Pokemon.slot` on a switch and does not touch this, so it is not
    /// an identity; `Reg::holds_mega_stone` is what the encoder asks (IKA-121).
    pub mega_capable_slots: Shared<Vec<usize>>,
}

impl Side {
    pub fn from_json(value: &Value) -> Side {
        Side {
            id: Rc::from(value["id"].as_str().unwrap_or_default()),
            name: Rc::from(
                value
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or_else(|| value["id"].as_str().unwrap_or_default()),
            ),
            active: value["active"]
                .as_array()
                .map(|a| a.iter().map(|v| v.as_u64().map(|n| n as usize)).collect())
                .unwrap_or_default(),
            pokemon: value["pokemon"]
                .as_array()
                .map(|a| a.iter().map(|v| Rc::new(Pokemon::from_json(v))).collect())
                .unwrap_or_default(),
            side_conditions: value
                .get("sideConditions")
                .and_then(Value::as_array)
                .map(|a| a.iter().map(Effect::from_json).collect())
                .unwrap_or_default(),
            slot_conditions: value
                .get("slotConditions")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .map(|g| {
                            g.as_array()
                                .map(|inner| inner.iter().map(Effect::from_json).collect())
                                .unwrap_or_default()
                        })
                        .collect()
                })
                .unwrap_or_default(),
            mega_used: value.get("megaUsed").and_then(Value::as_bool).unwrap_or(false),
            mega_capable_slots: value
                .get("megaCapableSlots")
                .and_then(Value::as_array)
                .map(|a| a.iter().filter_map(Value::as_u64).map(|v| v as usize).collect())
                .unwrap_or_default(),
        }
    }

    pub fn to_json(&self) -> Value {
        json!({
            "id": &*self.id,
            "name": &*self.name,
            "active": self.active.iter().map(|s| match s {
                None => Value::Null,
                Some(v) => json!(v),
            }).collect::<Vec<_>>(),
            "pokemon": self.pokemon.iter().map(|m| m.to_json()).collect::<Vec<_>>(),
            "sideConditions": self.side_conditions.iter().map(Effect::to_json).collect::<Vec<_>>(),
            "slotConditions": self.slot_conditions.iter()
                .map(|g| g.iter().map(Effect::to_json).collect::<Vec<_>>())
                .collect::<Vec<_>>(),
            "megaUsed": self.mega_used,
            "megaCapableSlots": self.mega_capable_slots,
        })
    }

    pub fn side_condition(&self, cid: &str) -> Option<&Effect> {
        self.side_conditions.iter().find(|c| c.id.as_str() == cid)
    }

    pub fn has_side_condition(&self, cid: &str) -> bool {
        self.side_condition(cid).is_some()
    }

    pub fn active_pokemon(&self, slot: usize) -> Option<&Pokemon> {
        self.active.get(slot).copied().flatten().map(|index| &*self.pokemon[index])
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Field {
    pub weather: Option<Id>,
    pub weather_duration: Option<i64>,
    pub terrain: Option<Id>,
    pub terrain_duration: Option<i64>,
    pub pseudo_weather: Shared<Vec<Effect>>,
}

impl Field {
    pub fn from_json(value: &Value) -> Field {
        Field {
            weather: value.get("weather").and_then(Value::as_str).map(Id::new),
            weather_duration: value.get("weatherDuration").and_then(Value::as_i64),
            terrain: value.get("terrain").and_then(Value::as_str).map(Id::new),
            terrain_duration: value.get("terrainDuration").and_then(Value::as_i64),
            pseudo_weather: value
                .get("pseudoWeather")
                .and_then(Value::as_array)
                .map(|a| a.iter().map(Effect::from_json).collect())
                .unwrap_or_default(),
        }
    }

    pub fn to_json(&self) -> Value {
        let mut out = Map::new();
        out.insert("weather".into(), id_json(self.weather));
        out.insert("terrain".into(), id_json(self.terrain));
        out.insert(
            "pseudoWeather".into(),
            Value::Array(self.pseudo_weather.iter().map(Effect::to_json).collect()),
        );
        if let Some(v) = self.weather_duration {
            out.insert("weatherDuration".into(), json!(v));
        }
        if let Some(v) = self.terrain_duration {
            out.insert("terrainDuration".into(), json!(v));
        }
        Value::Object(out)
    }

    pub fn has_pseudo_weather(&self, pid: &str) -> bool {
        self.pseudo_weather.iter().any(|p| p.id.as_str() == pid)
    }

    pub fn trick_room(&self) -> bool {
        self.has_pseudo_weather("trickroom")
    }
}

/// How many positions have been cloned. The resolver's cost is largely this, and a
/// counter is the only honest way to say how largely: an atomic increment beside an
/// allocation is noise, and the alternative is guessing.
pub static CLONES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// How many times a write to a shared Pokemon forced a copy of it. The counterpart to
/// `CLONES`: sharing only pays if this stays well under twelve per clone.
pub static UNSHARED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

impl Clone for Position {
    fn clone(&self) -> Position {
        CLONES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        #[cfg(feature = "profile")]
        let started = std::time::Instant::now();
        let copy = Position {
            format: self.format.clone(),
            sides: self.sides.clone(),
            turn: self.turn,
            field: self.field.clone(),
            request_state: self.request_state.clone(),
            ended: self.ended,
            winner: self.winner.clone(),
        };
        #[cfg(feature = "profile")]
        CLONE_NS.fetch_add(started.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        copy
    }
}

#[cfg(feature = "profile")]
pub static CLONE_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[derive(Debug, PartialEq)]
pub struct Position {
    /// `Rc<str>` rather than `String` throughout: none of these ever changes during a turn,
    /// and cloning one used to be an allocation apiece. With the Pokemon shared the clone
    /// became allocation-bound rather than copy-bound, and this is where the allocations
    /// were. A refcount bump has no length limit, which `Id` would impose.
    pub format: Rc<str>,
    /// Exactly two, which is what a battle has. A `Vec` here was one more allocation per
    /// clone for a length that is never anything else.
    pub sides: [Side; 2],
    pub turn: i64,
    pub field: Field,
    pub request_state: Rc<str>,
    pub ended: bool,
    pub winner: Option<Rc<str>>,
}

impl Position {
    pub fn from_json(value: &Value) -> Position {
        let started = std::time::Instant::now();
        let position = Position::from_json_untimed(value);
        crate::wire::POSITION_READ.add(started);
        position
    }

    fn from_json_untimed(value: &Value) -> Position {
        Position {
            format: Rc::from(value["format"].as_str().unwrap_or_default()),
            sides: {
                let listed = value["sides"].as_array().map(Vec::as_slice).unwrap_or(&[]);
                if listed.len() != 2 {
                    panic!("a position has two sides, not {}", listed.len());
                }
                [Side::from_json(&listed[0]), Side::from_json(&listed[1])]
            },
            turn: value.get("turn").and_then(Value::as_i64).unwrap_or(1),
            field: value.get("field").map(Field::from_json).unwrap_or_default(),
            request_state: Rc::from(
                value.get("requestState").and_then(Value::as_str).unwrap_or("move"),
            ),
            ended: value.get("ended").and_then(Value::as_bool).unwrap_or(false),
            winner: value.get("winner").and_then(Value::as_str).map(Rc::from),
        }
    }

    pub fn to_json(&self) -> Value {
        let started = std::time::Instant::now();
        let value = self.to_json_untimed();
        crate::wire::POSITION_WRITE.add(started);
        value
    }

    fn to_json_untimed(&self) -> Value {
        json!({
            "format": &*self.format,
            "turn": self.turn,
            "field": self.field.to_json(),
            "sides": self.sides.iter().map(Side::to_json).collect::<Vec<_>>(),
            "requestState": &*self.request_state,
            "ended": self.ended,
            "winner": match &self.winner {
                None => Value::Null,
                Some(w) => json!(&**w),
            },
        })
    }

    pub fn mon_at(&self, side: usize, slot: usize) -> Option<&Pokemon> {
        self.sides.get(side)?.active_pokemon(slot)
    }

    pub fn mon_at_mut(&mut self, side: usize, slot: usize) -> Option<&mut Pokemon> {
        let index = (*self.sides.get(side)?).active.get(slot).copied().flatten()?;
        let shared = &mut self.sides[side].pokemon[index];
        if Rc::strong_count(shared) > 1 {
            UNSHARED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        Some(Rc::make_mut(shared))
    }
}

// ---------------------------------------------------------------------------
// M-SM (Milestone 1C): a copy for another thread, and a structural hash
// ---------------------------------------------------------------------------

/// A blob of its own: the same map in a new `Rc` (`src`'s count is not touched). `fresh`: an
/// empty one is a new `Rc` too, not the thread's shared empty blob (`Position::sendable`).
fn detached_blob(src: &Blob, fresh: bool) -> Blob {
    if src.is_empty() {
        if fresh {
            Rc::new(Map::new())
        } else {
            empty_blob()
        }
    } else {
        Rc::new((**src).clone())
    }
}

impl Effect {
    fn detached(&self, fresh: bool) -> Effect {
        Effect {
            id: self.id,
            duration: self.duration,
            layers: self.layers,
            counter: self.counter,
            source_slot: self.source_slot,
            move_id: self.move_id,
            extra: detached_blob(&self.extra, fresh),
        }
    }
}

impl Pokemon {
    fn detached(&self, fresh: bool) -> Pokemon {
        Pokemon {
            slot: self.slot,
            species: self.species,
            base_species: self.base_species,
            types: self.types,
            ability: self.ability,
            nature: self.nature,
            moves: self.moves,
            hp: self.hp,
            maxhp: self.maxhp,
            level: self.level,
            gender: self.gender,
            item: self.item,
            base_item: self.base_item,
            sp: self.sp,
            fainted: self.fainted,
            status: self.status,
            status_duration: self.status_duration,
            status_counter: self.status_counter,
            boosts: self.boosts,
            volatiles: self.volatiles.iter().map(|e| e.detached(fresh)).collect(),
            unmodelled_volatiles: self.unmodelled_volatiles.clone(),
            is_mega: self.is_mega,
            active_index: self.active_index,
            trapped: self.trapped,
            newly_switched: self.newly_switched,
            last_move: self.last_move,
            locked_move: self.locked_move,
            move_last_turn_failed: self.move_last_turn_failed,
            times_attacked: self.times_attacked,
            active_move_actions: self.active_move_actions,
            ability_state: detached_blob(&self.ability_state, fresh),
            stats_override: self.stats_override,
            transformed: self.transformed,
            transform_base: self.transform_base.clone(),
            bond_triggered: self.bond_triggered,
        }
    }
}

impl Side {
    fn detached(&self, fresh: bool) -> Side {
        Side {
            id: Rc::from(&*self.id),
            name: Rc::from(&*self.name),
            active: Shared::new((*self.active).clone()),
            pokemon: Shared::new(self.pokemon.iter().map(|m| Rc::new(m.detached(fresh))).collect()),
            side_conditions: Shared::new(self.side_conditions.iter().map(|e| e.detached(fresh)).collect()),
            slot_conditions: Shared::new(
                self.slot_conditions.iter().map(|g| g.iter().map(|e| e.detached(fresh)).collect()).collect(),
            ),
            mega_used: self.mega_used,
            mega_capable_slots: Shared::new((*self.mega_capable_slots).clone()),
        }
    }
}

/// A word hasher for `Position::structural_hash` (FxHash over whole words).
type Words = crate::bind::WordHasher;

fn hash_id(h: &mut Words, id: Id) {
    for w in id.words() {
        std::hash::Hasher::write_u64(h, w);
    }
}

fn hash_opt_id(h: &mut Words, id: Option<Id>) {
    match id {
        None => std::hash::Hasher::write_u64(h, u64::MAX),
        Some(id) => hash_id(h, id),
    }
}

fn hash_i64(h: &mut Words, v: i64) {
    std::hash::Hasher::write_u64(h, v as u64);
}

fn hash_opt_i64(h: &mut Words, v: Option<i64>) {
    match v {
        None => std::hash::Hasher::write_u64(h, 0x9e37_79b9_7f4a_7c15),
        Some(v) => {
            std::hash::Hasher::write_u64(h, 1);
            hash_i64(h, v);
        }
    }
}

fn hash_str(h: &mut Words, s: &str) {
    std::hash::Hasher::write_u64(h, s.len() as u64);
    std::hash::Hasher::write(h, s.as_bytes());
}

/// A JSON value's hash; a map's entries summed, so two maps equal in another key order hash
/// alike (`==` on them ignores the order too).
fn value_hash(v: &Value) -> u64 {
    let mut h = Words::default();
    match v {
        Value::Null => std::hash::Hasher::write_u64(&mut h, 1),
        Value::Bool(b) => std::hash::Hasher::write_u64(&mut h, 2 + *b as u64),
        Value::Number(n) => {
            std::hash::Hasher::write_u64(&mut h, 4);
            match (n.as_i64(), n.as_u64(), n.as_f64()) {
                (Some(i), _, _) => hash_i64(&mut h, i),
                (None, Some(u), _) => std::hash::Hasher::write_u64(&mut h, u),
                (None, None, Some(f)) => std::hash::Hasher::write_u64(&mut h, f.to_bits()),
                _ => {}
            }
        }
        Value::String(s) => {
            std::hash::Hasher::write_u64(&mut h, 5);
            hash_str(&mut h, s);
        }
        Value::Array(a) => {
            std::hash::Hasher::write_u64(&mut h, 6);
            for x in a {
                std::hash::Hasher::write_u64(&mut h, value_hash(x));
            }
        }
        Value::Object(m) => {
            std::hash::Hasher::write_u64(&mut h, 7);
            std::hash::Hasher::write_u64(&mut h, map_hash(m));
        }
    }
    std::hash::Hasher::finish(&h)
}

fn map_hash(m: &Map<String, Value>) -> u64 {
    let mut sum = m.len() as u64;
    for (k, v) in m {
        let mut h = Words::default();
        hash_str(&mut h, k);
        std::hash::Hasher::write_u64(&mut h, value_hash(v));
        sum = sum.wrapping_add(std::hash::Hasher::finish(&h));
    }
    sum
}

fn hash_blob(h: &mut Words, b: &Blob) {
    if b.is_empty() {
        std::hash::Hasher::write_u64(h, 0);
    } else {
        std::hash::Hasher::write_u64(h, map_hash(b));
    }
}

fn hash_effect(h: &mut Words, e: &Effect) {
    hash_id(h, e.id);
    hash_opt_i64(h, e.duration);
    hash_opt_i64(h, e.layers);
    hash_opt_i64(h, e.counter);
    hash_opt_id(h, e.source_slot);
    hash_opt_id(h, e.move_id);
    hash_blob(h, &e.extra);
}

fn hash_effects(h: &mut Words, list: &[Effect]) {
    std::hash::Hasher::write_u64(h, list.len() as u64);
    for e in list {
        hash_effect(h, e);
    }
}

fn hash_moves(h: &mut Words, moves: &Moves) {
    std::hash::Hasher::write_u64(h, moves.len() as u64);
    for m in moves.iter() {
        hash_id(h, m.id);
        hash_i64(h, m.pp);
        hash_i64(h, m.maxpp);
        std::hash::Hasher::write_u64(h, m.disabled as u64 | (m.used as u64) << 1);
    }
}

fn hash_stats(h: &mut Words, s: Option<[i64; 6]>) {
    match s {
        None => std::hash::Hasher::write_u64(h, u64::MAX - 1),
        Some(s) => s.iter().for_each(|v| hash_i64(h, *v)),
    }
}

fn hash_pokemon(h: &mut Words, p: &Pokemon) {
    std::hash::Hasher::write_u64(h, p.slot as u64);
    hash_pokemon_unslotted(h, p);
}

/// `hash_pokemon` without its party index (`p.slot`): the public key's (Milestone 3-B).
fn hash_pokemon_unslotted(h: &mut Words, p: &Pokemon) {
    hash_id(h, p.species);
    hash_id(h, p.base_species);
    std::hash::Hasher::write_u64(h, p.types.as_slice().len() as u64);
    for t in p.types.as_slice() {
        hash_id(h, *t);
    }
    hash_id(h, p.ability);
    hash_id(h, p.nature);
    hash_moves(h, &p.moves);
    hash_i64(h, p.hp);
    hash_i64(h, p.maxhp);
    hash_i64(h, p.level);
    hash_id(h, p.gender);
    hash_opt_id(h, p.item);
    hash_opt_id(h, p.base_item);
    hash_stats(h, p.sp);
    hash_opt_id(h, p.status);
    hash_opt_i64(h, p.status_duration);
    hash_opt_i64(h, p.status_counter);
    let mut boosts = 0u64;
    for (i, b) in p.boosts.iter().enumerate() {
        boosts |= (*b as u8 as u64) << (8 * i);
    }
    std::hash::Hasher::write_u64(h, boosts);
    hash_effects(h, &p.volatiles);
    std::hash::Hasher::write_u64(h, p.unmodelled_volatiles.len() as u64);
    for v in &p.unmodelled_volatiles {
        hash_id(h, *v);
    }
    let flags = p.fainted as u64
        | (p.is_mega as u64) << 1
        | (p.trapped as u64) << 2
        | (p.newly_switched as u64) << 3
        | (p.move_last_turn_failed as u64) << 4
        | (p.transformed as u64) << 5
        | (p.bond_triggered as u64) << 6;
    std::hash::Hasher::write_u64(h, flags);
    std::hash::Hasher::write_u64(h, p.active_index.map_or(u64::MAX, |i| i as u64));
    hash_opt_id(h, p.last_move);
    hash_opt_id(h, p.locked_move);
    hash_i64(h, p.times_attacked);
    hash_i64(h, p.active_move_actions);
    hash_blob(h, &p.ability_state);
    hash_stats(h, p.stats_override);
    match p.transform_base.as_deref() {
        None => std::hash::Hasher::write_u64(h, 0),
        Some(base) => {
            std::hash::Hasher::write_u64(h, 1);
            hash_id(h, base.ability);
            hash_moves(h, &base.moves);
        }
    }
}

fn hash_side(h: &mut Words, s: &Side) {
    hash_str(h, &s.id);
    hash_str(h, &s.name);
    std::hash::Hasher::write_u64(h, s.active.len() as u64);
    for a in s.active.iter() {
        std::hash::Hasher::write_u64(h, a.map_or(u64::MAX, |i| i as u64));
    }
    std::hash::Hasher::write_u64(h, s.pokemon.len() as u64);
    for p in s.pokemon.iter() {
        hash_pokemon(h, p);
    }
    hash_effects(h, &s.side_conditions);
    std::hash::Hasher::write_u64(h, s.slot_conditions.len() as u64);
    for g in s.slot_conditions.iter() {
        hash_effects(h, g);
    }
    std::hash::Hasher::write_u64(h, s.mega_used as u64);
    std::hash::Hasher::write_u64(h, s.mega_capable_slots.len() as u64);
    for slot in s.mega_capable_slots.iter() {
        std::hash::Hasher::write_u64(h, *slot as u64);
    }
}

impl Position {
    /// A copy that shares no `Rc` with `self` (a new graph of its own), made by reading `self`
    /// alone: no reference count of `self`'s is touched, so another thread may make one while
    /// nothing writes to `self` (M-SM's batch threads, `smmcts.rs`). `==` to `self`.
    pub fn detached(&self) -> Position {
        self.detached_in(false)
    }

    /// `detached`, its empty blobs new `Rc`s too rather than the thread's shared one: a graph
    /// that shares no `Rc` with anything, so it may be moved to another thread and used there
    /// (M-SM's lanes, `deepen/sm/lanes.rs`). `==` to `self`.
    pub fn sendable(&self) -> Position {
        self.detached_in(true)
    }

    fn detached_in(&self, fresh: bool) -> Position {
        Position {
            format: Rc::from(&*self.format),
            sides: [self.sides[0].detached(fresh), self.sides[1].detached(fresh)],
            turn: self.turn,
            field: Field {
                weather: self.field.weather,
                weather_duration: self.field.weather_duration,
                terrain: self.field.terrain,
                terrain_duration: self.field.terrain_duration,
                pseudo_weather: Shared::new(self.field.pseudo_weather.iter().map(|e| e.detached(fresh)).collect()),
            },
            request_state: Rc::from(&*self.request_state),
            ended: self.ended,
            winner: self.winner.as_deref().map(Rc::from),
        }
    }

    /// Phase C-2: every part of `self` equal to `parent`'s (each Pokemon, a side's lists, the
    /// texts) made a clone of `parent`'s, so a tree node holds only what its turn changed. A
    /// turn resolved on a pool thread starts from a `detached` copy, so its branches share
    /// nothing with the node they came from (about 12 KB a node, measured). Only the sharing
    /// changes: the contents, their hash and `==` are the same.
    pub fn share_from(&mut self, parent: &Position) {
        fn text(mine: &mut Rc<str>, theirs: &Rc<str>) {
            if !Rc::ptr_eq(mine, theirs) && **mine == **theirs {
                *mine = Rc::clone(theirs);
            }
        }
        fn list<T: PartialEq>(mine: &mut Shared<T>, theirs: &Shared<T>) {
            if !Rc::ptr_eq(&mine.0, &theirs.0) && *mine.0 == *theirs.0 {
                *mine = theirs.clone();
            }
        }
        text(&mut self.format, &parent.format);
        text(&mut self.request_state, &parent.request_state);
        list(&mut self.field.pseudo_weather, &parent.field.pseudo_weather);
        for (side, from) in self.sides.iter_mut().zip(&parent.sides) {
            text(&mut side.id, &from.id);
            text(&mut side.name, &from.name);
            list(&mut side.active, &from.active);
            list(&mut side.side_conditions, &from.side_conditions);
            list(&mut side.slot_conditions, &from.slot_conditions);
            list(&mut side.mega_capable_slots, &from.mega_capable_slots);
            if Rc::ptr_eq(&side.pokemon.0, &from.pokemon.0) {
                continue;
            }
            let same = side.pokemon.len() == from.pokemon.len()
                && side.pokemon.iter().zip(from.pokemon.iter()).all(|(a, b)| Rc::ptr_eq(a, b) || **a == **b);
            if same {
                side.pokemon = from.pokemon.clone();
                continue;
            }
            // Only the Pokemon that differ stay the branch's own.
            let mons = &mut *side.pokemon;
            for (a, b) in mons.iter_mut().zip(from.pokemon.iter()) {
                if !Rc::ptr_eq(a, b) && **a == **b {
                    *a = Rc::clone(b);
                }
            }
        }
    }

    /// A hash of every field, written word by word (no text built, nothing allocated but a
    /// non-empty blob's entries): equal positions hash alike. M-SM's transposition table keys
    /// on it and settles a collision with `==`.
    pub fn structural_hash(&self) -> u64 {
        let mut h = Words::default();
        hash_str(&mut h, &self.format);
        for s in &self.sides {
            hash_side(&mut h, s);
        }
        hash_i64(&mut h, self.turn);
        let f = &self.field;
        hash_opt_id(&mut h, f.weather);
        hash_opt_i64(&mut h, f.weather_duration);
        hash_opt_id(&mut h, f.terrain);
        hash_opt_i64(&mut h, f.terrain_duration);
        hash_effects(&mut h, &f.pseudo_weather);
        hash_str(&mut h, &self.request_state);
        std::hash::Hasher::write_u64(&mut h, self.ended as u64);
        match self.winner.as_deref() {
            None => std::hash::Hasher::write_u64(&mut h, 0),
            Some(w) => hash_str(&mut h, w),
        }
        std::hash::Hasher::finish(&h)
    }

    /// The public state's hash (Milestone 3-A, IS-MCTS; index-free since 3-B): `structural_hash`
    /// with side `side`'s party read without its party indices. Its active Pokemon are hashed by
    /// field position, each without its `slot`; its bench as a sorted multiset of the unmasked
    /// ones (each without its `slot`) and the count of the masked ones (`masked`: the unseen
    /// bench, by party index), nothing else of them; and its `mega_capable_slots` left out (it
    /// names the bench's items by party index). Two completions that hold the unseen bench at
    /// other indices, or swapped a seen Pokemon into another index on a switch, hash alike;
    /// `public_same` settles a collision.
    pub fn public_hash(&self, side: usize, masked: &[bool]) -> u64 {
        let mut h = Words::default();
        hash_str(&mut h, &self.format);
        for (i, s) in self.sides.iter().enumerate() {
            if i == side {
                hash_side_masked(&mut h, s, masked);
            } else {
                hash_side(&mut h, s);
            }
        }
        hash_i64(&mut h, self.turn);
        let f = &self.field;
        hash_opt_id(&mut h, f.weather);
        hash_opt_i64(&mut h, f.weather_duration);
        hash_opt_id(&mut h, f.terrain);
        hash_opt_i64(&mut h, f.terrain_duration);
        hash_effects(&mut h, &f.pseudo_weather);
        hash_str(&mut h, &self.request_state);
        std::hash::Hasher::write_u64(&mut h, self.ended as u64);
        match self.winner.as_deref() {
            None => std::hash::Hasher::write_u64(&mut h, 0),
            Some(w) => hash_str(&mut h, w),
        }
        std::hash::Hasher::finish(&h)
    }

    /// Whether two positions are one public state (`public_hash`'s equality): everything equal
    /// but side `side`'s party, which is equal where its field positions hold equal Pokemon
    /// (party indices aside) or are masked in both, its unmasked bench is one multiset (party
    /// indices aside), and it masks as many bench Pokemon; its `mega_capable_slots` aside.
    pub fn public_same(&self, masked: &[bool], other: &Position, other_masked: &[bool], side: usize) -> bool {
        if self.format != other.format
            || self.turn != other.turn
            || self.field != other.field
            || self.request_state != other.request_state
            || self.ended != other.ended
            || self.winner != other.winner
            || self.sides[1 - side] != other.sides[1 - side]
        {
            return false;
        }
        let (a, b) = (&self.sides[side], &other.sides[side]);
        if a.id != b.id
            || a.name != b.name
            || a.active.len() != b.active.len()
            || a.side_conditions != b.side_conditions
            || a.slot_conditions != b.slot_conditions
            || a.mega_used != b.mega_used
            || a.pokemon.len() != b.pokemon.len()
        {
            return false;
        }
        let at = |m: &[bool], i: usize| m.get(i).copied().unwrap_or(false);
        // The field, position by position.
        for (pa, pb) in a.active.iter().zip(b.active.iter()) {
            match (pa, pb) {
                (None, None) => {}
                (Some(i), Some(j)) => {
                    let (mi, mj) = (at(masked, *i), at(other_masked, *j));
                    if mi != mj {
                        return false;
                    }
                    let (p, q) = (a.pokemon.get(*i), b.pokemon.get(*j));
                    if !mi && !matches!((p, q), (Some(p), Some(q)) if same_unslotted(p, q)) {
                        return false;
                    }
                }
                _ => return false,
            }
        }
        // The bench: as many masked, and the unmasked ones one multiset.
        let (ba, ma) = bench_of(a, masked);
        let (bb, mb) = bench_of(b, other_masked);
        if ma != mb || ba.len() != bb.len() {
            return false;
        }
        let mut used = vec![false; bb.len()];
        ba.iter().all(|p| match (0..bb.len()).find(|&j| !used[j] && same_unslotted(p, bb[j])) {
            Some(j) => {
                used[j] = true;
                true
            }
            None => false,
        })
    }
}

/// Phase C-1, CTS public states: the fields of a Pokemon's set the other side has not seen
/// (`Pokemon::public_view`'s `hide` bits).
pub const HIDE_ITEM: u8 = 1;
pub const HIDE_ABILITY: u8 = 2;
pub const HIDE_NATURE: u8 = 4;
pub const HIDE_SP: u8 = 8;
pub const HIDE_MOVES: u8 = 16;

/// Phase C-1: the set fields of `a` and `b` (one species) that differ (`HIDE_*` bits): what
/// two CTS worlds may disagree on.
pub fn set_fields_differ(a: &Pokemon, b: &Pokemon) -> u8 {
    let mut out = 0;
    if a.item != b.item || a.base_item != b.base_item {
        out |= HIDE_ITEM;
    }
    if a.ability != b.ability {
        out |= HIDE_ABILITY;
    }
    if a.nature != b.nature {
        out |= HIDE_NATURE;
    }
    if a.sp != b.sp || a.maxhp != b.maxhp {
        out |= HIDE_SP;
    }
    fn ids(p: &Pokemon) -> Vec<&str> {
        let mut v: Vec<&str> = p.moves.iter().map(|m| m.id.as_str()).collect();
        v.sort_unstable();
        v
    }
    if ids(a) != ids(b) {
        out |= HIDE_MOVES;
    }
    out
}

impl Pokemon {
    /// Phase C-1: the Pokemon as the other side sees it under a closed team sheet, its unseen set
    /// fields `hide` put to one value: no item (`HIDE_ITEM`), no ability nor its state
    /// (`HIDE_ABILITY`), no nature (`HIDE_NATURE`), no SP (`HIDE_SP`), and with either of those
    /// two its HP as the percentage a screen shows (its max HP 100); only the moves it has used,
    /// sorted (`HIDE_MOVES`). `hide` 0 is the Pokemon itself.
    pub fn public_view(&self, hide: u8) -> Pokemon {
        let mut p = self.clone();
        if hide == 0 {
            return p;
        }
        if hide & HIDE_ITEM != 0 {
            p.item = None;
            p.base_item = None;
            // Choice lock is never announced by the game; hide it until the Choice item is shown.
            p.volatiles.retain(|v| v.id.as_str() != "choicelock");
        }
        if hide & HIDE_ABILITY != 0 {
            p.ability = Id::EMPTY;
            p.ability_state = Blob::default();
        }
        if hide & HIDE_NATURE != 0 {
            p.nature = Id::EMPTY;
        }
        if hide & HIDE_SP != 0 {
            p.sp = None;
        }
        if hide & (HIDE_NATURE | HIDE_SP) != 0 {
            let pct = if p.hp <= 0 || p.maxhp <= 0 { 0 } else { ((p.hp * 100 + p.maxhp - 1) / p.maxhp).clamp(1, 100) };
            p.hp = pct;
            p.maxhp = 100;
        }
        if hide & HIDE_MOVES != 0 {
            let mut used: Vec<MoveSlot> = self.moves.iter().filter(|m| m.used).cloned().collect();
            used.sort_by(|a, b| a.id.as_str().cmp(b.id.as_str()));
            let mut moves = Moves::default();
            for m in used {
                moves.push(m);
            }
            p.moves = moves;
        }
        p
    }
}

impl Position {
    /// Phase C-1: the position with side `side`'s Pokemon at party index i as
    /// `Pokemon::public_view(hide[i])` (an index past `hide` shown whole). `public_hash` and
    /// `public_same` of views are a CTS public state's.
    pub fn public_view(&self, side: usize, hide: &[u8]) -> Position {
        let mut out = self.clone();
        let mons = &mut out.sides[side].pokemon;
        for (i, m) in mons.iter_mut().enumerate() {
            let h = hide.get(i).copied().unwrap_or(0);
            if h != 0 {
                *m = Rc::new(m.public_view(h));
            }
        }
        out
    }
}

/// Two Pokemon equal but for their party index (`Pokemon::slot`).
fn same_unslotted(p: &Pokemon, q: &Pokemon) -> bool {
    if p.slot == q.slot {
        return p == q;
    }
    if p.species != q.species || p.hp != q.hp || p.fainted != q.fainted {
        return false;
    }
    let mut c = p.clone();
    c.slot = q.slot;
    c == *q
}

/// A side's bench (the party indices no field position holds): its unmasked Pokemon and the
/// count of its masked ones.
fn bench_of<'a>(s: &'a Side, masked: &[bool]) -> (Vec<&'a Pokemon>, usize) {
    let on_field = |i: usize| s.active.iter().any(|a| *a == Some(i));
    let mut open = Vec::new();
    let mut hidden = 0usize;
    for (i, p) in s.pokemon.iter().enumerate() {
        if on_field(i) {
            continue;
        }
        if masked.get(i).copied().unwrap_or(false) {
            hidden += 1;
        } else {
            open.push(&**p);
        }
    }
    (open, hidden)
}

/// `hash_side` read without party indices (`Position::public_hash`): the field by position
/// (a masked one a marker), the unmasked bench a sorted multiset of hashes, the masked bench its
/// count; `mega_capable_slots` left out.
fn hash_side_masked(h: &mut Words, s: &Side, masked: &[bool]) {
    const MASKED: u64 = 0x6d61_736b_6564_u64;
    hash_str(h, &s.id);
    hash_str(h, &s.name);
    std::hash::Hasher::write_u64(h, s.active.len() as u64);
    for a in s.active.iter() {
        match a {
            None => std::hash::Hasher::write_u64(h, u64::MAX),
            Some(i) if masked.get(*i).copied().unwrap_or(false) => std::hash::Hasher::write_u64(h, MASKED),
            Some(i) => match s.pokemon.get(*i) {
                None => std::hash::Hasher::write_u64(h, u64::MAX - 2),
                Some(p) => {
                    std::hash::Hasher::write_u64(h, 1);
                    hash_pokemon_unslotted(h, p);
                }
            },
        }
    }
    std::hash::Hasher::write_u64(h, s.pokemon.len() as u64);
    let (open, hidden) = bench_of(s, masked);
    let mut each: Vec<u64> = open
        .iter()
        .map(|p| {
            let mut one = Words::default();
            hash_pokemon_unslotted(&mut one, p);
            std::hash::Hasher::finish(&one)
        })
        .collect();
    each.sort_unstable();
    std::hash::Hasher::write_u64(h, each.len() as u64);
    for v in each {
        std::hash::Hasher::write_u64(h, v);
    }
    std::hash::Hasher::write_u64(h, MASKED ^ hidden as u64);
    hash_effects(h, &s.side_conditions);
    std::hash::Hasher::write_u64(h, s.slot_conditions.len() as u64);
    for g in s.slot_conditions.iter() {
        hash_effects(h, g);
    }
    std::hash::Hasher::write_u64(h, s.mega_used as u64);
}

#[cfg(test)]
mod structural_tests {
    use super::*;

    fn mon(slot: usize, species: &str, active: Option<usize>) -> Value {
        json!({
            "slot": slot, "species": species, "types": ["water"], "ability": "intimidate",
            "item": "sitrusberry", "nature": "Adamant", "hp": 120, "maxhp": 150, "level": 50,
            "moves": [{ "id": "protect", "pp": 16, "maxpp": 16 }, { "id": "surf", "pp": 24, "maxpp": 24 }],
            "boosts": { "atk": 1 }, "status": null, "activeIndex": active,
            "volatiles": [{ "id": "substitute", "duration": 3, "extra": { "hp": 37 } }],
            "abilityState": { "seen": true },
        })
    }

    fn sample() -> Position {
        let side = |id: &str| {
            json!({
                "id": id, "active": [0, 1],
                "pokemon": [mon(0, "a", Some(0)), mon(1, "b", Some(1)), mon(2, "c", None)],
                "sideConditions": [{ "id": "tailwind", "duration": 2 }],
                "slotConditions": [[], [{ "id": "wish", "duration": 1, "extra": { "hp": 50 } }]],
                "megaUsed": false, "megaCapableSlots": [1],
            })
        };
        Position::from_json(&json!({
            "format": "f", "turn": 4, "sides": [side("p1"), side("p2")],
            "field": { "weather": "raindance", "weatherDuration": 3, "terrain": null,
                       "pseudoWeather": [{ "id": "trickroom", "duration": 2 }] },
        }))
    }

    fn mon_mut(p: &mut Position, side: usize, k: usize) -> &mut Pokemon {
        Rc::make_mut(&mut p.sides[side].pokemon[k])
    }

    #[test]
    fn a_detached_copy_is_equal_and_shares_nothing() {
        let p = sample();
        let before = Rc::strong_count(&p.sides[0].pokemon[0]);
        let q = p.detached();
        assert_eq!(Rc::strong_count(&p.sides[0].pokemon[0]), before, "the source's counts were touched");
        assert!(p == q);
        assert_eq!(p.structural_hash(), q.structural_hash());
        assert!(!Rc::ptr_eq(&p.sides[0].pokemon[0], &q.sides[0].pokemon[0]));
        assert!(!Rc::ptr_eq(&p.sides[0].pokemon[0].ability_state, &q.sides[0].pokemon[0].ability_state));
        assert!(!Rc::ptr_eq(&p.sides[1].pokemon[1].volatiles[0].extra, &q.sides[1].pokemon[1].volatiles[0].extra));
        // A clone (shared Rcs) hashes alike too: the hash reads values, not addresses.
        assert_eq!(p.clone().structural_hash(), p.structural_hash());
    }

    /// Each field a turn can change moves the hash (and `==`): no two positions that differ in
    /// one are read as one node.
    #[test]
    fn every_field_moves_the_structural_hash() {
        type Edit = fn(&mut Position);
        let edits: Vec<(&str, Edit)> = vec![
            ("hp", |p| mon_mut(p, 0, 0).hp -= 1),
            ("maxhp", |p| mon_mut(p, 0, 0).maxhp += 1),
            ("status", |p| mon_mut(p, 1, 0).status = Some(Id::new("par"))),
            ("statusDuration", |p| mon_mut(p, 1, 0).status_duration = Some(2)),
            ("statusCounter", |p| mon_mut(p, 1, 0).status_counter = Some(1)),
            ("boost", |p| mon_mut(p, 0, 1).boosts[4] = -1),
            ("boost sign", |p| mon_mut(p, 0, 0).boosts[0] = -1),
            ("volatile added", |p| mon_mut(p, 0, 0).volatiles.push(Effect::new(Id::new("taunt")))),
            ("volatile duration", |p| mon_mut(p, 0, 0).volatiles[0].duration = Some(2)),
            ("volatile extra", |p| {
                let m = mon_mut(p, 0, 0);
                Rc::make_mut(&mut m.volatiles[0].extra).insert("hp".into(), json!(36));
            }),
            ("unmodelled volatile", |p| mon_mut(p, 0, 0).unmodelled_volatiles.push(Id::new("x"))),
            ("pp", |p| mon_mut(p, 0, 0).moves.iter_mut().next().unwrap().pp -= 1),
            ("disabled", |p| mon_mut(p, 0, 0).moves.iter_mut().nth(1).unwrap().disabled = true),
            ("item", |p| mon_mut(p, 0, 0).item = None),
            ("ability", |p| mon_mut(p, 0, 0).ability = Id::new("levitate")),
            ("ability state", |p| {
                Rc::make_mut(&mut mon_mut(p, 0, 0).ability_state).insert("seen".into(), json!(false));
            }),
            ("species", |p| mon_mut(p, 0, 2).species = Id::new("d")),
            ("types", |p| mon_mut(p, 0, 0).types = Types::from_slice(&[Id::new("fire")])),
            ("fainted", |p| mon_mut(p, 0, 2).fainted = true),
            ("is mega", |p| mon_mut(p, 0, 1).is_mega = true),
            ("active index", |p| mon_mut(p, 0, 2).active_index = Some(0)),
            ("trapped", |p| mon_mut(p, 1, 1).trapped = true),
            ("newly switched", |p| mon_mut(p, 1, 1).newly_switched = true),
            ("last move", |p| mon_mut(p, 1, 1).last_move = Some(Id::new("surf"))),
            ("locked move", |p| mon_mut(p, 1, 1).locked_move = Some(Id::new("outrage"))),
            ("times attacked", |p| mon_mut(p, 1, 1).times_attacked += 1),
            ("stats override", |p| mon_mut(p, 1, 1).stats_override = Some([1, 2, 3, 4, 5, 6])),
            ("transformed", |p| mon_mut(p, 1, 1).transformed = true),
            ("bond triggered", |p| mon_mut(p, 1, 1).bond_triggered = true),
            ("slot", |p| mon_mut(p, 1, 2).slot = 5),
            ("mega used", |p| p.sides[1].mega_used = true),
            ("mega capable slots", |p| p.sides[1].mega_capable_slots.push(2)),
            ("active", |p| p.sides[0].active[1] = Some(2)),
            ("bench order", |p| p.sides[0].pokemon.swap(1, 2)),
            ("side condition", |p| p.sides[0].side_conditions[0].duration = Some(1)),
            ("side condition added", |p| p.sides[1].side_conditions.push(Effect::new(Id::new("reflect")))),
            ("slot condition", |p| p.sides[1].slot_conditions[1].clear()),
            ("slot condition moved", |p| {
                let s = &mut p.sides[1].slot_conditions;
                let wish = s[1].pop().unwrap();
                s[0].push(wish);
            }),
            ("weather", |p| p.field.weather = Some(Id::new("sunnyday"))),
            ("weather duration", |p| p.field.weather_duration = Some(2)),
            ("terrain", |p| p.field.terrain = Some(Id::new("psychicterrain"))),
            ("terrain duration", |p| p.field.terrain_duration = Some(5)),
            ("pseudo weather", |p| p.field.pseudo_weather[0].duration = Some(1)),
            ("pseudo weather gone", |p| p.field.pseudo_weather.clear()),
            ("turn", |p| p.turn += 1),
            ("request state", |p| p.request_state = Rc::from("switch")),
            ("ended", |p| p.ended = true),
            ("winner", |p| p.winner = Some(Rc::from("p1"))),
            ("side id", |p| p.sides[0].id = Rc::from("p3")),
        ];
        let base = sample();
        let h = base.structural_hash();
        let mut seen = std::collections::HashSet::new();
        seen.insert(h);
        for (name, edit) in edits {
            let mut p = base.clone();
            edit(&mut p);
            assert!(p != base, "{name}: the edit changed nothing");
            let got = p.structural_hash();
            assert_ne!(got, h, "{name}: the hash did not move");
            assert!(seen.insert(got), "{name}: two edits hash alike");
        }
    }

    /// Milestone 3-A: two completions that differ only in an unseen bench Pokemon are one public
    /// state while it is masked, and two once it is revealed (unmasked): a revealed species
    /// separates the types. The positive control: the structural hash tells them apart.
    #[test]
    fn a_masked_bench_is_one_public_state_until_revealed() {
        let a = sample();
        let mut b = a.clone();
        {
            let m = mon_mut(&mut b, 1, 2);
            m.species = Id::new("d");
            m.base_species = Id::new("d");
            m.item = Some(Id::new("leftovers"));
            m.hp = 140;
        }
        b.sides[1].mega_capable_slots = Shared::new(vec![1, 2]);
        assert_ne!(a.structural_hash(), b.structural_hash());
        let masked = [false, false, true];
        assert_eq!(a.public_hash(1, &masked), b.public_hash(1, &masked));
        assert!(a.public_same(&masked, &b, &masked, 1));
        // Revealed in both (unmasked): two states.
        let open = [false, false, false];
        assert_ne!(a.public_hash(1, &open), b.public_hash(1, &open));
        assert!(!a.public_same(&open, &b, &open, 1));
        // Masked on one side only: two states.
        assert!(!a.public_same(&masked, &b, &open, 1));
        // The mask is side 1's: the same edit on side 0 is public.
        let mut c = a.clone();
        mon_mut(&mut c, 0, 2).hp = 1;
        assert!(!a.public_same(&masked, &c, &masked, 1));
        assert_ne!(a.public_hash(1, &masked), c.public_hash(1, &masked));
        // A public edit on side 1 (a seen Pokemon) moves it too.
        let mut d = a.clone();
        mon_mut(&mut d, 1, 0).hp = 1;
        assert!(!a.public_same(&masked, &d, &masked, 1));
        assert_ne!(a.public_hash(1, &masked), d.public_hash(1, &masked));
    }

    /// Milestone 3-B: the public key reads no party index. Two completions hold the shared
    /// Pokemon `k` at party index 2 and 3 and another unseen Pokemon (`u`, `v`) beside it: one
    /// public state while both are masked, after `k` switches in (the leaving `x` lands at index
    /// 2 in one and 3 in the other, seen in both), and after a field Pokemon faints. The
    /// controls: the structural hash tells them apart, and a public difference (the benched
    /// `x`'s HP) still does.
    #[test]
    fn the_public_key_reads_no_party_index() {
        let build = |bench: [&str; 2]| {
            let s0 = json!({
                "id": "p1", "active": [0, 1],
                "pokemon": [mon(0, "a", Some(0)), mon(1, "b", Some(1)), mon(2, "c", None)],
                "sideConditions": [], "slotConditions": [[], []], "megaUsed": false, "megaCapableSlots": [],
            });
            let s1 = json!({
                "id": "p2", "active": [0, 1],
                "pokemon": [mon(0, "x", Some(0)), mon(1, "y", Some(1)), mon(2, bench[0], None), mon(3, bench[1], None)],
                "sideConditions": [], "slotConditions": [[], []], "megaUsed": false, "megaCapableSlots": [2, 3],
            });
            Position::from_json(&json!({ "format": "f", "turn": 3, "sides": [s0, s1], "field": {} }))
        };
        let (mut a, mut b) = (build(["k", "u"]), build(["v", "k"]));
        let hidden = [false, false, true, true];
        assert_ne!(a.structural_hash(), b.structural_hash());
        assert_eq!(a.public_hash(1, &hidden), b.public_hash(1, &hidden));
        assert!(a.public_same(&hidden, &b, &hidden, 1));
        // `do_switch`'s swap: `k` in at field position 0, `x` to `k`'s party index.
        let switch = |p: &mut Position, from: usize| {
            p.sides[1].pokemon.swap(0, from);
            let came = mon_mut(p, 1, 0);
            came.slot = 0;
            came.active_index = Some(0);
            let left = mon_mut(p, 1, from);
            left.slot = from;
            left.active_index = None;
        };
        switch(&mut a, 2);
        switch(&mut b, 3);
        // `k` is seen; the other unseen one (`u` at 3, `v` at 2) is still masked.
        let (ma, mb) = ([false, false, false, true], [false, false, true, false]);
        assert_ne!(a.structural_hash(), b.structural_hash());
        assert_eq!(a.public_hash(1, &ma), b.public_hash(1, &mb));
        assert!(a.public_same(&ma, &b, &mb, 1) && b.public_same(&mb, &a, &ma, 1));
        // A field Pokemon faints in both.
        for p in [&mut a, &mut b] {
            let y = mon_mut(p, 1, 1);
            y.hp = 0;
            y.fainted = true;
        }
        assert_eq!(a.public_hash(1, &ma), b.public_hash(1, &mb));
        assert!(a.public_same(&ma, &b, &mb, 1));
        // The controls: the benched `x` hurt in one is public; an unmasked unseen one is too.
        let mut c = b.clone();
        mon_mut(&mut c, 1, 3).hp -= 1;
        assert_ne!(a.public_hash(1, &ma), c.public_hash(1, &mb));
        assert!(!a.public_same(&ma, &c, &mb, 1));
        let open = [false; 4];
        assert_ne!(a.public_hash(1, &open), b.public_hash(1, &open));
        assert!(!a.public_same(&open, &b, &open, 1));
    }

    /// A position read back from its wire format hashes as it did.
    #[test]
    fn the_structural_hash_survives_the_wire() {
        let p = sample();
        let back = Position::from_json(&p.to_json());
        assert!(back == p);
        assert_eq!(back.structural_hash(), p.structural_hash());
    }

    /// Phase C-1: hiding an unrevealed Choice item also hides its internal `choicelock` volatile
    /// so two CTS worlds (Choice-locked vs non-Choice) share one public state until the item shows.
    #[test]
    fn public_view_hides_choicelock_with_item() {
        let mut a = sample();
        let mut b = a.clone();
        mon_mut(&mut a, 1, 0).item = Some(Id::new("choicescarf"));
        mon_mut(&mut a, 1, 0).base_item = Some(Id::new("choicescarf"));
        mon_mut(&mut a, 1, 0).volatiles.push(Effect::new(Id::new("choicelock")));
        mon_mut(&mut b, 1, 0).item = Some(Id::new("focussash"));
        mon_mut(&mut b, 1, 0).base_item = Some(Id::new("focussash"));
        let va = a.public_view(1, &[HIDE_ITEM]);
        let vb = b.public_view(1, &[HIDE_ITEM]);
        let open = [false; 3];
        assert_eq!(va.public_hash(1, &open), vb.public_hash(1, &open));
        assert!(va.public_same(&open, &vb, &open, 1));
        assert!(!va.sides[1].pokemon[0].volatiles.iter().any(|v| v.id.as_str() == "choicelock"));
        // Control: once the item is revealed (hide == 0), choicelock stays visible.
        let shown = a.public_view(1, &[0]);
        assert!(shown.sides[1].pokemon[0].volatiles.iter().any(|v| v.id.as_str() == "choicelock"));
    }

    /// Phase C-2: `share_from` re-shares unchanged Pokemon and lists from the parent after a
    /// detached turn resolution while preserving equality, hashes, JSON, and CoW isolation.
    #[test]
    fn share_from_reuses_unchanged_parts_and_keeps_cow_isolation() {
        let parent = sample();
        let mut child = parent.detached();
        mon_mut(&mut child, 0, 0).hp -= 10;
        let snapshot = child.detached();
        assert!(!Rc::ptr_eq(&child.sides[0].pokemon[1], &parent.sides[0].pokemon[1]));
        assert!(!Rc::ptr_eq(&child.sides[1].pokemon.0, &parent.sides[1].pokemon.0));

        child.share_from(&parent);

        assert!(child == snapshot);
        assert_eq!(child.structural_hash(), snapshot.structural_hash());
        let open = [false; 3];
        assert_eq!(child.public_hash(1, &open), snapshot.public_hash(1, &open));
        assert_eq!(child.to_json(), snapshot.to_json());
        // Unchanged side/Pokemon are re-shared; mutated Pokemon stays separate.
        assert!(!Rc::ptr_eq(&child.sides[0].pokemon[0], &parent.sides[0].pokemon[0]));
        assert!(Rc::ptr_eq(&child.sides[0].pokemon[1], &parent.sides[0].pokemon[1]));
        assert!(Rc::ptr_eq(&child.sides[1].pokemon.0, &parent.sides[1].pokemon.0));
        // CoW safety: mutating a shared Pokemon in `child` must not alter `parent`.
        let parent_hp = parent.sides[0].pokemon[1].hp;
        mon_mut(&mut child, 0, 1).hp -= 5;
        assert_eq!(parent.sides[0].pokemon[1].hp, parent_hp);
        assert_eq!(child.sides[0].pokemon[1].hp, parent_hp - 5);
    }
}
